import numpy as np
import scipy as sp
import logging
import time
from typing import Callable
from lib.ssn import SSN
from lib.ssn_rkhs import SSN_RKHS
from lib.measure import Measure
from lib.global_search import GlobalSearch

logging.basicConfig(
    level=logging.DEBUG,
)


class RNLGCG:
    def __init__(
        self,
        g: Callable,  # Penalty function
        hess_f_N: Callable,
        j: Callable,  # Objective
        p: Callable,  # Dual variable
        grad_p: Callable,
        hess_p: Callable,
        grad_j_N: Callable,
        alpha: float,
        Omega: np.ndarray,
        global_search_resolution: int,  # Only for deterministic grid in global search
        R: float,
        objective_offset: float = 0,
        j_N: Callable = None,
        target: np.ndarray = np.array([]),
        X: np.ndarray = np.array([]),
        reproducing_kernel: Callable = None,
        k_tilde: Callable = None,
        k_tilde_sigma: Callable = None,
        f: Callable = None,
        test_F: Callable = None,
        grad_f: Callable = None,
        hess_f: Callable = None,
        kernel: Callable = None,
        problem: str = "euclidean",
        Omega_type: str = "euclidean",
        search_method: str = "newton",
        simple_batch: int = 1000000,
        grad_batch: int = 1000000,
        sample_size: int = 1000,
        sampling_probability: float = 0.99,
        M: float = 1e6,
        ssn_steps: int = 1000,
        newton_tolerance: float = 5e-2,  # Tolerance for Newton steps in Global Search
    ) -> None:
        self.target = target
        self.kernel = kernel
        self.p = p
        self.grad_p = grad_p
        self.hess_p = hess_p
        self.alpha = alpha
        self.g = g
        self.f = f
        self.test_F = test_F
        self.grad_f = grad_f
        self.hess_f = hess_f
        self.hess_f_N = hess_f_N
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        self.j = j
        self.j_N = j_N
        self.X = X
        self.reproducing_kernel = reproducing_kernel
        self.k_tilde = k_tilde
        self.k_tilde_sigma = k_tilde_sigma
        self.u_0 = Measure()
        self.M_0 = float(
            min(M, self.j(self.u_0) / self.alpha)
        )  # Bound on the norm of iterates
        self.M = self.M_0
        self.R = R
        self.objective_offset = objective_offset
        self.global_search_resolution = global_search_resolution
        self.grad_j_N = grad_j_N
        self.machine_precision = 2e-13
        self.ssn_steps = ssn_steps
        self.newton_tolerance = newton_tolerance
        self.Omega_type = Omega_type
        self.search_method = search_method
        self.simple_batch = simple_batch
        self.grad_batch = grad_batch
        self.sample_size = sample_size
        self.sampling_probability = sampling_probability
        if problem == "euclidean":
            self.finite_dimensional_step = self.finite_dimensional_step_euclidean
        else:
            self.finite_dimensional_step = self.finite_dimensional_step_rkhs

    def finite_dimensional_step_euclidean(
        self, u: Measure, log_results: bool = True
    ) -> Measure:
        K_support = self.kernel(u.support).T
        u_0 = u.coefficients.copy()
        ssn = SSN(
            K=K_support,
            alpha=self.alpha,
            target=self.target,
            M=self.M,
            g=self.g,
            f=self.f,
            grad_f=self.grad_f,
            hess_f=self.hess_f,
            maximum_iterations=self.ssn_steps,
            log_results=log_results,
        )
        ssn_solution = ssn.solve(tol=self.machine_precision, u_0=u_0)
        del ssn, K_support
        u_plus = Measure(
            support=u.support[ssn_solution != 0].copy(),
            coefficients=ssn_solution[ssn_solution != 0].copy(),
        )
        candidates = [u_plus, u]
        values = [self.j(u_) for u_ in candidates]
        best_value = np.argmin(values)
        u_plus = candidates[best_value].copy()
        return u_plus

    def diff_matrix(
        self, fct: Callable, a: np.ndarray, b: np.ndarray, output_dim: tuple = ()
    ):
        final_dim = [len(a), len(b)] + list(output_dim)
        difference_matrix = a[:, None, :] - b[None, :, :]
        in_2d = difference_matrix.reshape(-1, self.Omega.shape[0])
        applied = fct(in_2d)
        reshaped = applied.reshape(*final_dim)
        return reshaped  # shape=(len(a), len(b), *output_dim)

    def t_vector(self, fct: Callable, a: np.ndarray, output_dim: tuple = ()):
        reshaped = self.diff_matrix(fct, self.X, a, output_dim)
        summed = np.sum(reshaped, axis=0) / len(self.X)
        return summed  # shape=(len(a), *output_dim)

    def finite_dimensional_step_rkhs(
        self, u: Measure, log_results: bool = True
    ) -> Measure:
        support = u.support
        hessian = self.diff_matrix(self.k_tilde_sigma, support, support)
        target_part = self.t_vector(self.k_tilde, support)
        finite_j = (
            lambda weights: 0.5 * weights.T @ hessian @ weights
            - target_part @ weights
            + self.alpha * np.linalg.norm(weights, ord=1)
            + self.objective_offset
        )
        local_p = lambda weights: target_part - hessian @ weights
        u_0 = u.coefficients.copy()
        ssn = SSN_RKHS(
            alpha=self.alpha,
            M=self.M,
            g=self.g,
            p=local_p,
            hessian=hessian,
            j=finite_j,
            maximum_iterations=self.ssn_steps,
            log_results=log_results,
        )
        ssn_solution = ssn.solve(tol=self.machine_precision, u_0=u_0)
        del ssn
        u_plus = Measure(
            support=u.support[ssn_solution != 0].copy(),
            coefficients=ssn_solution[ssn_solution != 0].copy(),
        )
        candidates = [u_plus, u]
        values = [self.j(u_) for u_ in candidates]
        best_value = np.argmin(values)
        u_plus = candidates[best_value].copy()
        return u_plus

    def project_into_domain(self, x: np.ndarray) -> np.ndarray:
        # Project an array into domain, parallelized
        x = np.array(x).copy()
        if len(x.shape) == 1:
            x = x.reshape((1, -1))
        if self.Omega_type == "sphere":
            norms = np.linalg.norm(x, axis=1)
            x = np.divide(x, norms.reshape(-1, 1))
        else:
            for i, bounds in zip(range(x.shape[1]), self.Omega):
                column = x[:, i].copy()
                x[:, i] = np.clip(column, bounds[0], bounds[1])
        return x

    def local_merging(self, u: Measure) -> Measure:
        if not len(u.coefficients):
            return u
        p_u = self.p(u)
        p_norm = lambda x: np.abs(p_u(x))
        sorting_indices = np.argsort(p_norm(u.support))[::-1]
        full_set = u.support.copy()[sorting_indices]
        full_coefs = u.coefficients.copy()[sorting_indices]
        merged = np.array([False] * len(full_set), dtype=bool)
        cluster_points = []
        cluster_coefs = []
        for i, point in enumerate(full_set):
            if not merged[i]:
                local_distances = np.linalg.norm(full_set[~merged] - point, axis=1)
                cluster_indices = local_distances <= 2 * self.R
                cluster_points.append(point)
                cluster_coefs.append(np.sum(full_coefs[~merged][cluster_indices]))
                merged[~merged] |= cluster_indices
        if len(cluster_coefs) == len(u.coefficients):
            # No merging has happened
            return u
        else:
            u_plus = Measure(support=cluster_points, coefficients=cluster_coefs)
            return u_plus

    def lgcg_step(
        self,
        u: Measure,
        k: int,
        sampling: str,
        mode: str,
        epsilon: float,
        q_u: float,
        p_u: Callable,
        temperature: float,
        log_results: bool = True,
    ) -> tuple:
        global_search = GlobalSearch(
            Omega=self.Omega,
            M=self.M,
            global_search_resolution=self.global_search_resolution,
            alpha=self.alpha,
            len_target=len(self.target) if len(self.target) else 100,
            grad_p=self.grad_p,
            hess_p=self.hess_p,
            mode=sampling,
            newton_tolerance=self.newton_tolerance,
            Omega_type=self.Omega_type,
            simple_batch=self.simple_batch,
            grad_batch=self.grad_batch,
            sample_size=self.sample_size,
            sampling_probability=self.sampling_probability,
            search_method=self.search_method,
            log_results=log_results,
        )
        if mode == "lazy":
            global_search_epsilon = epsilon
        else:
            global_search_epsilon = 1e100
        best_val, found_points, success = global_search.solve(
            u, global_search_epsilon, q_u, p_u, temperature
        )
        del global_search
        if mode == "lazy" and not success:
            epsilon /= 2
        phi_val = max(self.M * (best_val - self.alpha), 0) + q_u
        if phi_val > q_u:
            v = Measure(
                support=found_points, coefficients=self.M * np.sign(p_u(found_points))
            )
        else:
            v = Measure()
        eta = 4 / (k + 5)
        u_plus = u * (1 - eta) + v * eta
        return u_plus, success, epsilon, phi_val

    def tangential_base(self, point: np.ndarray) -> np.ndarray:
        base_matrix = np.column_stack([point, np.eye(len(point))])
        q_part, r_part = sp.linalg.qr(base_matrix, mode="economic")
        base = q_part[:, 1:]  # orthonormal basis of tangent space to point
        return base

    def full_tangential_base(self, positions: np.ndarray) -> np.ndarray:
        # Construct orthonormal base for tangent space in spherical case
        diagonal_blocks = []
        for point in positions:
            diagonal_blocks.append(self.tangential_base(point))
        diagonal_blocks.append(np.eye(len(positions)))
        return sp.linalg.block_diag(*diagonal_blocks)

    def deflatten(self, update: np.ndarray, positions: np.ndarray) -> tuple:
        support_size = int(len(update) / (self.Omega.shape[0] + 1))
        update_coefficients = update[-support_size:].copy()
        update_positions = np.empty((support_size, self.Omega.shape[0]))
        for i in range(support_size):
            update_positions[i] = update[
                i * self.Omega.shape[0] : (i + 1) * self.Omega.shape[0]
            ].copy()
        if self.Omega_type == "sphere":
            for i, (point, update_point) in enumerate(zip(positions, update_positions)):
                projection = np.eye(len(point)) - np.outer(point, point)
                projected_point = projection @ update_point
                update_positions[i] = projected_point.copy()
        return update_coefficients, update_positions

    def newton_step(
        self,
        coefficients: np.ndarray,
        positions: np.ndarray,
    ) -> tuple:
        grad_j_z = self.grad_j_N(coefficients, positions)
        hess_j_z = self.hess_f_N(coefficients, positions)
        try:
            update_direction = np.linalg.solve(hess_j_z, -grad_j_z)
        except np.linalg.LinAlgError:
            return positions, coefficients
        update_coefficients, update_positions = self.deflatten(
            update_direction, positions
        )
        coefficients_new = coefficients + update_coefficients
        positions_new = positions + update_positions
        positions_new = self.project_into_domain(positions_new)
        return positions_new, coefficients_new

    def gradient_step(self, coefficients: np.ndarray, positions: np.ndarray) -> tuple:
        # Armijo line search
        beta = 0.5
        sigma = 0.5
        gradient = self.grad_j_N(coefficients, positions)
        grad_norm = np.linalg.norm(gradient) ** 2
        obj_val = self.j_N(coefficients, positions)
        for m in range(25):
            local_grad = -gradient * (beta**m)
            update_coefficients, update_positions = self.deflatten(
                local_grad, positions
            )
            coefficients_new = coefficients + update_coefficients
            positions_new = positions + update_positions
            positions_new = self.project_into_domain(positions_new)
            obj_val_new = self.j_N(coefficients_new, positions_new)
            descent_term = sigma * (beta**m) * grad_norm
            if obj_val_new < obj_val - descent_term:
                break
        return positions_new, coefficients_new

    def sample_ball(self, size: int, radius: float) -> np.ndarray:
        # Sample uniformly from a ball of given radius in the domain dimension
        dim = self.Omega.shape[0]
        x = np.random.normal(size=(size, dim))
        x /= np.linalg.norm(x, axis=1)[:, np.newaxis]
        u = np.random.random(size=(size, 1)) ** (1 / dim)
        return radius * (x * u)

    def solve(
        self,
        tol: float,
        optimum: float = 0,
        sampling: str = "stochastic",
        u_0: Measure = Measure(),
        max_time: float = 3600.0,
        mode: str = "lazy",
        temperature: float = 1.0,
        log_results: bool = True,
    ) -> tuple:
        # self.M = min(self.M_0, float(self.j(u_0) / self.alpha))
        epsilon = max(1, 0.25 * self.j(u_0))
        k = 0
        initial_time = time.perf_counter()
        search_time = 0
        merging_time = 0
        newton_time = 0
        coef_time = 0
        times = []
        supports = []
        objective_values = []
        u_plus = u_0.copy()
        loss_values = []
        us = []
        while epsilon > tol and (time.perf_counter() - initial_time) < max_time:
            if len(u_plus.coefficients):
                t = time.perf_counter()
                u_coef = self.finite_dimensional_step(
                    u_plus,
                    log_results,
                )
                coef_time += time.perf_counter() - t
                self.M = float(self.j(u_coef) / self.alpha)
                t = time.perf_counter()
                u_lm = self.local_merging(u_coef)
                merging_time += time.perf_counter() - t

                coefficients = u_lm.coefficients
                positions = u_lm.support
                if log_results:
                    # p_u = self.p(u_lm)
                    # grad_p_u = self.grad_p(u_lm)
                    # hess_p_u = self.hess_p(u_lm)
                    # logging.info(
                    #     f"grad norms: {[np.linalg.norm(grad) for grad in grad_p_u(positions)]}"
                    # )
                    # # random_point = np.random.random(len(positions[0]))
                    # # r_point = random_point / np.linalg.norm(random_point)
                    # # eta = np.random.randn(len(r_point))
                    # # eta -= r_point * (r_point @ eta)
                    # # eta /= np.linalg.norm(eta)
                    # # h = 1e-8
                    # # perturbed = (r_point + h * eta) / np.linalg.norm(r_point + h * eta)
                    # # logging.info(
                    # #     f"grad error: {np.linalg.norm(grad_p_u(r_point) @ eta - (p_u(perturbed)-p_u(r_point))/h)}"
                    # # )
                    # # logging.info(
                    # #     f"hess error: {np.linalg.norm(hess_p_u(r_point) @ eta - (grad_p_u(perturbed)-grad_p_u(r_point))/h)}"
                    # # )
                    # for point, coef, hess in zip(
                    #     positions, coefficients, hess_p_u(positions)
                    # ):
                    #     local_base = self.tangential_base(point)
                    #     projected_hess = local_base.T @ hess @ local_base
                    #     logging.info(
                    #         f"Hessians: {np.sign(coef)*np.linalg.eigvals(projected_hess)}"
                    #     )

                    # # grad_errors = []
                    # grad_e_errors = []
                    # # hess_errors = []
                    # hess_e_errors = []
                    # eta_p_og = np.random.random(positions.shape)
                    # eta_w_og = np.random.random(coefficients.shape)
                    # eta_p = eta_p_og.copy()
                    # eta_w = eta_w_og.copy()
                    # # logging.info(
                    # #     f"hess old vs new: {np.linalg.norm(self.hess_f_N_a(eta_w, eta_p) - self.hess_f_N(eta_w, eta_p))}"
                    # # )
                    # # projections = [
                    # #     np.eye(len(position)) - np.outer(position, position)
                    # #     for position in positions
                    # # ]
                    # # projections.append(np.eye(len(coefficients)))
                    # # proj = sp.linalg.block_diag(*projections)
                    # # for i, point in enumerate(positions):
                    # #     e_p = eta_p[i].copy()
                    # #     e_p -= point * (point @ e_p)
                    # #     e_p /= np.linalg.norm(e_p)
                    # #     eta_p[i] = e_p.copy()
                    # # direction_vector = np.concatenate([eta_p.flatten(), eta_w])
                    # direction_vector_e = np.concatenate([eta_p_og.flatten(), eta_w_og])
                    # # vector = np.concatenate([positions.flatten(), coefficients])
                    # # logging.info(
                    # #     f"Projection: {vector@self.hess_f_N(coefficients, positions) @ direction_vector}"
                    # # )
                    # # logging.info(
                    # #     f"Symmetry: {vector@self.hess_f_N(coefficients, positions) @ direction_vector-direction_vector@self.hess_f_N(coefficients, positions) @ vector}"
                    # # )
                    # for h in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
                    #     # perturbed_p = positions + h * eta_p
                    #     # perturbed_p = self.project_into_domain(perturbed_p)
                    #     # perturbed_w = coefficients + h * eta_w
                    #     # neg_perturbed_p = positions - h * eta_p
                    #     # neg_perturbed_p = self.project_into_domain(neg_perturbed_p)
                    #     # neg_perturbed_w = coefficients - h * eta_w
                    #     # grad_errors.append(
                    #     #     np.linalg.norm(
                    #     #         self.grad_j_N(coefficients, positions)
                    #     #         @ direction_vector
                    #     #         - (
                    #     #             self.j_N(perturbed_w, perturbed_p)
                    #     #             - self.j_N(neg_perturbed_w, neg_perturbed_p)
                    #     #         )
                    #     #         / (2 * h)
                    #     #     )
                    #     # )
                    #     grad_e_errors.append(
                    #         np.linalg.norm(
                    #             self.grad_j_N(coefficients, positions)
                    #             @ direction_vector_e
                    #             - (
                    #                 self.j_N(
                    #                     coefficients + h * eta_w_og,
                    #                     positions + h * eta_p_og,
                    #                 )
                    #                 - self.j_N(
                    #                     coefficients - h * eta_w_og,
                    #                     positions - h * eta_p_og,
                    #                 )
                    #             )
                    #             / (2 * h)
                    #         )
                    #     )
                    #     # hess_errors.append(
                    #     #     np.linalg.norm(
                    #     #         self.hess_f_N(coefficients, positions)
                    #     #         @ direction_vector
                    #     #         - (
                    #     #             proj @ self.grad_j_N(perturbed_w, perturbed_p)
                    #     #             - proj
                    #     #             @ self.grad_j_N(neg_perturbed_w, neg_perturbed_p)
                    #     #         )
                    #     #         / (2 * h)
                    #     #     )
                    #     # )
                    #     hess_e_errors.append(
                    #         np.linalg.norm(
                    #             self.hess_f_N(coefficients, positions)
                    #             @ direction_vector_e
                    #             - (
                    #                 self.grad_j_N(
                    #                     coefficients + h * eta_w_og,
                    #                     positions + h * eta_p_og,
                    #                 )
                    #                 - self.grad_j_N(
                    #                     coefficients - h * eta_w_og,
                    #                     positions - h * eta_p_og,
                    #                 )
                    #             )
                    #             / (2 * h)
                    #         )
                    #     )
                    # # logging.info(f"grad error: {grad_errors}")
                    # logging.info(f"grad e error: {grad_e_errors}")
                    # # logging.info(f"hess error: {hess_errors}")
                    # logging.info(f"hess e error: {hess_e_errors}")

                    try:
                        # Compute the eigenvalues of the parameterized Hesse
                        if self.Omega_type == "sphere":
                            tangential_base_matrix = self.full_tangential_base(
                                positions
                            )
                            hesse_matrix = (
                                tangential_base_matrix.T
                                @ self.hess_f_N(coefficients, positions)
                                @ tangential_base_matrix
                            )
                        else:
                            hesse_matrix = self.hess_f_N(coefficients, positions)
                        e_vals = np.linalg.eigvals(hesse_matrix)
                        logging.info(
                            f"Eigenvalues of Hess f_N. min: {np.min(e_vals):.3E}, max: {np.max(e_vals):.3E}"
                        )
                        grad = self.grad_j_N(coefficients, positions)
                        logging.info(
                            f"Norm of gradient of J_N: {np.linalg.norm(grad):.3E}"
                        )
                    except np.linalg.LinAlgError:
                        pass

                    # hess_p_u_vals = self.hess_p(u_lm)(u_lm.support)
                    # grad_p_u_vals = self.grad_p(u_lm)(u_lm.support)
                    # far_points = 0
                    # for i, x in enumerate(u_lm.support):
                    #     e_vals = np.linalg.eigvals(hess_p_u_vals[i])
                    #     logging.info(x)
                    #     logging.info(np.linalg.norm(grad_p_u_vals[i]))
                    #     logging.info(
                    #         f"min: {np.min(e_vals):.3E}, max: {np.max(e_vals):.3E}"
                    #     )
                    #     logging.info("-" * 50)

                newton_iters = 0
                newton_type = "Newton"
                t = time.perf_counter()
                start_obj = self.j_N(coefficients, positions)
                if log_results:
                    logging.info(f"{k}: Newton step {0}: objective: {start_obj}")
                while newton_iters < 10:
                    # Newton loop
                    if newton_type == "Newton":
                        positions_new, coefficients_new = self.newton_step(
                            positions=positions, coefficients=coefficients
                        )
                    else:
                        positions_new, coefficients_new = self.gradient_step(
                            positions=positions, coefficients=coefficients
                        )
                    new_obj = self.j_N(coefficients_new, positions_new)
                    if log_results:
                        logging.info(
                            f"{k}: {newton_type} step {newton_iters+1}: support: {len(coefficients)}, objective: {new_obj}"
                        )
                    if (
                        new_obj >= start_obj or np.isnan(new_obj)
                    ) and newton_type == "Newton":
                        # Newton failed, do gradient step
                        positions_new, coefficients_new = self.gradient_step(
                            positions=positions, coefficients=coefficients
                        )
                        new_obj = self.j_N(coefficients_new, positions_new)
                        newton_type = "Gradient"
                        if log_results:
                            logging.info(
                                f"{k}: {newton_type} step {newton_iters+1}: support: {len(coefficients)}, objective: {new_obj}"
                            )
                    if new_obj >= start_obj or np.isnan(new_obj):
                        break
                    newton_iters += 1
                    if newton_iters < 11:
                        start_obj = new_obj
                        positions = positions_new.copy()
                        coefficients = coefficients_new.copy()
                newton_time += time.perf_counter() - t
                u_newton = Measure(support=positions, coefficients=coefficients)
                all_iterates = [
                    u_newton,
                    u_coef,
                    u_lm,
                ]
                iterate_values = [self.j(iterate) for iterate in all_iterates]
                choice_index = np.nanargmin(iterate_values)
                u = all_iterates[choice_index].copy()

                # # Check ascent: indicator that something is wrong
                # if self.j(u) > objective_values[-1] + 1e-12:
                #     logging.warning("Objective increase")
                # if (self.j(u) - self.g(u.coefficients)) < 0 or np.linalg.norm(
                #     u.coefficients, ord=1
                # ) > self.M:
                #     logging.warning(
                #         f"f: {self.j(u)-self.g(u.coefficients)}, M: {self.M}, norm: {np.linalg.norm(u.coefficients, ord=1)}"
                #     )
            else:
                u = u_plus.copy()
                choice_index = "N/A"

            # if len(u.coefficients) and choice_index != 1:
            #     u = self.finite_dimensional_step(
            #         u.copy(),
            #         log_results,
            #     )

            # Update metrics
            times.append(time.perf_counter() - initial_time)
            supports.append(len(u.support))
            objective_values.append(self.j(u))
            if self.f:
                loss_values.append(2 * self.f(u.duality_pairing(self.kernel)))
            else:
                loss_values.append(None)
            us.append(u)

            # sample = self.sample_ball(1000, 0.1)
            # if len(u.coefficients):
            #     cought = np.zeros(10)
            #     for x in self.true_sources:
            #         distances = np.linalg.norm(x - u.support, axis=1)
            #         local_cought = False
            #         for i in range(10):
            #             if any(distances < 0.01 * (i + 1)):
            #                 cought[i:] += 1
            #                 local_cought = True
            #                 break
            #         # if not local_cought and k > 0.9 * len(self.true_sources):
            #         #     local_sample = x + sample
            #         #     local_p_vals = self.p(u)(local_sample)
            #         #     max_ind = np.argmax(local_p_vals)
            #         #     local_grads = np.linalg.norm(
            #         #         self.grad_p(u)(local_sample[max_ind])
            #         #     )
            #         #     logging.info("-" * 100)
            #         #     logging.info(f"max p: {local_p_vals[max_ind]}")
            #         #     logging.info(f"max grad norm: {local_grads}")
            #     logging.info(f"Number of true sources at distance 0.01*i: {cought}")

            if abs(objective_values[-1] - optimum) < 1e-10:
                break

            # far_points = 0
            # for i, x in enumerate(u.support):
            #     if (
            #         np.min(np.linalg.norm(x - self.true_sources, axis=1).flatten())
            #         > 0.2
            #     ):
            #         far_points += 1
            # logging.info(f"far points: {far_points}")
            # cought = np.zeros(10)

            # GCG step
            p_u = self.p(u)
            q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
            t = time.perf_counter()
            u_plus, success, epsilon, phi_val = self.lgcg_step(
                u=u,
                k=k,
                sampling=sampling,
                mode=mode,
                epsilon=epsilon,
                q_u=q_u,
                p_u=p_u,
                temperature=temperature,
                log_results=log_results,
            )
            search_time += time.perf_counter() - t

            # logging.info(objective_values[-1] - self.g(u.coefficients))
            if log_results:
                if self.test_F:
                    logging.info(
                        f"{k}: choice: {choice_index}, lazy: {success}, support: {len(u.support)}, epsilon: {epsilon:.3E}, phi: {phi_val:.3E}, test_loss: {self.test_F(u):.3E} objective: {self.j(u):.14E}"
                    )
                else:
                    logging.info(
                        f"{k}: choice: {choice_index}, lazy: {success}, support: {len(u.support)}, epsilon: {epsilon:.3E}, phi: {phi_val:.3E}, objective: {self.j(u):.14E}"
                    )
            k += 1
        if self.test_F:
            logging.info(
                f"Converged in {times[-1]:.3E} seconds with sparsity {len(u.support)} to test value {self.test_F(u):.3E} and objective value {objective_values[-1]:.14E}"
            )
        else:
            logging.info(
                f"Converged in {times[-1]:.3E} seconds with sparsity {len(u.support)} to objective value {objective_values[-1]:.14E} and residual {(objective_values[-1]-optimum):.14E}"
            )
        if log_results:
            logging.info(
                f"search time: {search_time:.3E}, coef time: {coef_time:.3E}, merging time: {merging_time:.3E}, newton time: {newton_time:.3E}"
            )
        return (
            u,
            np.array(times),
            np.array(supports),
            np.array(objective_values),
            np.array(loss_values),
            us,
        )
