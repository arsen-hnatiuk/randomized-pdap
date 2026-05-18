import numpy as np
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
        j_N: Callable = None,
        target: np.ndarray = np.array([]),
        X: np.ndarray = np.array([]),
        reproducing_kernel: Callable = None,
        k_tilde: Callable = None,
        k_tilde_sigma: Callable = None,
        f: Callable = None,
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
        ssn_steps: int = 100,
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
        self.global_search_resolution = global_search_resolution
        self.grad_j_N = grad_j_N
        self.machine_precision = 1e-12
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

    def finite_dimensional_step_rkhs(
        self, u: Measure, log_results: bool = True
    ) -> Measure:
        support = u.support.flatten()
        diff_support = np.subtract.outer(support, support)
        hessian = self.k_tilde_sigma(diff_support)
        diff_X = np.subtract.outer(self.X, support)
        target_part = self.k_tilde(diff_X)
        finite_j = (
            lambda weights: 0.5 * weights.T @ hessian @ weights
            - np.sum(target_part @ weights) / len(self.X)
            + self.alpha * np.linalg.norm(weights, ord=1)
            + 1
        )
        local_p = (
            lambda weights: np.sum(target_part, axis=0) / len(self.X)
            - hessian @ weights
        )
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
        best_val, found_points, success = global_search.solve(
            u, epsilon, q_u, p_u, temperature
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

    def deflatten(self, update: np.ndarray) -> tuple:
        support_size = int(len(update) / (self.Omega.shape[0] + 1))
        update_coefficients = update[-support_size:].copy()
        update_positions = np.empty((support_size, self.Omega.shape[0]))
        for i in range(support_size):
            update_positions[i] = update[
                i * self.Omega.shape[0] : (i + 1) * self.Omega.shape[0]
            ].copy()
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
            logging.warning("Newton update not possible")
            update_direction = self.gradient_step(coefficients, positions, grad_j_z)
        update_coefficients, update_positions = self.deflatten(update_direction)
        coefficients_new = coefficients + update_coefficients
        positions_new = positions + update_positions
        positions_new = self.project_into_domain(positions_new)
        return positions_new, coefficients_new

    def gradient_step(
        self, coefficients: np.ndarray, positions: np.ndarray, gradient: np.ndarray
    ) -> tuple:
        # Armijo line search
        beta = 0.5
        sigma = 0.5
        grad_norm = np.linalg.norm(gradient) ** 2
        obj_val = self.j_N(coefficients, positions)
        for m in range(25):
            local_grad = -gradient * (beta**m)
            update_coefficients, update_positions = self.deflatten(local_grad)
            coefficients_new = coefficients + update_coefficients
            positions_new = positions + update_positions
            positions_new = self.project_into_domain(positions_new)
            obj_val_new = self.j_N(coefficients_new, positions_new)
            descent_term = sigma * (beta**m) * grad_norm
            if obj_val_new < obj_val - descent_term:
                break
        return local_grad

    def solve(
        self,
        tol: float,
        sampling: str = "stochastic",
        u_0: Measure = Measure(),
        mode: str = "lazy",
        temperature: float = 1.0,
        log_results: bool = True,
    ) -> tuple:
        self.M = min(self.M_0, float(self.j(u_0) / self.alpha))
        if mode == "lazy":
            epsilon = max(1, 0.25 * self.j(u_0))
        else:
            epsilon = 1e100
        k = 0
        initial_time = time.perf_counter()
        times = [time.perf_counter() - initial_time]
        supports = [0]
        objective_values = [self.j(u_0)]
        u = u_0.copy()
        phi_val = tol + 1
        loss_values = []
        us = []
        while phi_val > tol:
            success = "N/A"
            if len(u.coefficients):
                u_plus = self.finite_dimensional_step(
                    u,
                    log_results,
                )
            else:
                u_plus = u.copy()
            p_u = self.p(u_plus)
            q_u = self.g(u_plus.coefficients) - u_plus.duality_pairing(p_u)
            u_gcg, success, epsilon, phi_val = self.lgcg_step(
                u=u_plus,
                k=k,
                sampling=sampling,
                mode=mode,
                epsilon=epsilon,
                q_u=q_u,
                p_u=p_u,
                temperature=temperature,
                log_results=log_results,
            )
            if phi_val > tol:
                u = u_gcg.copy()
            else:
                break
            u_coef = self.finite_dimensional_step(
                u,
                log_results,
            )
            self.M = float(self.j(u_coef) / self.alpha)
            u_lm = self.local_merging(u_coef)
            if len(u_lm.coefficients):
                coefficients = u_lm.coefficients
                positions = u_lm.support
                if log_results:
                    logging.info(f"merged support: {u_lm.support}")
                    grad_p_u = self.grad_p(u_lm)
                    hess_p_u = self.hess_p(u_lm)
                    logging.info(grad_p_u(u_lm.support))
                    logging.info(hess_p_u(u_lm.support))
                    try:
                        e_vals = np.linalg.eigvals(
                            self.hess_f_N(coefficients, positions)
                        )
                        logging.info(
                            f"Eigenvalues of Hess f_N. min: {np.min(e_vals):.3E}, max: {np.max(e_vals):.3E}"
                        )
                    except np.linalg.LinAlgError:
                        pass
                start_obj = self.j(u_lm)
                if log_results:
                    logging.info(f"{k}: Newton step {0}: objective: {start_obj}")
                for _ in range(10):
                    positions_new, coefficients_new = self.newton_step(
                        positions=positions, coefficients=coefficients
                    )
                    positions = positions_new.copy()
                    coefficients = coefficients_new.copy()
                    u_newton = Measure(support=positions, coefficients=coefficients)
                    new_obj = self.j(u_newton)
                    if log_results:
                        logging.info(f"{k}: Newton step {_+1}: objective: {new_obj}")
                    if new_obj < start_obj:
                        start_obj = new_obj
                    else:
                        break
            else:
                u_newton = u_lm.copy()
            all_iterates = [
                u_newton,
                u_coef,
                u_lm,
            ]
            iterate_values = [self.j(iterate) for iterate in all_iterates]
            choice_index = np.nanargmin(iterate_values)
            u = all_iterates[choice_index].copy()

            # Update metrics
            times.append(time.perf_counter() - initial_time)
            supports.append(len(u.support))
            objective_values.append(self.j(u))
            if self.f:
                loss_values.append(2 * self.f(u.duality_pairing(self.kernel)))
            else:
                loss_values.append(None)
            us.append(u)

            if log_results:
                logging.info(
                    f"{k}: choice: {choice_index}, lazy: {success}, support: {u.support}, epsilon: {epsilon:.3E}, criterion: {phi_val:.3E}, objective: {self.j(u):.14E}"
                )
                logging.info(
                    "============================================================================================="
                )
            k += 1

            def t_vector(fct: Callable, a: np.ndarray):
                return np.sum(fct(np.subtract.outer(self.X, a)), axis=0) / len(self.X)

            def fct(w=u.coefficients, x=u.support.flatten()):
                D = x[:, None] - x[None, :]  # shape (n,n)

                K = self.k_tilde_sigma(D)

                first = 0.5 * np.sum((w[:, None] * w[None, :]) * K)
                second = np.sum(w * t_vector(self.k_tilde, x))
                logging.info(w * t_vector(self.k_tilde, x))

                return first - second + self.alpha * (np.linalg.norm(w, ord=1)) + 1

            obj = self.j_N(u.coefficients, u.support)
            grad = self.grad_j_N(u.coefficients, u.support)
            hess = self.hess_f_N(u.coefficients, u.support)
            direction = np.random.random(grad.shape) * 2 - 1
            direction /= np.linalg.norm(direction)
            h = 1e-7
            coef_dir, pos_dir = self.deflatten(direction)
            new_coefs = u.coefficients + h * coef_dir
            new_pos = u.support + h * pos_dir
            new_coefs_2 = u.coefficients + 2 * h * coef_dir
            new_pos_2 = u.support + 2 * h * pos_dir
            logging.info(f"obj error: {np.linalg.norm(fct()-self.j(u))}")
            logging.info(f"grad norm: {np.linalg.norm(grad)}")
            logging.info(f"hess norm: {np.linalg.norm(hess)}")
            logging.info(
                f"grad error: {np.linalg.norm(grad@direction-(self.j_N(new_coefs, new_pos)-obj)/h)/np.linalg.norm(grad)}"
            )
            logging.info(
                f"hess error: {np.linalg.norm((hess@direction)@direction-(self.j_N(new_coefs_2, new_pos_2)-2*self.j_N(new_coefs, new_pos)+obj)/(h**2))/np.linalg.norm(hess)}"
            )
        if log_results:
            logging.info(
                f"Converged in {times[-1]:.3E} seconds with sparsity {len(u.support)} to objective value {objective_values[-1]:.14E}"
            )
            logging.info("=" * 100)
            logging.info("=" * 100)
            logging.info("=" * 100)
        return u, times, supports, objective_values, loss_values, us
