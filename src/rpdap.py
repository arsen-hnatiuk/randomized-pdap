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


class RPDAP:
    # An implementation of the randomized Omega sampling approach to finite RPDAP

    def __init__(
        self,
        alpha: float,
        Omega: np.ndarray,
        j: Callable,
        g: Callable,
        p: Callable,
        grad_p: Callable,
        hess_p: Callable,
        global_search_resolution: int,
        objective_offset: float = 0,
        newton_tolerance: float = 5e-2,
        M: float = 1e6,
        ssn_steps: int = 1000,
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
    ) -> None:
        self.target = target
        self.kernel = kernel
        self.j = j
        self.f = f
        self.test_F = test_F
        self.grad_f = grad_f
        self.hess_f = hess_f
        self.g = g
        self.p = p
        self.grad_p = grad_p
        self.hess_p = hess_p
        self.alpha = alpha
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        self.M = M  # Bound on the norm of iterates
        self.Bredies_M = np.linalg.norm(self.target) ** 2 / (2 * self.alpha)
        self.machine_precision = 2e-13
        self.objective_offset = objective_offset
        self.ssn_steps = ssn_steps
        self.global_search_resolution = global_search_resolution
        self.newton_tolerance = newton_tolerance
        self.X = X
        self.reproducing_kernel = reproducing_kernel
        self.k_tilde = k_tilde
        self.k_tilde_sigma = k_tilde_sigma
        self.Omega_type = Omega_type
        self.simple_batch = simple_batch
        self.grad_batch = grad_batch
        self.sample_size = sample_size
        self.sampling_probability = sampling_probability
        self.search_method = search_method
        # self.consecutive_exits = 0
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

    def gcg_step(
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
        phi_val = max(self.M * (best_val - self.alpha), 0) + q_u
        if phi_val < epsilon:
            epsilon /= 2
        if phi_val > q_u:
            v = Measure(
                support=found_points, coefficients=self.M * np.sign(p_u(found_points))
            )
            # v = Measure(
            #     support=[found_points[0]],
            #     coefficients=[self.Bredies_M * np.abs(best_val) / self.alpha],
            # )
        else:
            v = Measure()
        eta = 4 / (k + 5)
        # def bredied_varphi(x):
        #     if x <= self.Bredies_M:
        #         return self.alpha * x
        #     else:
        #         return 0.5 * self.alpha * (x**2 + self.Bredies_M**2) / self.Bredies_M

        # eta = min(
        #     1,
        #     (
        #         self.alpha * np.linalg.norm(u.coefficients, ord=1)
        #         - bredied_varphi(np.linalg.norm(v.coefficients, ord=1))
        #         - u.duality_pairing(p_u)
        #         + v.duality_pairing(p_u)
        #     )
        #     / np.linalg.norm(
        #         u.duality_pairing(self.kernel) - v.duality_pairing(self.kernel)
        #     )
        #     ** 2,
        # )
        u_plus = u * (1 - eta) + v * eta
        return u_plus, success, epsilon, phi_val

    def solve(
        self,
        tol: float,
        optimum: float = 0,
        sampling: str = "stochastic",
        mode: str = "lazy",
        temperature: float = 1.0,
        u_0: Measure = Measure(),
        max_time: float = 3600.0,
        log_results: bool = True,
    ) -> dict:
        u = u_0 * 1
        # self.M = float(
        #     max(min(self.M, self.j(u) / self.alpha), 1)
        # )  # Bound on the norm of iterates
        epsilon = max(1, 0.25 * self.j(u))
        u_plus = u * 1
        k = 0
        initial_time = time.perf_counter()
        search_time = 0
        coef_time = 0
        times = []
        supports = []
        objective_values = []
        loss_values = []
        us = []
        # exits = 0
        while epsilon > tol and (time.perf_counter() - initial_time) < max_time:
            # if criterion < tol and mode == "lazy":
            #     break
            # elif criterion < tol and exits > self.consecutive_exits:
            #     break
            # elif criterion < tol:
            #     exits += 1
            # else:
            #     exits = 0

            if len(u_plus.coefficients):
                t = time.perf_counter()
                u = self.finite_dimensional_step(u_plus, log_results)  # u_plus.copy()
                coef_time += time.perf_counter() - t
                self.M = float(self.j(u) / self.alpha)

                # # Check ascent: indicator that something is wrong
                # if self.j(u) > objective_values[-1] + 1e-12:
                #     logging.warning(
                #         f"previous: {objective_values[-1]}, new: {self.j(u)}, gcg: {self.j(u_plus)}"
                #     )
                # if (self.j(u) - self.g(u.coefficients)) < 0 or np.linalg.norm(
                #     u.coefficients, ord=1
                # ) > self.M:
                #     logging.warning(
                #         f"f: {self.j(u)-self.g(u.coefficients)}, M: {self.M}, norm: {np.linalg.norm(u.coefficients, ord=1)}"
                #     )

            # Update metrics
            times.append(time.perf_counter() - initial_time)
            supports.append(len(u.coefficients))
            objective_values.append(self.j(u))
            if self.f:
                loss_values.append(2 * self.f(u.duality_pairing(self.kernel)))
            else:
                loss_values.append(None)
            us.append(u)

            # cought = np.zeros(10)
            # for x in self.true_sources:
            #     distances = np.linalg.norm(x - u.support, axis=1)
            #     for i in range(10):
            #         if any(distances < 0.01 * (i + 1)):
            #             cought[i:] += 1
            #             break
            # logging.info(f"Number of true sources at distance 0.01*i: {cought}")

            if abs(objective_values[-1] - optimum) < 1e-10:
                break

            # GCG step
            p_u = self.p(u)
            q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
            t = time.perf_counter()
            u_plus, success, epsilon, phi_val = self.gcg_step(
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

            if log_results:
                if self.test_F:
                    logging.info(
                        f"{k}: Lazy {success}, Phi {phi_val:.2E}, epsilon: {epsilon:.2E}, support {len(u.support)}, q_u {q_u:.2E}, test_loss: {self.test_F(u):.3E}, objective {self.j(u):.12E}"
                    )
                else:
                    logging.info(
                        f"{k}: Lazy {success}, Phi {phi_val:.2E}, epsilon: {epsilon:.2E}, support {len(u.support)}, q_u {q_u:.2E} objective {self.j(u):.12E}"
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
            logging.info(f"search time: {search_time:.3E}, coef time: {coef_time:.3E}")
        return (
            u,
            np.array(times),
            np.array(supports),
            np.array(objective_values),
            np.array(loss_values),
            us,
        )
