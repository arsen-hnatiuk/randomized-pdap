import numpy as np
import logging
import time
from typing import Callable
from lib.ssn import SSN
from lib.measure import Measure
from lib.global_search import GlobalSearch

logging.basicConfig(
    level=logging.DEBUG,
)


class SPDAP:
    # An implementation of the stochastic Omega sampling approach to finite SPDAP

    def __init__(
        self,
        alpha: float,
        Omega: np.ndarray,
        target: np.ndarray,
        kernel: Callable,
        g: Callable,
        f: Callable,
        grad_f: Callable,
        hess_f: Callable,
        p: Callable,
        grad_p: Callable,
        hess_p: Callable,
        global_search_resolution: int,
        newton_tolerance: float,
        M: float = 1e6,
        ssn_steps: int = 100,
    ) -> None:
        self.target = target
        self.kernel = kernel
        self.f = f
        self.grad_f = grad_f
        self.hess_f = hess_f
        self.g = g
        self.p = p
        self.grad_p = grad_p
        self.hess_p = hess_p
        self.alpha = alpha
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        self.u_0 = Measure()
        self.j = lambda u: self.f(u.duality_pairing(self.kernel)) + self.g(
            u.coefficients
        )
        self.M_0 = float(
            min(M, self.j(self.u_0) / self.alpha)
        )  # Bound on the norm of iterates
        self.M = self.M_0
        self.machine_precision = 1e-12
        self.ssn_steps = ssn_steps
        self.global_search_resolution = global_search_resolution
        self.newton_tolerance = newton_tolerance

    def finite_dimensional_step(
        self,
        u: Measure,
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
        )
        ssn_solution = ssn.solve(tol=self.machine_precision, u_0=u_0)
        u_plus = Measure(
            support=u.support[ssn_solution != 0].copy(),
            coefficients=ssn_solution[ssn_solution != 0].copy(),
        )
        candidates = [u_plus, u]
        values = [self.j(u_) for u_ in candidates]
        best_value = np.argmin(values)
        u_plus = candidates[best_value]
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
    ) -> tuple:
        global_search = GlobalSearch(
            Omega=self.Omega,
            M=self.M,
            global_search_resolution=self.global_search_resolution,
            alpha=self.alpha,
            len_target=len(self.target),
            grad_p=self.grad_p,
            hess_p=self.hess_p,
            mode=sampling,
            newton_tolerance=self.newton_tolerance,
        )
        best_val, best_point, success = global_search.solve(
            u, epsilon, q_u, p_u, temperature
        )
        if mode == "lazy" and not success:
            epsilon /= 2
        v = Measure(
            support=[best_point], coefficients=[self.M * np.sign(p_u(best_point)[0])]
        )
        eta = 4 / (k + 5)
        u_plus = u * (1 - eta) + v * eta
        phi_val = max(self.M * (best_val - self.alpha), 0) + q_u
        return u_plus, success, epsilon, phi_val

    def solve(
        self,
        tol: float,
        sampling: str = "stochastic",
        mode: str = "lazy",
        temperature: float = 1.0,
    ) -> dict:
        u = self.u_0 * 1
        if mode == "lazy":
            epsilon = max(1, 0.25 * self.j(u))
        else:
            epsilon = 1e10
        phi_val = np.inf
        u_plus = self.u_0 * 1
        p_u = self.p(u)
        q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
        k = 0
        initial_time = time.time()
        times = [time.time() - initial_time]
        supports = [0]
        objective_values = [self.j(u_plus)]
        while phi_val > tol:
            if len(u_plus.coefficients):
                # Low-dimensional step
                u = self.finite_dimensional_step(u_plus)
                p_u = self.p(u)
                q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
                self.M = float(self.j(u) / self.alpha)

            u_plus, success, epsilon, phi_val = self.gcg_step(
                u=u,
                k=k,
                sampling=sampling,
                mode=mode,
                epsilon=epsilon,
                q_u=q_u,
                p_u=p_u,
                temperature=temperature,
            )

            # # Update metrics
            times.append(time.time() - initial_time)
            supports.append(len(u.coefficients))
            objective_values.append(self.j(u))

            logging.info(
                f"{k}: Lazy {success}, Phi {phi_val:.3E}, q: {q_u:.3E}, support {u.support}, objective {self.j(u):.12E}"  # , lipschitz: {lipschitz:.3E}"
            )
            k += 1
        logging.info(
            f"Algorithm converged in {k} iterations to tolerance {tol:.3E} with final sparsity of {len(u.coefficients)}"
        )
        return u, times, supports, objective_values
