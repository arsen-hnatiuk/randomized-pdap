import numpy as np
import scipy as sp
import logging
import multiprocess
import time
from typing import Callable
from lib.ssn import SSN
from lib.measure import Measure

logging.basicConfig(
    level=logging.DEBUG,
)


class SPDAP:
    # An implementation of the stochastic Omega sampling approach to finite SPDAP

    def __init__(
        self,
        alpha: float,
        Omega: np.ndarray,
        Y: np.ndarray,
        target: np.ndarray,
        kappa: Callable,
        inverse_kappa: Callable,
        g: Callable,
        f: Callable,
        p: Callable,
        R: float,
        norm_K_star_L: float,
        norm_K_star: float,
        gamma: float,
        theta: float,
        sigma: float,
        mesh_resolution: int = 100,
    ) -> None:
        self.target = target
        self.kappa = kappa
        self.inverse_kappa = inverse_kappa  # Only for Y sampling
        self.f = f
        self.g = g
        self.p = p
        self.R = R
        self.alpha = alpha
        self.sigma = sigma
        self.theta = theta
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        self.Y = Y
        self.p_lipschitz = norm_K_star_L
        self.norm_K_star = norm_K_star
        self.L = 1
        self.gamma = gamma
        self.u_0 = Measure()
        self.j = lambda u: self.f(u) + self.g(u.coefficients)
        self.rho = lambda u: u.duality_pairing(self.kappa) - self.target
        self.M = min(self.j(self.u_0) / self.alpha, 10)  # Bound on the norm of iterates
        self.c = self.norm_K_star * self.L / np.sqrt(self.gamma)
        self.machine_precision = 1e-12
        self.mesh_resolution = mesh_resolution

    def get_sample_size(
        self, confidence: float, mesh: float, sample_region: str
    ) -> int:
        # Sample size for a uniform distribution in the given sampling region
        domain = self.Y if sample_region == "Y" else self.Omega
        dims = domain.shape[0]
        total_vol = 1
        for bounds in domain:
            total_vol *= bounds[1] - bounds[0]
        area_vol = np.pi ** (dims / 2) * mesh**dims / sp.special.gamma(dims / 2 + 1)
        inner_part_original = 1 - area_vol / total_vol
        inner_part = inner_part_original
        size = 1
        while inner_part > 1 - confidence:
            size += 1
            inner_part *= inner_part_original
        return size

    def sample_domain(self, size: int, sample_region: str) -> np.ndarray:
        # Generate a uniform sample of shape (size,domain.shape[0]) in the given domain
        domain = self.Y if sample_region == "Y" else self.Omega
        columns = []
        for bounds in domain:
            columns.append(
                np.random.sample((size, 1)) * (bounds[1] - bounds[0]) + bounds[0]
            )
        matrix = np.concatenate(columns, axis=1)
        return matrix

    def get_nu(self, u: Measure, p_u: Callable) -> tuple:
        nu_tilde = self.M
        nu_bar = 0
        for x in u.support:
            current_nu = 0
            for pos, coef in zip(u.support, u.coefficients):
                if np.linalg.norm(x[0] - pos[0]) < 2 * self.R and np.sign(
                    coef
                ) == np.sign(p_u(pos)):
                    current_nu += np.abs(coef)
            if current_nu > nu_bar:
                nu_bar = current_nu
            if current_nu < nu_tilde:
                nu_tilde = current_nu
        return nu_tilde, nu_bar

    def get_incumbent(self, u: Measure, p_u: Callable, sample_region: str) -> tuple:
        incumbent_x = self.sample_domain(1, sample_region)[0]
        if sample_region == "Y":
            incumbent_x = self.inverse_kappa(incumbent_x)
        incumbent_value = np.abs(p_u(incumbent_x))
        for pos in u.support:
            P_value = np.abs(p_u(pos))
            if P_value > incumbent_value:
                incumbent_x = pos.copy()
                incumbent_value = P_value
        return incumbent_x, incumbent_value

    def construct_x_k(
        self,
        u: Measure,
        p_u: Callable,
        rho: np.ndarray,
        q_u: float,
        tol: float,
        lipschitz: float,
        sample_region: str,
    ) -> tuple:
        # 1D adaptive grid optimization
        domain = self.Y if sample_region == "Y" else self.Omega
        mesh = (domain[0][1] - domain[0][0]) / self.mesh_resolution
        incumbent_x, incumbent_value = self.get_incumbent(u, p_u, sample_region)
        phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
        point_counter = 0
        while phi_ux < 3 * self.M * lipschitz * mesh:
            if self.M * lipschitz * mesh < 0.25 * tol:
                logging.info("Optimality reached.")
                return incumbent_x, True, phi_ux
            mesh /= 2
            x = np.array([domain[0][0]])
            while x[0] < domain[0][1]:
                point_counter += 1
                P_value = (
                    np.abs(p_u(x)) if sample_region == "Omega" else np.abs(x @ rho)
                )
                if P_value > incumbent_value:
                    incumbent_x = x.copy()
                    incumbent_value = P_value
                jump_size = np.array(
                    [max(mesh, (incumbent_value - P_value) / lipschitz)]
                )
                x += jump_size
            phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
        logging.info(
            f"Construction step complete. Optimal value: {incumbent_value:.3E}, mesh size: {mesh:.3E}, evaluated points: {point_counter}"
        )
        return incumbent_x, False, phi_ux

    def sample_x_k(
        self,
        u: Measure,
        p_u: Callable,
        rho: np.ndarray,
        q_u: float,
        tol: float,
        lipschitz: float,
        confidence: float,
        sample_region: str,
    ) -> tuple:
        # evaluate_p = lambda x: self.kappa(x)
        domain = self.Y if sample_region == "Y" else self.Omega
        mesh = (domain[0][1] - domain[0][0]) / 100
        incumbent_x, incumbent_value = self.get_incumbent(u, p_u, sample_region)
        phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
        while phi_ux < 3 * self.M * lipschitz * mesh:
            now = time.time()
            if self.M * lipschitz * mesh < 0.25 * tol:
                logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
                return incumbent_x, True, phi_ux
            mesh /= 2
            N_u = self.get_sample_size(confidence, mesh, sample_region)
            sample = self.sample_domain(N_u, sample_region)
            if sample_region == "Y":
                features = sample
                P_values = np.abs(np.array(features) @ rho)
            else:  # Sampling over Omega
                with multiprocess.Pool() as pool:
                    features_list = pool.map(self.kappa, sample)
                    features = np.array(features_list)
            P_values = np.abs(features @ rho)
            ind = np.argmax(P_values)
            if P_values[ind] > incumbent_value:
                if sample_region == "Y":
                    incumbent_x = self.inverse_kappa(features[ind].copy())
                else:
                    incumbent_x = sample[ind].copy()
                incumbent_value = P_values[ind]
                phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
            logging.info(
                f"Sample step complete. Incumbent: {incumbent_value:.3E}, mesh: {mesh:.3E}, {N_u} points, time: {time.time() - now:.3E}"
            )
        logging.info("Sampling comlete.")
        return incumbent_x, False, phi_ux

    def construct_v_check(self, u: Measure, p_u: Callable, x_k: np.ndarray) -> Measure:
        new_support = []
        new_coefficients = []
        nu = 0
        for pos, coef in zip(u.support, u.coefficients):
            if np.linalg.norm(pos - x_k) > 2 * self.R and np.sign(coef) == np.sign(
                p_u(pos)
            ):
                new_support.append(pos)
                new_coefficients.append(coef)
            else:
                nu += np.abs(coef)
        new_support.append(x_k)
        new_coefficients.append(nu * np.sign(p_u(x_k)))
        return Measure(new_support, new_coefficients)

    def solve(
        self,
        tol: float,
        confidence: float,
        exact: bool = False,
        stochastic: bool = True,
        sample_region: str = "Omega",
    ) -> dict:
        u = self.u_0
        p_u = self.p(u)
        q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
        rho = self.rho(u)
        lipschitz = (
            np.linalg.norm(rho)
            if sample_region == "Y"
            else self.p_lipschitz * np.linalg.norm(rho)
        )  # Lipschitz constant of P_k
        if exact:
            Psi = self.machine_precision
        else:
            Psi = self.gamma * self.sigma**2 / (16 * self.norm_K_star**2 * self.L**2)
        k = 0
        s = 0
        phi_bounds = []
        initial_time = time.time()
        times = []
        supports = []
        objective_values = []
        while True:
            if k > 0:
                # Low-dimensional optimization
                K_support = np.transpose(
                    np.array([self.kappa(x) for x in u_plus.support])
                )
                ssn = SSN(K=K_support, alpha=self.alpha, target=self.target, M=self.M)
                u_raw = ssn.solve(tol=Psi, u_0=u_plus.coefficients)
                u_raw[np.abs(u_raw) < self.machine_precision] = 0
                u = Measure(
                    support=u_plus.support[u_raw != 0].copy(),
                    coefficients=u_raw[u_raw != 0].copy(),
                )
                p_u = self.p(u)
                q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
                rho = self.rho(u)
                lipschitz = lipschitz = (
                    np.linalg.norm(rho)
                    if sample_region == "Y"
                    else self.p_lipschitz * np.linalg.norm(rho)
                )
                logging.info(
                    f"{k}: Phi_bound {phi_bound:.3E}, support {u.support}, lipschitz: {lipschitz:.3E}"
                )
                logging.info("==============================================")

            # Non-convex problem
            if stochastic:
                x_k, stop, phi_bound = self.sample_x_k(
                    u, p_u, rho, q_u, tol, lipschitz, confidence, sample_region
                )
            else:
                x_k, stop, phi_bound = self.construct_x_k(
                    u, p_u, rho, q_u, tol, lipschitz, sample_region
                )
            # Update metrics
            phi_bounds.append(phi_bound)
            times.append(time.time() - initial_time)
            supports.append(len(u.coefficients))
            objective_values.append(self.j(u))
            if stop:
                break  # Stopping criterion reached

            # Check for recompute
            if (
                8 * np.sqrt(Psi) * self.c * self.M > phi_bound
                and Psi > self.machine_precision
            ):
                # Recompute
                s += 1
                logging.info(f"Recompute {s}, Psi: {Psi:.3E}")
                Psi /= 2
                continue

            # Construct GCG step
            if phi_bound == q_u:
                v_hat = Measure()
            else:
                v_hat = Measure(
                    support=np.array([x_k]), coefficients=[self.M * np.sign(p_u(x_k))]
                )
            eta_hat = 4 / (k + 5)
            u_hat = u * (1 - eta_hat) + v_hat * eta_hat

            # Construct accelerated step
            if len(u.coefficients):
                nu_tilde, nu_bar = self.get_nu(u, p_u)
                v_check = self.construct_v_check(u, p_u, x_k)
                eta_check = min(
                    1,
                    nu_tilde
                    * self.theta
                    / (160 * (self.L**2) * self.norm_K_star * nu_bar**2),
                )
                u_check = u * (1 - eta_check) + v_check * eta_check
            else:
                u_check = u_hat * 1

            if self.j(u_hat) < self.j(u_check):
                u_plus = u_hat * 1
            else:
                u_plus = u_check * 1
            k += 1
        logging.info(
            f"SGCG converged in {k} iterations to tolerance {tol:.3E} with final sparsity of {len(u.coefficients)}"
        )
        return u, Psi, phi_bounds, times, supports, objective_values
