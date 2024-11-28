import numpy as np
import scipy as sp
import logging
from typing import Callable
from lib.ssn import SSN
from lib.measure import Measure

logging.basicConfig(
    level=logging.DEBUG,
)


class SPDAP_Omega:
    # An implementation of the stochastic Omega sampling approach to finite SPDAP

    def __init__(
        self,
        alpha: float,
        Omega: np.ndarray,
        target: np.ndarray,
        k: Callable,
        g: Callable,
        f: Callable,
        p: Callable,
        norm_K_star_L: float,
        norm_K_star: float,
        gamma: float,
        theta: float,
        sigma: float,
    ) -> None:
        self.target = target
        self.k = k
        self.f = f
        self.g = g
        self.p = p
        self.alpha = alpha
        self.sigma = sigma
        self.theta = theta
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        self.p_lipschitz = norm_K_star_L
        self.norm_K_star = norm_K_star
        self.L = 1
        self.gamma = gamma
        self.u_0 = Measure()
        self.j = lambda u: self.f(u) + self.g(u.coefficients)
        self.rho = lambda u: u.duality_pairing(k) - self.target
        self.M = min(self.j(self.u_0) / self.alpha, 10)  # Bound on the norm of iterates
        self.C = 4 * self.L * self.M**2 * self.norm_K_star**2
        self.c = self.norm_K_star * self.L / np.sqrt(self.gamma)
        self.machine_precision = 1e-12

    def find_x_k(self, p_u: Callable, tol: float, lipschitz: float) -> tuple:
        # 1D adaptive grid optimization
        optimal_value = self.alpha
        optimal_x = None
        mesh_size = (self.Omega[0][1] - self.Omega[0][0]) / 10
        Phi_bound = self.M * (optimal_value - self.alpha + mesh_size * lipschitz)
        point_counter = 0
        while lipschitz * mesh_size > 3 * (optimal_value - self.alpha):
            mesh_size = mesh_size / 10
            incumbent_x = np.array([self.Omega[0][0]])
            while incumbent_x[0] < self.Omega[0][1]:
                point_counter += 1
                incumbent_value = np.abs(p_u(incumbent_x))
                if incumbent_value > optimal_value:
                    optimal_x = incumbent_x.copy()
                    optimal_value = incumbent_value
                jump_size = np.array(
                    [max(mesh_size, (optimal_value - incumbent_value) / lipschitz)]
                )
                incumbent_x += jump_size
            Phi_bound = self.M * (optimal_value - self.alpha + mesh_size * lipschitz)
            if Phi_bound < tol:
                logging.info(
                    f"Search complete. Optimal value: {optimal_value:.3E}, mesh size: {mesh_size:.3E}, evaluated points: {point_counter}"
                )
                return optimal_x, True, Phi_bound
        logging.info(
            f"Search complete. Optimal value: {optimal_value:.3E}, mesh size: {mesh_size:.3E}, evaluated points: {point_counter}"
        )
        return optimal_x, False, Phi_bound

    def solve_exact(self, tol: float) -> dict:
        u = self.u_0
        p_u = self.p(u)
        rho = self.rho(u)
        lipschitz = self.p_lipschitz * np.linalg.norm(rho)  # Lipschitz constant of P_k
        k = 0
        while True:
            x_k, stop, Phi_bound = self.find_x_k(p_u, tol, lipschitz)
            if stop:
                break  # Stopping criterion reached
            v_k = Measure(support=np.array([x_k]), coefficients=[1])
            eta = min(1, Phi_bound / self.C)
            u_plus = u * (1 - eta) + v_k * eta
            # Low-dimensional optimization
            K_support = np.transpose(np.array([self.k(x) for x in u_plus.support]))
            ssn = SSN(K=K_support, alpha=self.alpha, target=self.target, M=self.M)
            u_raw = ssn.solve(tol=self.machine_precision, u_0=u_plus.coefficients)
            u_raw[np.abs(u_raw) < self.machine_precision] = 0
            u = Measure(
                support=u_plus.support[u_raw != 0].copy(),
                coefficients=u_raw[u_raw != 0].copy(),
            )
            p_u = self.p(u)
            rho = self.rho(u)
            lipschitz = self.p_lipschitz * np.linalg.norm(rho)

            k += 1
            logging.info(f"{k}: Phi_bound {Phi_bound}, support {u.support}")
        logging.info(
            f"SGCG converged in {k} iterations to tolerance {tol:.3E} with final sparsity of {len(u.coefficients)}"
        )
        return u

    def get_sample_size(self, confidence: float, nu: float) -> int:
        # Sample size for a uniform distribution in Omega
        dims = self.Omega.shape[0]
        total_vol = 1
        for bounds in self.Omega:
            total_vol *= bounds[1] - bounds[0]
        area_vol = np.pi ** (dims / 2) * nu**dims / sp.special.gamma(dims / 2 + 1)
        inner_part = 1 - area_vol / total_vol
        size = 1
        while inner_part > 1 - confidence:
            size += 1
            inner_part *= inner_part
        return size

    def sample_omega(self, size: int) -> np.ndarray:
        # Generate a uniform sample of size `size` in Omega
        columns = []
        for bounds in self.Omega:
            columns.append(
                np.random.sample((size, 1)) * (bounds[1] - bounds[0]) + bounds[0]
            )
        return np.concatenate(columns, axis=1)

    def get_mu(self, u: Measure) -> tuple:
        mu_tilde = self.M
        mu_bar = 0
        for x in u.support:
            current_mu = 0
            for pos, coef in zip(u.support, u.coefficients):
                if np.linalg.norm(x[0] - pos[0]) < 2 * self.R:
                    current_mu += coef
            if current_mu > mu_bar:
                mu_bar = current_mu
            if current_mu < mu_tilde:
                mu_tilde = current_mu
        return mu_tilde, mu_bar

    def sample_x_k(
        self, p_u: Callable, q_u: float, tol: float, lipschitz: float, confidence: float
    ) -> tuple:
        nu_u = (self.Omega[0][1] - self.Omega[0][0]) / 100
        incumbent_x = self.sample_omega(1)[0]
        incumbent_value = np.abs(p_u(incumbent_x))
        phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
        while phi_ux < 3 * self.M * lipschitz * nu_u:
            if self.M * lipschitz * nu_u < 0.25 * tol:
                logging.info("Optimality reached.")
                return incumbent_x, True, phi_ux
            nu_u /= 2
            n_u = self.get_sample_size(confidence, nu_u)
            sample = self.sample_omega(n_u)
            for x in sample:
                P_value = np.abs(p_u(x))
                if P_value > incumbent_value:
                    incumbent_x = x.copy()
                    incumbent_value = P_value
                    phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
            logging.info(
                f"Sample step complete. Incumbent value: {incumbent_value:.3E}, mesh size: {nu_u:.3E}, sample size: {n_u}"
            )
        logging.info("Sampling comlete.")
        return incumbent_x, False, phi_ux

    def construct_v_tilde(self, u: Measure, x_k: np.ndarray) -> Measure:
        new_support = []
        new_coefficients = []
        mu = 0
        for pos, coef in zip(u.support, u.coefficients):
            if np.linalg.norm(pos[0] - x_k[0]) > 2 * self.R:
                new_support.append(pos)
                new_coefficients.append(coef)
            else:
                mu += coef
        new_support.append(x_k)
        new_coefficients.append(mu)
        return Measure(new_support, new_coefficients)

    def solve(self, tol: float, confidence: float) -> dict:
        u = self.u_0
        p_u = self.p(u)
        q_u = self.g(u.coefficients) - u.duality_pairing(self.p_u)
        rho = self.rho(u)
        lipschitz = self.p_lipschitz * np.linalg.norm(rho)  # Lipschitz constant of P_k
        Psi = self.gamma * self.sigma**2 / (16 * self.norm_K_star**2 * self.L**2)
        k = 0
        s = 0
        while True:
            if k > 1:
                # Low-dimensional optimization
                K_support = np.transpose(np.array([self.k(x) for x in u_plus.support]))
                ssn = SSN(K=K_support, alpha=self.alpha, target=self.target, M=self.M)
                u_raw = ssn.solve(tol=Psi, u_0=u_plus.coefficients)
                u_raw[np.abs(u_raw) < self.machine_precision] = 0
                u = Measure(
                    support=u_plus.support[u_raw != 0].copy(),
                    coefficients=u_raw[u_raw != 0].copy(),
                )
                p_u = self.p(u)
                q_u = self.g(u.coefficients) - u.duality_pairing(self.p_u)
                rho = self.rho(u)
                lipschitz = self.p_lipschitz * np.linalg.norm(rho)

            # Non-convex problem
            x_k, stop, phi_bound = self.sample_x_k(p_u, q_u, tol, lipschitz, confidence)
            if stop:
                break  # Stopping criterion reached

            # Check for recompute
            if 8 * np.sqrt(Psi) * self.c * self.M > phi_bound:
                s += 1
                logging.info(f"Recompute {s}")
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
            mu_tilde, mu_bar = self.get_mu(u)
            v_tilde = self.construct_v_tilde(u, x_k)
            eta_tilde = np.min(
                1,
                mu_tilde
                * self.theta
                / (160 * (self.L**2) * self.norm_K_star * mu_bar**2),
            )  # CHECK THE SIGN IN THE ELEMENTS THAT FORM MU!!!
            u_tilde = u * (1 - eta_tilde) + v_tilde * eta_tilde

            if self.j(u_hat) < self.j(u_tilde):
                u_plus = u_hat * 1
            else:
                u_plus = u_tilde * 1
            k += 1
            logging.info(f"{k}: Phi_bound {phi_bound}, support {u.support}")
        logging.info(
            f"SGCG converged in {k} iterations to tolerance {tol:.3E} with final sparsity of {len(u.coefficients)}"
        )
        return u
