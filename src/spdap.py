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
        self.residuum = lambda u: u.duality_pairing(self.kappa) - self.target
        self.M = min(self.j(self.u_0) / self.alpha, 10)  # Bound on the norm of iterates
        self.c = self.norm_K_star * self.L / np.sqrt(self.gamma)
        self.machine_precision = 1e-12
        self.mesh_resolution = mesh_resolution

    def get_sample_size(
        self, confidence: float, mesh: float, domain: np.ndarray
    ) -> int:
        # Sample size for a uniform distribution in the given sampling region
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

    def sample_domain(self, size: int, domain: np.ndarray) -> np.ndarray:
        # Generate a uniform sample of shape (size,domain.shape[0]) in the given domain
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
        domain = self.Y if sample_region == "Y" else self.Omega
        incumbent_x = self.sample_domain(1, domain)[0]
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
        residuum_u: np.ndarray,
        q_u: float,
        tol: float,
        lipschitz: float,
        sample_region: str,
    ) -> tuple:
        # 1D adaptive grid optimization
        domain = self.Y if sample_region == "Y" else self.Omega
        mesh = (domain[0][1] - domain[0][0]) / self.mesh_resolution
        incumbent_x, incumbent_value = self.get_incumbent(u, p_u, sample_region)
        phi_ux = 0  # we want to grid at least once
        point_counter = 0
        built_grid = False
        while phi_ux < 3 * self.M * lipschitz * mesh:
            if self.M * lipschitz * mesh < 0.25 * tol and built_grid:
                logging.info("Optimality reached.")
                return incumbent_x, True, phi_ux
            mesh /= 2
            x = np.array([domain[0][0]])
            while x[0] < domain[0][1]:
                point_counter += 1
                P_value = (
                    np.abs(p_u(x))
                    if sample_region == "Omega"
                    else np.abs(x @ residuum_u)
                )
                if P_value > incumbent_value:
                    incumbent_x = x.copy()
                    incumbent_value = P_value
                jump_size = np.array(
                    [max(mesh, (incumbent_value - P_value) / lipschitz)]
                )
                x += jump_size
            built_grid = True
            phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
        logging.info(
            f"Construction step complete. Optimal value: {incumbent_value:.3E}, mesh size: {mesh:.3E}, evaluated points: {point_counter}"
        )
        return incumbent_x, False, phi_ux

    def sample_x_k(
        self,
        u: Measure,
        p_u: Callable,
        residuum_u: np.ndarray,
        q_u: float,
        tol: float,
        lipschitz: float,
        confidence: float,
        sample_region: str,
    ) -> tuple:
        domain = self.Y if sample_region == "Y" else self.Omega
        mesh = domain[0][1] - domain[0][0]
        incumbent_x, incumbent_value = self.get_incumbent(u, p_u, sample_region)
        # phi_ux = np.max(self.M * (incumbent_value - self.alpha), 0) + q_u
        phi_ux = 0  # we want to sample at least once
        sampled = False
        while phi_ux < 3 * self.M * lipschitz * mesh:
            now = time.time()
            if self.M * lipschitz * mesh < 0.25 * tol and sampled:
                logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
                return incumbent_x, True, phi_ux
            mesh /= 2
            N_u = self.get_sample_size(confidence, mesh, domain)
            sample = self.sample_domain(N_u, domain)
            sampled = True
            if sample_region == "Y":
                features = sample
                P_values = np.abs(np.array(features) @ residuum_u)
            else:  # Sampling over Omega
                with multiprocess.Pool() as pool:
                    features_list = pool.map(self.kappa, sample)
                    features = np.array(features_list)
            P_values = np.abs(features @ residuum_u)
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

    def project_into_domain(self, x: np.ndarray, domain: np.ndarray) -> np.ndarray:
        # Project a point into domain
        for dimension, bounds in enumerate(domain):
            x[dimension] = min(max(x[dimension], bounds[0]), bounds[1])
        return x

    def determine_step_size_metropolis(
        self, domain_dimension: int, mesh: float
    ) -> float:
        # Determine variance needed for sampled points to be within the mesh at given probability
        probability_interval = [0.94, 0.96]
        incumbent_variance = 1
        variance_lower = incumbent_variance
        variance_upper = -1
        incumbent_probability = sp.special.gammainc(
            domain_dimension / 2, 0.5 * mesh**2 / incumbent_variance
        )
        while (incumbent_probability < probability_interval[0]) or (
            incumbent_probability > probability_interval[1]
        ):
            if incumbent_probability < probability_interval[0]:
                variance_lower = incumbent_variance
            elif incumbent_probability > probability_interval[1]:
                variance_upper = incumbent_variance
            if variance_upper <= variance_lower:
                # Upper bound not yet found
                incumbent_variance *= 2
            else:
                # Binary search
                incumbent_variance = (variance_lower + variance_upper) / 2
            incumbent_probability = sp.special.gammainc(
                domain_dimension / 2, 0.5 * mesh**2 / incumbent_variance
            )
        return incumbent_variance

    def metropolis_hastings(
        self,
        x: np.ndarray,
        x_val: float,
        p_u: Callable,
        domain: np.ndarray,
        mesh: float,
    ) -> tuple:
        # One step of the Metropolis-Hastings algorithm
        step_size = self.determine_step_size_metropolis(domain.shape[0], mesh)
        x_new_raw = np.random.multivariate_normal(x, step_size * np.eye(x.shape[0]))
        x_new = self.project_into_domain(x_new_raw, domain)
        x_new_val = np.abs(p_u(x_new))
        acceptance = x_new_val / x_val
        if acceptance < 1:
            # Check probabilistically if to accept the new point
            threshold = np.random.uniform()
            if acceptance > threshold:
                return x_new, x_new_val, True  # Accept new point
            else:
                return x, x_val, False  # Reject new point
        else:
            return x_new, x_new_val, True  # Accept new point

    def separate_points(
        self,
        tuples: list,  # sorted by value in descending order
        mesh: float,
        mesh_reduction: float,
        best_val: float,
        lipschitz: float,
    ) -> list:
        # Remove points based on overlap and current best value, for MCMC
        overlap_threhsold = mesh_reduction * mesh
        chains = []
        for x, val in tuples:
            if val + lipschitz * mesh > best_val:
                redundant = False
                for chain_x, chain_val in chains:
                    if np.linalg.norm(x - chain_x) < overlap_threhsold:
                        redundant = True
                        break
                if not redundant:
                    chains.append((x, val))
        return chains

    def sample_x_k_mcmc(
        self,
        u: Measure,
        lipschitz: float,
        p_u: Callable,
        sample_region: str,
        tol: float,
        q_u: float,
        mesh_reduction_factor: float = 40,
    ) -> tuple:
        N = 1000  # sample size
        domain = self.Y if sample_region == "Y" else self.Omega
        mesh_reduction = 1 / (mesh_reduction_factor ** (1 / domain.shape[0]))
        mesh = 1  # max([bound[1] - bound[0] for bound in domain])

        if len(u.support):
            initial_x = u.support
        else:
            initial_x = self.sample_domain(1, domain)
        initial_tuples = [(x, np.abs(p_u(x))) for x in initial_x]
        initial_tuples_sorted = sorted(initial_tuples, key=lambda _: _[1], reverse=True)
        best_x = initial_tuples_sorted[0][0]
        best_val = initial_tuples_sorted[0][1]
        active_tuples = initial_tuples_sorted

        phi_ux = 0  # we want to sample at least once
        sampled = False
        while phi_ux < 3 * self.M * lipschitz * mesh:
            now = time.time()
            if self.M * lipschitz * mesh < 0.25 * tol and sampled:
                logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
                return best_x, True, phi_ux
            active_tuples_sorted = sorted(
                active_tuples, key=lambda _: _[1], reverse=True
            )
            chains_tuples = self.separate_points(
                active_tuples_sorted, mesh, mesh_reduction, best_val, lipschitz
            )
            mesh = mesh_reduction * mesh
            for _ in range(N):
                for i, (x, x_val) in enumerate(chains_tuples):
                    x_new, x_new_val, accepted = self.metropolis_hastings(
                        x, x_val, p_u, domain, mesh
                    )
                    if accepted:
                        chains_tuples[i] = (x_new, x_new_val)
                        if x_new_val + lipschitz * mesh > best_val:
                            active_tuples.append((x_new, x_new_val))
                            if x_new_val > best_val:
                                best_x = x_new
                                best_val = x_new_val
            sampled = True
            phi_ux = np.max(self.M * (best_val - self.alpha), 0) + q_u
            logging.info(
                f"Sample step complete. {len(chains_tuples)} chains, mesh: {mesh:.3E}, best: {best_val:.3E}, time: {time.time() - now:.3E}"
            )
        logging.info("Sampling comlete.")
        return best_x, False, phi_ux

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

    def low_dimensional_step(self, u_plus: Measure, Psi: float) -> Measure:
        K_support = np.transpose(np.array([self.kappa(x) for x in u_plus.support]))
        ssn = SSN(K=K_support, alpha=self.alpha, target=self.target, M=self.M)
        u_raw = ssn.solve(tol=Psi, u_0=u_plus.coefficients)
        u_raw[np.abs(u_raw) < self.machine_precision] = 0
        # Reconstruct u
        u = Measure(
            support=u_plus.support[u_raw != 0].copy(),
            coefficients=u_raw[u_raw != 0].copy(),
        )
        return u

    def gcg_step(
        self,
        phi_bound: float,
        q: float,
        x: np.ndarray,
        p_u: Callable,
        k: int,
        u: Measure,
    ) -> Measure:
        if phi_bound == q:
            v = Measure()
        else:
            v = Measure(support=np.array([x]), coefficients=[self.M * np.sign(p_u(x))])
        eta = 4 / (k + 5)
        u_hat = u * (1 - eta) + v * eta
        return u_hat

    def accelerated_step(self, u: Measure, p_u: Callable, x: np.ndarray):
        nu_tilde, nu_bar = self.get_nu(u, p_u)
        v_check = self.construct_v_check(u, p_u, x)
        eta_check = min(
            1,
            nu_tilde * self.theta / (160 * (self.L**2) * self.norm_K_star * nu_bar**2),
        )
        u_check = u * (1 - eta_check) + v_check * eta_check
        return u_check

    def solve(
        self,
        tol: float,
        confidence: float,
        exact: bool = False,
        sampling: str = "stochastic",
        sample_region: str = "Omega",
    ) -> dict:
        u = self.u_0
        p_u = self.p(u)
        q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
        residuum_u = self.residuum(u)
        lipschitz = (
            np.linalg.norm(residuum_u)
            if sample_region == "Y"
            else self.p_lipschitz * np.linalg.norm(residuum_u)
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
                # Low-dimensional step
                u = self.low_dimensional_step(u_plus, Psi)

                p_u = self.p(u)
                q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
                residuum_u = self.residuum(u)
                lipschitz = lipschitz = (
                    np.linalg.norm(residuum_u)
                    if sample_region == "Y"
                    else self.p_lipschitz * np.linalg.norm(residuum_u)
                )
                logging.info(
                    f"{k}: Phi_bound {phi_bound:.3E}, support {u.support}, lipschitz: {lipschitz:.3E}"
                )
                logging.info("==============================================")

            # Non-convex problem
            if sampling == "stochastic":
                x_k, stop, phi_bound = self.sample_x_k(
                    u, p_u, residuum_u, q_u, tol, lipschitz, confidence, sample_region
                )
            elif sampling == "deterministic":
                x_k, stop, phi_bound = self.construct_x_k(
                    u, p_u, residuum_u, q_u, tol, lipschitz, sample_region
                )
            elif sampling == "mcmc":
                x_k, stop, phi_bound = self.sample_x_k_mcmc(
                    u, lipschitz, p_u, sample_region, tol, q_u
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
            u_hat = self.gcg_step(phi_bound, q_u, x_k, p_u, k, u)

            # Construct accelerated step
            if len(u.coefficients):
                u_check = self.accelerated_step(u, p_u, x_k)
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
