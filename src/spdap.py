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
        mesh = 1  # domain[0][1] - domain[0][0]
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
                if len(sample) > 20000:
                    with multiprocess.Pool() as pool:
                        features_list = pool.map(self.kappa, sample)
                        features = np.array(features_list)
                else:
                    features = np.array([self.kappa(x) for x in sample])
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
        # Project an array into domain
        for i, bouds in zip(range(x.shape[1]), domain):
            column = x[:, i].copy()
            x[:, i] = np.clip(column, bouds[0], bouds[1])
        # for dimension, bounds in enumerate(domain):
        #     x[dimension] = min(max(x[dimension], bounds[0]), bounds[1])
        return x

    def determine_step_size_metropolis(
        self, domain_dimension: int, mesh: float
    ) -> float:
        # Determine variance needed for sampled points to be within the mesh at given probability
        probability_interval = [0.99, 0.999]
        incumbent_variance = (mesh**2) / domain_dimension  # initial value
        variance_upper = incumbent_variance
        variance_lower = 2 * incumbent_variance
        incumbent_probability = sp.special.gammainc(
            domain_dimension / 2, 0.5 * mesh**2 / incumbent_variance
        )
        while (incumbent_probability < probability_interval[0]) or (
            incumbent_probability > probability_interval[1]
        ):
            if incumbent_probability < probability_interval[0]:
                variance_upper = incumbent_variance
            elif incumbent_probability > probability_interval[1]:
                variance_lower = incumbent_variance
            if variance_upper <= variance_lower:
                # Upper bound not yet found
                incumbent_variance /= 2
            else:
                # Binary search
                incumbent_variance = (variance_lower + variance_upper) / 2
            incumbent_probability = sp.special.gammainc(
                domain_dimension / 2, 0.5 * mesh**2 / incumbent_variance
            )
        return incumbent_variance

    def separate_points(
        self,
        xs: np.ndarray,
        vals: np.ndarray,
        mesh: float,
        best_val: float,
        lipschitz: float,
    ) -> list:
        # Remove points based on overlap and current best value, for MCMC
        relevant_indices = vals > best_val - lipschitz * mesh
        filtered_xs = xs[relevant_indices]
        filtered_vals = vals[relevant_indices]

        sorted_indices = np.argsort(filtered_vals)[::-1]
        sorted_xs = filtered_xs[sorted_indices]
        sorted_vals = filtered_vals[sorted_indices]

        min_distance = max(self.R, mesh)
        chains_xs = np.array([sorted_xs[0]])
        chains_vals = np.array([sorted_vals[0]])
        for x, val in zip(sorted_xs[1:], sorted_vals[1:]):
            distances = np.linalg.norm(chains_xs - x, axis=1)
            if all(distances > min_distance):
                chains_xs = np.append(chains_xs, [x], axis=0)
                chains_vals = np.append(chains_vals, val)
        return chains_xs, chains_vals, sorted_xs, sorted_vals

    def sample_x_k_mcmc(
        self,
        u: Measure,
        residuum_u: np.ndarray,
        q_u: float,
        tol: float,
        lipschitz: float,
        sample_region: str,
        mesh_reduction_factor: float = 20,
    ) -> tuple:
        N = 90  # sample size 99% confidence
        domain = self.Y if sample_region == "Y" else self.Omega
        mesh_reduction = 1 / (mesh_reduction_factor ** (1 / domain.shape[0]))
        mesh = max([bound[1] - bound[0] for bound in domain])

        if len(u.support):
            active_xs = u.support
        else:
            active_xs = self.sample_domain(1, domain)
        active_features = np.array([self.kappa(x) for x in active_xs])
        active_vals = np.abs(active_features @ residuum_u)
        best_index = np.argmax(active_vals)
        best_val = active_vals[best_index]
        best_x = active_xs[best_index]

        phi_ux = 0  # we want to sample at least once
        sampled = False
        while phi_ux < 3 * self.M * lipschitz * mesh:
            now = time.time()
            featurization_time = 0
            if self.M * lipschitz * mesh < 0.25 * tol and sampled:
                logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
                return best_x, True, phi_ux
            chains_xs, chains_vals, active_xs, active_vals = self.separate_points(
                active_xs, active_vals, mesh, best_val, lipschitz
            )
            step_size = self.determine_step_size_metropolis(domain.shape[0], mesh)
            mesh = mesh_reduction * mesh
            sample_updates = np.random.multivariate_normal(
                mean=np.zeros(domain.shape[0]),
                cov=step_size * np.eye(domain.shape[0]),
                size=N * len(chains_vals),
            )
            uniform_tests = np.random.uniform(size=N * len(chains_vals))
            for n in range(N):
                # Metropolis-Hastings update
                local_sample_updates = sample_updates[
                    n * len(chains_vals) : (n + 1) * len(chains_vals)
                ]
                local_uniform_tests = uniform_tests[
                    n * len(chains_vals) : (n + 1) * len(chains_vals)
                ]
                x_news_raw = chains_xs + local_sample_updates  # new trial points
                x_news = self.project_into_domain(x_news_raw, domain)

                # Compute the P values of trial points
                features_now = time.time()
                features = np.array([self.kappa(x) for x in x_news])
                featurization_time += time.time() - features_now
                x_new_vals = np.abs(features @ residuum_u)

                # Update the best value
                best_index = np.argmax(x_new_vals)
                tentative_best_val = x_new_vals[best_index]
                if tentative_best_val > best_val:
                    best_val = tentative_best_val
                    best_x = chains_xs[best_index]

                # Decide if new points are to be accepted
                ratios = np.divide(x_new_vals, chains_vals)
                accepted_indices = ratios > local_uniform_tests

                # Update the chains
                chains_xs[accepted_indices] = x_news[accepted_indices]
                chains_vals[accepted_indices] = x_new_vals[accepted_indices]

                # Add accepted new points to active tuples
                active_xs = np.append(active_xs, chains_xs[accepted_indices], axis=0)
                active_vals = np.append(active_vals, chains_vals[accepted_indices])
                # promising_indices = (
                #     x_new_vals[accepted_indices] > best_val - lipschitz * mesh
                # )
                # for x_new, x_new_val in zip(
                #     x_news[accepted_indices][promising_indices],
                #     x_new_vals[accepted_indices][promising_indices],
                # ):
                #     active_tuples.append((x_new, x_new_val))
            sampled = True
            phi_ux = np.max(self.M * (best_val - self.alpha), 0) + q_u
            logging.info(
                f"Sample step complete. {len(chains_vals)} chains, mesh: {mesh:.3E}, best: {best_val:.3E}, time: {time.time() - now:.3E}, featurization: {featurization_time:.3E}"
            )
        logging.info(f"Sampling comlete.")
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
                    u, residuum_u, q_u, tol, lipschitz, sample_region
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
