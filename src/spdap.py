import numpy as np
import scipy as sp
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
        # Y: np.ndarray,
        target: np.ndarray,
        kernel: Callable,
        # inverse_kappa: Callable,
        g: Callable,
        f: Callable,
        grad_f: Callable,
        hess_f: Callable,
        p: Callable,
        grad_p: Callable,
        hess_p: Callable,
        # R: float,
        # norm_K_star_L: float,
        # norm_K_star: float,
        # gamma: float,
        # theta: float,
        # sigma: float,
        global_search_resolution: int,
        newton_tolerance: float,
        # mesh_resolution: int = 100,
        M: float = 1e6,
        # max_chains: int = 100,
        ssn_steps: int = 100,
    ) -> None:
        self.target = target
        self.kernel = kernel
        # self.inverse_kappa = inverse_kappa  # Only for Y sampling
        self.f = f
        self.grad_f = grad_f
        self.hess_f = hess_f
        self.g = g
        self.p = p
        self.grad_p = grad_p
        self.hess_p = hess_p
        # self.R = R
        self.alpha = alpha
        # self.sigma = sigma
        # self.theta = theta
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        # self.Y = Y
        # self.p_lipschitz = norm_K_star_L
        # self.norm_K_star = norm_K_star
        # self.L = 1
        # self.gamma = gamma
        self.u_0 = Measure()
        self.j = lambda u: self.f(u.duality_pairing(self.kernel)) + self.g(
            u.coefficients
        )
        # self.residuum = lambda u: u.duality_pairing(self.kernel) - self.target
        self.M_0 = float(
            min(M, self.j(self.u_0) / self.alpha)
        )  # Bound on the norm of iterates
        self.M = self.M_0
        # self.c = self.norm_K_star * self.L / np.sqrt(self.gamma)
        # self.C = 4 * self.L * self.M**2 * self.norm_K_star**2
        self.machine_precision = 1e-12
        # self.mesh_resolution = mesh_resolution
        # self.batching_constant = 2e8
        # self.max_chains = max_chains
        self.ssn_steps = ssn_steps
        self.global_search_resolution = global_search_resolution
        self.newton_tolerance = newton_tolerance

    # def get_sample_size(
    #     self, confidence: float, mesh: float, sample_region: str
    # ) -> int:
    #     # Sample size for a uniform distribution in the given sampling region
    #     if sample_region == "sphere":
    #         # Sample from a 0-centered unit sphere of dim(Omega)+1 dimensions
    #         dims = self.Omega.shape[0] + 1
    #         angle = np.arccos(1 - mesh**2 / 2)
    #         relative_area = sp.special.betainc(
    #             0.5 * (dims - 1), 0.5, np.sin(angle) ** 2
    #         )
    #     else:
    #         domain = self.Y if sample_region == "Y" else self.Omega
    #         dims = domain.shape[0]
    #         total_vol = 1
    #         for bounds in domain:
    #             total_vol *= bounds[1] - bounds[0]
    #         area_vol = np.pi ** (dims / 2) * mesh**dims / sp.special.gamma(dims / 2 + 1)
    #         relative_area = area_vol / total_vol
    #     base = 1 - relative_area
    #     target_val = 1 - confidence
    #     size = int(np.emath.logn(base, target_val)) + 1
    #     return size

    # def sample_domain(self, size: int, domain: np.ndarray) -> np.ndarray:
    #     # Generate a uniform sample of shape (size,domain.shape[0]) in the given domain
    #     columns = []
    #     for bounds in domain:
    #         columns.append(
    #             np.random.sample((size, 1)) * (bounds[1] - bounds[0]) + bounds[0]
    #         )
    #     sample = np.concatenate(columns, axis=1)
    #     return sample

    # def sample_sphere(self, size: int) -> np.ndarray:
    #     # Sample from a 0-centered unit sphere of dim(Omega)+1 dimensions
    #     dimensions = self.Omega.shape[0] + 1
    #     sample_raw = np.random.multivariate_normal(
    #         mean=np.zeros(dimensions),
    #         cov=np.eye(dimensions),
    #         size=size,
    #     )
    #     sample_norms = np.linalg.norm(sample_raw, axis=1)
    #     sample = np.divide(sample_raw, sample_norms.reshape(-1, 1))
    #     return sample

    # def get_nu(self, u: Measure, p_u: Callable) -> tuple:
    #     nu_tilde = self.M
    #     nu_bar = 0
    #     for x in u.support:
    #         current_nu = 0
    #         for pos, coef in zip(u.support, u.coefficients):
    #             if np.linalg.norm(x[0] - pos[0]) < 2 * self.R and np.sign(
    #                 coef
    #             ) == np.sign(p_u(pos)[0]):
    #                 current_nu += np.abs(coef)
    #         if current_nu > nu_bar:
    #             nu_bar = current_nu
    #         if current_nu < nu_tilde:
    #             nu_tilde = current_nu
    #     return nu_tilde, nu_bar

    # def get_incumbent(self, u: Measure, p_u: Callable, sample_region: str) -> tuple:
    #     if sample_region == "sphere":
    #         best_x = self.sample_sphere(1)
    #     else:
    #         domain = self.Y if sample_region == "Y" else self.Omega
    #         best_x = self.sample_domain(1, domain)
    #         if sample_region == "Y":
    #             best_x = self.inverse_kappa(best_x)[0]
    #     best_val = np.abs(p_u(best_x)[0])
    #     if len(u.support):
    #         P_vals = np.abs(p_u(u.support))
    #         max_ind = np.argmax(P_vals)
    #         max_val = P_vals[max_ind]
    #         if max_val > best_val:
    #             best_x = u.support[max_ind].copy()
    #             best_val = max_val
    #     return best_x, best_val

    # def construct_x_k(
    #     self,
    #     u: Measure,
    #     p_u: Callable,
    #     residuum_u: np.ndarray,
    #     q_u: float,
    #     tol: float,
    #     lipschitz: float,
    #     sample_region: str,
    # ) -> tuple:
    #     # 1D adaptive grid optimization
    #     domain = self.Y if sample_region == "Y" else self.Omega
    #     mesh = (domain[0][1] - domain[0][0]) / self.mesh_resolution
    #     best_x, best_val = self.get_incumbent(u, p_u, sample_region)
    #     phi_ux = 0  # we want to grid at least once
    #     point_counter = 0
    #     built_grid = False
    #     while phi_ux < 3 * self.M * lipschitz * mesh:
    #         if self.M * lipschitz * mesh < 0.25 * tol and built_grid:
    #             logging.info("Optimality reached.")
    #             return best_x, True, phi_ux
    #         mesh /= 2
    #         x = np.array([domain[0][0]])
    #         while x[0] < domain[0][1]:
    #             point_counter += 1
    #             P_val = (
    #                 np.abs(p_u(x)[0])
    #                 if sample_region == "Omega"
    #                 else np.abs(x @ residuum_u)
    #             )
    #             if P_val > best_val:
    #                 best_x = x.copy()
    #                 best_val = P_val
    #             jump_size = np.array([max(mesh, (best_val - P_val) / lipschitz)])
    #             x += jump_size
    #         built_grid = True
    #         phi_ux = self.M * max((best_val - self.alpha), 0) + q_u
    #     logging.info(
    #         f"Construction step complete. Optimal value: {best_val:.3E}, mesh size: {mesh:.3E}, evaluated points: {point_counter}"
    #     )
    #     return best_x, False, phi_ux

    # def sample_x_k(
    #     self,
    #     u: Measure,
    #     p_u: Callable,
    #     residuum_u: np.ndarray,
    #     q_u: float,
    #     tol: float,
    #     lipschitz: float,
    #     confidence: float,
    #     sample_region: str,
    # ) -> tuple:
    #     domain = self.Y if sample_region == "Y" else self.Omega
    #     mesh = 1  # domain[0][1] - domain[0][0]
    #     best_x, best_val = self.get_incumbent(u, p_u, sample_region)
    #     phi_ux = 0  # we want to sample at least once
    #     sampled = False
    #     while phi_ux < 3 * self.M * lipschitz * mesh:
    #         now = time.time()
    #         if self.M * lipschitz * mesh < 0.25 * tol and sampled:
    #             logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
    #             return best_x, True, phi_ux
    #         mesh /= 2
    #         N_k = self.get_sample_size(confidence, mesh, sample_region)
    #         already_sampled = 0
    #         batching_factor = len(self.target) + self.Omega.shape[0] + 1
    #         batch_size = int(self.batching_constant // batching_factor)
    #         while already_sampled < N_k:
    #             # Batching
    #             to_sample = N_k - already_sampled
    #             sample_size = min(to_sample, batch_size)
    #             if sample_region == "sphere":
    #                 sample = self.sample_sphere(sample_size)
    #             else:
    #                 sample = self.sample_domain(sample_size, domain)
    #             sampled = True
    #             if sample_region == "Y":
    #                 features = sample
    #             else:
    #                 features = self.kernel(sample)
    #             P_vals = np.abs(features @ residuum_u)
    #             max_ind = np.argmax(P_vals)
    #             max_val = P_vals[max_ind]
    #             if max_val > best_val:
    #                 if sample_region == "Y":
    #                     best_x = self.inverse_kappa(features[max_ind].copy())[0]
    #                 else:
    #                     best_x = sample[max_ind].copy()
    #                 best_val = max_val
    #                 phi_ux = self.M * max((best_val - self.alpha), 0) + q_u
    #             del sample
    #             del features
    #             del P_vals
    #             already_sampled += sample_size
    #         logging.info(
    #             f"Sample step complete. Incumbent: {best_val:.3E}, mesh: {mesh:.3E}, {N_k} points, time: {time.time() - now:.3E}"
    #         )
    #     logging.info("Sampling comlete.")
    #     return best_x, False, phi_ux

    # def project_into_domain(self, x: np.ndarray, sample_region: str) -> np.ndarray:
    #     # Project an array into domain
    #     if sample_region == "sphere":
    #         norms = np.linalg.norm(x, axis=1)
    #         return np.divide(x, norms.reshape(-1, 1))
    #     else:
    #         domain = self.Y if sample_region == "Y" else self.Omega
    #         for i, bounds in zip(range(x.shape[1]), domain):
    #             column = x[:, i].copy()
    #             x[:, i] = np.clip(column, bounds[0], bounds[1])
    #         return x

    # def determine_step_size_sampling(
    #     self, domain_dimension: int, mesh: float, routine: str
    # ) -> float:
    #     # Determine variance needed for sampled points to be within the mesh at given probability
    #     if routine == "mcmc":
    #         probability_interval = [0.99, 0.999]
    #     else:
    #         probability_interval = [0.79, 0.799]
    #     incumbent_variance = (mesh**2) / domain_dimension  # initial value
    #     variance_upper = incumbent_variance
    #     variance_lower = 2 * incumbent_variance
    #     incumbent_probability = sp.special.gammainc(
    #         domain_dimension / 2, 0.5 * mesh**2 / incumbent_variance
    #     )
    #     while (incumbent_probability < probability_interval[0]) or (
    #         incumbent_probability > probability_interval[1]
    #     ):
    #         if incumbent_probability < probability_interval[0]:
    #             variance_upper = incumbent_variance
    #         elif incumbent_probability > probability_interval[1]:
    #             variance_lower = incumbent_variance
    #         if variance_upper <= variance_lower:
    #             # Upper bound not yet found
    #             incumbent_variance /= 2
    #         else:
    #             # Binary search
    #             incumbent_variance = (variance_lower + variance_upper) / 2
    #         incumbent_probability = sp.special.gammainc(
    #             domain_dimension / 2, 0.5 * mesh**2 / incumbent_variance
    #         )
    #     return incumbent_variance

    # def separate_points(
    #     self,
    #     xs: np.ndarray,
    #     vals: np.ndarray,
    #     mesh: float,
    #     best_val: float,
    #     lipschitz: float,
    # ) -> list:
    #     # Remove points based on overlap and current best value, for MCMC
    #     initial_size = len(vals)
    #     now_filter = time.time()
    #     relevant_indices = vals > best_val - lipschitz * mesh
    #     filtered_xs = xs[relevant_indices]
    #     filtered_vals = vals[relevant_indices]
    #     filtering_time = time.time() - now_filter

    #     filtered_size = len(filtered_vals)
    #     now_sorting = time.time()
    #     sorted_indices = np.argsort(filtered_vals)[::-1]
    #     sorted_xs = filtered_xs[sorted_indices]
    #     sorted_vals = filtered_vals[sorted_indices]
    #     sorting_time = time.time() - now_sorting

    #     now_dist = time.time()
    #     min_distance = max(self.R, mesh)
    #     chains_xs = np.array([sorted_xs[0]])
    #     chains_vals = np.array([sorted_vals[0]])
    #     for x, val in zip(sorted_xs[1:], sorted_vals[1:]):
    #         distances = np.linalg.norm(chains_xs - x, axis=1)
    #         if all(distances > min_distance):
    #             chains_xs = np.append(chains_xs, [x], axis=0)
    #             chains_vals = np.append(chains_vals, val)
    #         if len(chains_vals) >= self.max_chains:
    #             break
    #     dist_time = time.time() - now_dist

    #     final_size = len(chains_vals)
    #     # logging.info(
    #     #     f"Sorting. Initial: {initial_size}, Filtered: {filtered_size}, Final: {final_size}, times: {filtering_time:.3E}, {sorting_time:.3E}, {dist_time:.3E}"
    #     # )
    #     return chains_xs, chains_vals

    # def sample_x_k_mcmc(
    #     self,
    #     u: Measure,
    #     residuum_u: np.ndarray,
    #     q_u: float,
    #     tol: float,
    #     lipschitz: float,
    #     sample_region: str,
    #     mesh_reduction_factor: float = 20,
    # ) -> tuple:
    #     N = 100  # sample size 99% confidence
    #     if sample_region == "sphere":
    #         domain = np.array([[0, 1] for _ in range(self.Omega.shape[0] + 1)])
    #     else:
    #         domain = self.Y if sample_region == "Y" else self.Omega
    #     mesh_reduction = 1 / (mesh_reduction_factor ** (1 / domain.shape[0]))
    #     max_mesh = max([bound[1] - bound[0] for bound in domain])

    #     if len(u.support):
    #         active_xs = u.support
    #     else:
    #         if sample_region == "sphere":
    #             active_xs = self.sample_sphere(1)
    #         else:
    #             active_xs = self.sample_domain(1, domain)
    #     active_features = self.kernel(active_xs)
    #     active_vals = np.abs(active_features @ residuum_u)
    #     best_index = np.argmax(active_vals)
    #     best_val = active_vals[best_index]
    #     best_x = active_xs[best_index]

    #     distances = sp.spatial.distance_matrix(active_xs, active_xs).flatten()
    #     distances[distances == 0] = max_mesh
    #     mesh = max(np.min(distances), self.R)

    #     phi_ux = 0  # we want to sample at least once
    #     sampled = False
    #     while phi_ux < 3 * self.M * lipschitz * mesh:
    #         now = time.time()
    #         featurization_time = 0
    #         separation_time = 0
    #         step_time = 0
    #         sample_time = 0
    #         projection_time = 0
    #         rest_time = 0
    #         if self.M * lipschitz * mesh < 0.25 * tol and sampled:
    #             logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
    #             return best_x, True, phi_ux
    #         sep_now = time.time()
    #         chains_xs, chains_vals = self.separate_points(
    #             active_xs, active_vals, mesh, best_val, lipschitz
    #         )
    #         active_xs = chains_xs.copy()
    #         active_vals = chains_vals.copy()
    #         separation_time += time.time() - sep_now
    #         step_now = time.time()
    #         step_size = self.determine_step_size_sampling(domain.shape[0], mesh, "mcmc")
    #         mesh = mesh_reduction * mesh
    #         step_time += time.time() - step_now
    #         sample_now = time.time()
    #         sample_updates = np.random.multivariate_normal(
    #             mean=np.zeros(domain.shape[0]),
    #             cov=step_size * np.eye(domain.shape[0]),
    #             size=N * len(chains_vals),
    #         )
    #         uniform_tests = np.random.uniform(size=N * len(chains_vals))
    #         sample_time += time.time() - sample_now
    #         for n in range(N):
    #             # Metropolis-Hastings update
    #             projection_now = time.time()
    #             local_sample_updates = sample_updates[
    #                 n * len(chains_vals) : (n + 1) * len(chains_vals)
    #             ]
    #             local_uniform_tests = uniform_tests[
    #                 n * len(chains_vals) : (n + 1) * len(chains_vals)
    #             ]
    #             x_news_raw = chains_xs + local_sample_updates  # new trial points
    #             x_news = self.project_into_domain(x_news_raw, sample_region)
    #             projection_time += time.time() - projection_now

    #             # Compute the P values of trial points
    #             features_now = time.time()
    #             features = self.kernel(x_news)
    #             x_new_vals = np.abs(features @ residuum_u)
    #             featurization_time += time.time() - features_now

    #             # Update the best value
    #             rest_now = time.time()
    #             best_index = np.argmax(x_new_vals)
    #             tentative_best_val = x_new_vals[best_index]
    #             if tentative_best_val > best_val:
    #                 best_val = tentative_best_val
    #                 best_x = x_news[best_index]

    #             # Decide if new points are to be accepted
    #             ratios = np.divide(x_new_vals, chains_vals)
    #             accepted_indices = ratios > local_uniform_tests

    #             # Update the chains
    #             chains_xs[accepted_indices] = x_news[accepted_indices]
    #             chains_vals[accepted_indices] = x_new_vals[accepted_indices]

    #             # Add accepted new points to active tuples
    #             active_xs = np.append(active_xs, chains_xs[accepted_indices], axis=0)
    #             active_vals = np.append(active_vals, chains_vals[accepted_indices])
    #             rest_time += time.time() - rest_now
    #         sampled = True
    #         phi_ux = self.M * max((best_val - self.alpha), 0) + q_u
    #         logging.info(
    #             f"Sample step complete. {len(chains_vals)} chains, mesh: {mesh:.3E}, time: {time.time() - now:.3E}, featurization: {featurization_time:.3E}, separation: {separation_time:.3E}"  # , step: {step_time:.3E}, sample: {sample_time:.3E}, projection: {projection_time:.3E}, rest: {rest_time:.3E}"
    #         )
    #     logging.info(f"Sampling comlete.")
    #     return best_x, False, phi_ux

    # def sample_adaptive(
    #     self,
    #     u: Measure,
    #     residuum_u: np.ndarray,
    #     q_u: float,
    #     tol: float,
    #     lipschitz: float,
    #     sample_region: str,
    #     mesh_reduction_factor: float = 20,
    # ) -> tuple:
    #     N = 250  # sample size 99% confidence
    #     if sample_region == "sphere":
    #         domain = np.array([[0, 1] for _ in range(self.Omega.shape[0] + 1)])
    #     else:
    #         domain = self.Y if sample_region == "Y" else self.Omega
    #     mesh_reduction = 1 / (mesh_reduction_factor ** (1 / domain.shape[0]))
    #     mesh = max([bound[1] - bound[0] for bound in domain])

    #     if len(u.support):
    #         active_xs = u.support
    #     else:
    #         if sample_region == "sphere":
    #             active_xs = self.sample_sphere(1)
    #         else:
    #             active_xs = self.sample_domain(1, domain)
    #     active_features = self.kernel(active_xs)
    #     active_vals = np.abs(active_features @ residuum_u)
    #     best_index = np.argmax(active_vals)
    #     best_val = active_vals[best_index]
    #     best_x = active_xs[best_index]

    #     # distances = sp.spatial.distance_matrix(active_xs, active_xs).flatten()
    #     # distances[distances == 0] = max_mesh
    #     # mesh = max(np.min(distances), self.R)

    #     phi_ux = 0  # we want to sample at least once
    #     sampled = False
    #     while phi_ux < 3 * self.M * lipschitz * mesh:
    #         now = time.time()
    #         if self.M * lipschitz * mesh < 0.25 * tol and sampled:
    #             logging.info(f"Optimality reached with Phi bound {phi_ux:.3E}")
    #             return best_x, True, phi_ux
    #         chains_xs, chains_vals = self.separate_points(
    #             active_xs, active_vals, mesh, best_val, lipschitz
    #         )
    #         active_xs = chains_xs.copy()
    #         active_vals = chains_vals.copy()
    #         step_size = self.determine_step_size_sampling(
    #             domain.shape[0], mesh, "adaptive"
    #         )
    #         mesh = mesh_reduction * mesh

    #         # New points
    #         sample_updates = np.random.multivariate_normal(
    #             mean=np.zeros(domain.shape[0]),
    #             cov=step_size * np.eye(domain.shape[0]),
    #             size=N * len(chains_vals),
    #         )
    #         starting_points = np.repeat(chains_xs, [N] * len(chains_xs), axis=0)
    #         x_news_raw = starting_points + sample_updates  # new trial points
    #         x_news = self.project_into_domain(x_news_raw, sample_region)

    #         # Compute the P values of trial points
    #         features = self.kernel(x_news)
    #         x_new_vals = np.abs(features @ residuum_u)

    #         # Update the best value
    #         best_index = np.argmax(x_new_vals)
    #         tentative_best_val = x_new_vals[best_index]
    #         if tentative_best_val > best_val:
    #             best_val = tentative_best_val
    #             best_x = x_news[best_index]

    #         # Choose promising new points
    #         promising_indices = x_new_vals > best_val - lipschitz * mesh

    #         # Add accepted new points to active tuples
    #         active_xs = np.append(active_xs, x_news[promising_indices], axis=0)
    #         active_vals = np.append(active_vals, x_new_vals[promising_indices])

    #         sampled = True
    #         phi_ux = self.M * max((best_val - self.alpha), 0) + q_u
    #         logging.info(
    #             f"Sample step complete. {len(chains_vals)} chains, mesh: {mesh:.3E}, time: {time.time() - now:.3E}"
    #         )
    #     logging.info(f"Sampling comlete.")
    #     return best_x, False, phi_ux

    # def construct_v_check(self, u: Measure, p_u: Callable, x_k: np.ndarray) -> Measure:
    #     new_support = []
    #     new_coefficients = []
    #     nu = 0
    #     dists = np.linalg.norm(u.support - x_k, axis=1)
    #     p_vals_support = p_u(u.support)
    #     for pos, coef, dist, val in zip(
    #         u.support, u.coefficients, dists, p_vals_support
    #     ):
    #         if dist > 2 * self.R or np.sign(coef) != np.sign(val):
    #             new_support.append(pos)
    #             new_coefficients.append(coef)
    #         else:
    #             nu += np.abs(coef)
    #     new_support.append(x_k)
    #     new_coefficients.append(nu * np.sign(p_u(x_k)[0]))
    #     return Measure(new_support, new_coefficients)

    # def sgcg_step(
    #     self,
    #     phi_bound: float,
    #     q: float,
    #     x: np.ndarray,
    #     p_u: Callable,
    #     k: int,
    #     u: Measure,
    # ) -> Measure:
    #     if phi_bound <= q:
    #         v = Measure()
    #     else:
    #         v = Measure(
    #             support=np.array([x]), coefficients=[self.M * np.sign(p_u(x)[0])]
    #         )
    #     eta_hat_1 = 4 / (k + 5)
    #     eta_hat_2 = min(1, 0.5 * phi_bound / self.C)
    #     u_hat_1 = u * (1 - eta_hat_1) + v * eta_hat_1
    #     u_hat_2 = u * (1 - eta_hat_2) + v * eta_hat_2
    #     if self.j(u_hat_1) < self.j(u_hat_2):
    #         u_hat = u_hat_1 * 1
    #     else:
    #         u_hat = u_hat_2 * 1
    #     return u_hat

    # def spdap_step(self, u: Measure, p_u: Callable, x: np.ndarray):
    #     nu_tilde, nu_bar = self.get_nu(u, p_u)
    #     v_check = self.construct_v_check(u, p_u, x)
    #     eta_check = min(
    #         1,
    #         nu_tilde / (10 * self.c * nu_bar**2),
    #     )
    #     u_check = u * (1 - eta_check) + v_check * eta_check
    #     return u_check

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
        # confidence: float,
        # exact: bool = False,
        sampling: str = "stochastic",
        # sample_region: str = "Omega",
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
        # choice = "N/A"
        q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
        # residuum_u = self.residuum(u)
        # lipschitz = (
        #     np.linalg.norm(residuum_u)
        #     if sample_region == "Y"
        #     else self.p_lipschitz * np.linalg.norm(residuum_u)
        # )  # Lipschitz constant of P_k
        # if exact:
        #     Psi = self.machine_precision
        # else:
        #     Psi = self.gamma * self.sigma**2 / (16 * self.norm_K_star**2 * self.L**2)
        k = 0
        # s = 0
        # phi_bounds = []
        initial_time = time.time()
        times = [time.time() - initial_time]
        supports = [0]
        objective_values = [self.j(u_plus)]
        while phi_val > tol:
            if len(u_plus.coefficients):
                # # Low-dimensional step
                u = self.finite_dimensional_step(u_plus)
                p_u = self.p(u)
                q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
                self.M = float(self.j(u) / self.alpha)
                # residuum_u = self.residuum(u)
                # lipschitz = lipschitz = (
                #     np.linalg.norm(residuum_u)
                #     if sample_region == "Y"
                #     else self.p_lipschitz * np.linalg.norm(residuum_u)
                # )
                # logging.info(
                #     f"{k}: Lazy {success}, Phi {phi_val:.3E}, q: {q_u:.3E}, support {u.support}"  # , lipschitz: {lipschitz:.3E}"
                # )
                # logging.info("==============================================")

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

            # # Non-convex problem
            # if sampling == "deterministic":
            #     x_k, stop, phi_bound = self.construct_x_k(
            #         u, p_u, residuum_u, q_u, tol, lipschitz, sample_region
            #     )
            # elif sampling == "stochastic":
            #     x_k, stop, phi_bound = self.sample_x_k(
            #         u, p_u, residuum_u, q_u, tol, lipschitz, confidence, sample_region
            #     )
            # elif sampling == "mcmc":
            #     x_k, stop, phi_bound = self.sample_x_k_mcmc(
            #         u, residuum_u, q_u, tol, lipschitz, sample_region
            #     )
            # elif sampling == "adaptive":
            #     x_k, stop, phi_bound = self.sample_adaptive(
            #         u, residuum_u, q_u, tol, lipschitz, sample_region
            #     )

            # # Update metrics
            # phi_bounds.append(phi_bound)
            times.append(time.time() - initial_time)
            supports.append(len(u.coefficients))
            objective_values.append(self.j(u))
            # if stop:
            #     break  # Stopping criterion reached

            # # Check for recompute
            # if len(u.coefficients):
            #     max_P_A = np.max(np.abs(p_u(u.support)))
            # else:
            #     max_P_A = 0
            # Phi_A = max(self.M * max((max_P_A - self.alpha), 0) + q_u, 0)
            # condition_lhs = 4 * max(
            #     self.M * self.c * np.sqrt(Phi_A) + Phi_A,
            #     2 * self.M * self.c * np.sqrt(Phi_A) - Phi_A,
            # )
            # if condition_lhs > phi_bound and Psi > self.machine_precision:
            #     # Recompute
            #     s += 1
            #     logging.info(f"Recompute {s}, Psi: {Psi:.3E}")
            #     Psi = max(Psi / 2, self.machine_precision)
            #     continue

            # # Construct SGCG step
            # u_hat = self.sgcg_step(phi_bound, q_u, x_k, p_u, k, u)

            # # Construct accelerated step
            # if len(u.coefficients):
            #     u_check = self.spdap_step(u, p_u, x_k)
            # else:
            #     u_check = u_hat * 1

            # if self.j(u_hat) < self.j(u_check):
            #     u_plus = u_hat * 1
            #     choice = "SGCG"
            # else:
            #     u_plus = u_check * 1
            #     choice = "SPDAP"
            logging.info(
                f"{k}: Lazy {success}, Phi {phi_val:.3E}, q: {q_u:.3E}, support {u.support}, objective {self.j(u):.12E}"  # , lipschitz: {lipschitz:.3E}"
            )
            k += 1
        logging.info(
            f"Algorithm converged in {k} iterations to tolerance {tol:.3E} with final sparsity of {len(u.coefficients)}"
        )
        return u, times, supports, objective_values
