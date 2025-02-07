import numpy as np
import logging
import time
from typing import Callable
from lib.default_values import *
from lib.ssn import SSN
from lib.measure import Measure

logging.basicConfig(
    level=logging.DEBUG,
)


class LGCG:
    def __init__(
        self,
        target: np.ndarray,
        kappa: Callable,
        g: Callable,
        f: Callable,
        p: Callable,
        grad_P: Callable,
        hess_P: Callable,
        norm_K_star: float,
        norm_K_star_L: float,
        grad_j: Callable,
        hess_j: Callable,
        alpha: float,
        Omega: np.ndarray,
        gamma: float,
        theta: float,
        sigma: float,
        m: float,
        bar_m: float,
        L: float,
        R: float,
    ) -> None:
        self.target = target
        self.kappa = kappa
        self.f = f
        self.p = p
        self.grad_P = grad_P
        self.hess_P = hess_P
        self.alpha = alpha
        self.g = g
        self.gamma = gamma
        self.theta = theta
        self.sigma = sigma
        self.m = m
        self.bar_m = bar_m
        self.L = L
        self.norm_K_star = norm_K_star
        self.norm_K_star_L = norm_K_star_L
        self.Omega = Omega  # Example [[0,1],[1,2]] for [0,1]x[1,2]
        self.j = lambda u: self.f(u) + self.g(u.coefficients)
        self.u_0 = Measure()
        self.M = min(self.j(self.u_0) / self.alpha, 10)  # Bound on the norm of iterates
        self.C = 4 * self.L * self.M**2 * self.norm_K_star**2
        self.R = R
        self.global_search_resolution = int(
            max([bound[1] - bound[0] for bound in self.Omega]) / (10 * self.R)
        )
        self.grad_j = grad_j
        self.hess_j = hess_j
        self.machine_precision = 1e-12
        self.stop_search = 5

    def explicit_Phi(self, p: Callable, u: Measure, v: Measure) -> float:
        # <p(u),v-u>+g(u)-g(v)
        return (
            (v + (u * -1)).duality_pairing(p)
            + self.g(u.coefficients)
            - self.g(v.coefficients)
        )

    def Psi(self, u: Measure, p_u: Callable) -> np.ndarray:
        # sup_v <p(u),v-u>+g(u)-g(v) over the support of u
        constant_part = -u.duality_pairing(p_u) + self.g(u.coefficients)
        if len(u.support):
            max_P_A = np.max(np.abs(p_u(u.support)))
        else:
            max_P_A = 0
        variable_part = max(0, self.M * (max_P_A - self.alpha))
        return constant_part + variable_part

    def lsi(
        self,
        p_u: Callable,
        u: Measure,
        epsilon: float,
        Psi: float,
    ) -> tuple:
        # Implementation of the local support improver
        if not len(u.support):
            return (
                np.array([]),
                np.array([]),
                np.array([]),
                np.array([]),
                False,
            )  # No points to improve around
        q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
        p_norm = lambda x: np.abs(p_u(x))
        grad_P = self.grad_P(u)
        hess_P = self.hess_P(u)
        lsi_set = u.support.copy()

        max_P_A = np.max(p_norm(lsi_set))
        original_P_vals = p_norm(lsi_set)
        processing_array = np.array([True for _ in range(len(lsi_set))])
        P_vals = original_P_vals
        gradients = grad_P(lsi_set)
        gradients_norms = np.linalg.norm(gradients, axis=1)

        point_steps = 0
        while point_steps < self.stop_search:
            condition_2_rhs = np.maximum(
                (np.maximum(P_vals - max(self.alpha, max_P_A), 0) + Psi / self.M)
                / (4 * self.R),
                self.machine_precision,
            )
            condition_1 = P_vals - original_P_vals < 2 * self.R * gradients_norms
            condition_2 = gradients_norms > condition_2_rhs
            processing_array = condition_1 | condition_2  # element-wise or

            active_indices = np.where(processing_array)[0]
            active_points = lsi_set[active_indices]
            new_points = np.zeros(active_points.shape)
            active_gradients = gradients[active_indices]
            hessians = hess_P(active_points)

            for i, (point, gradient, hessian) in enumerate(
                zip(active_points, active_gradients, hessians)
            ):
                d = np.linalg.solve(hessian, -gradient)  # Newton step
                new_points[i] = point + d
            projected_new_points = self.project_into_domain(new_points).copy()
            lsi_set[active_indices] = projected_new_points

            P_vals[active_indices] = p_norm(projected_new_points)
            new_gradients = grad_P(projected_new_points)
            gradients[active_indices] = new_gradients
            gradients_norms[active_indices] = np.linalg.norm(new_gradients, axis=1)

            point_steps += 1

        hat_ind = np.argmax(P_vals - original_P_vals)
        x_hat = lsi_set[hat_ind]
        check_ind = np.argmax(P_vals + 2 * self.R * gradients_norms)
        x_check = lsi_set[check_ind]
        max_ind = np.argmax(P_vals)
        max_val = P_vals[max_ind]
        phi_val = np.max(self.M * (max_val - self.alpha), 0) + q_u
        if phi_val >= self.M * epsilon:
            x_tilde = lsi_set[max_ind]
        else:
            x_tilde = np.array([])
        return x_hat, x_tilde, x_check, lsi_set, True

    def project_into_omega(self, x: np.ndarray) -> np.ndarray:
        # Project a point into Omega
        for dimension, bounds in enumerate(self.Omega):
            x[dimension] = min(max(x[dimension], bounds[0]), bounds[1])
        return x

    def project_into_domain(self, x: np.ndarray) -> np.ndarray:
        # Project an array into Omega, parallel
        for i, bounds in zip(range(x.shape[1]), self.Omega):
            column = x[:, i].copy()
            x[:, i] = np.clip(column, bounds[0], bounds[1])
        return x

    def global_search(
        self, u: Measure, epsilon: float, step_reductions: float = 20
    ) -> tuple:
        p_u = self.p(u)
        q_u = self.g(u.coefficients) - u.duality_pairing(p_u)
        p_norm = lambda x: np.abs(p_u(x))
        grad_P = self.grad_P(u)
        hess_P = self.hess_P(u)
        grid = (
            np.array(
                np.meshgrid(
                    *(
                        np.linspace(bound[0], bound[1], self.global_search_resolution)
                        for bound in self.Omega
                    )
                )
            )
            .reshape(len(self.Omega), -1)
            .T
        )
        grid_vals = p_norm(grid)
        max_ind = np.argmax(grid_vals)
        max_val = grid_vals[max_ind]
        phi_val = np.max(self.M * (max_val - self.alpha), 0) + q_u
        if phi_val >= self.M * epsilon:
            return grid[max_ind], True  # Found a desired point
        processing_array = np.array(
            [True for point in grid]
        )  # If the point is still being optimized
        point_steps = 0
        while any(processing_array) and point_steps < self.stop_search:
            active_points = grid[processing_array]
            new_points = np.zeros(active_points.shape)
            active_indices = np.where(processing_array)[0]
            gradients = grad_P(active_points)
            gradients_norms = np.linalg.norm(gradients, axis=1)
            hessians = hess_P(active_points)
            for i, (ind, point, gradient, grad_norm, hessian) in enumerate(
                zip(active_indices, active_points, gradients, gradients_norms, hessians)
            ):
                if grad_norm < self.machine_precision:
                    processing_array[ind] = False
                    continue
                d = np.linalg.solve(hessian, -gradient)  # Newton step
                new_points[i] = point + d
                # reduce_step_counter = 0
                # step = 1
                # while (
                #     p_norm(new_point) <= p_norm(point)
                #     and reduce_step_counter < step_reductions
                # ):
                #     step *= 0.25
                #     reduce_step_counter += 1
                #     new_point = self.project_into_omega(point + step * d)
                # if (
                #     p_norm(new_point) <= p_norm(point)
                #     and reduce_step_counter == step_reductions
                # ):
                #     processing_array[ind] = False
                # else:
            projected_new_points = self.project_into_domain(new_points).copy()
            p_vals = p_norm(projected_new_points)
            max_ind = np.argmax(grid_vals)
            max_val = grid_vals[max_ind]
            phi_val = np.max(self.M * (max_val - self.alpha), 0) + q_u
            if phi_val >= self.M * epsilon:
                return projected_new_points[max_ind], True  # Found a desired point
            grid[active_indices] = projected_new_points
            grid_vals[active_indices] = p_vals

            point_steps += 1
        ind = np.argmax(grid_vals)
        return (
            grid[ind],
            False,
        )  # Found the global maximum, but it does not satisfy the condition

    def build_V(self, p_u: Callable, u: Measure, xi: np.ndarray, old_V: list) -> tuple:
        V_local = []
        mu = 0
        sign = np.sign(p_u(xi)[0])
        for x, c in zip(u.support, u.coefficients):
            if (
                all([not np.array_equal(x, arr) for arr in old_V])
                and np.sign(c) == sign
                and np.linalg.norm(x - xi) < 2 * self.R
            ):
                V_local.append(x)
                mu += abs(c)
        return V_local, mu

    def local_measure_constructor(
        self, p_u: Callable, u: Measure, x_hat: np.ndarray, lsi_set: list
    ) -> Measure:
        new_support = [x_hat]
        all_V, mu = self.build_V(p_u, u, x_hat, [])
        new_coefficients = [mu * np.sign(p_u(x_hat)[0])]
        p_norm = lambda x: np.abs(p_u(x))
        P_lsi = p_norm(lsi_set)
        lsi_set_sorted = [
            x for _, x in sorted(zip(P_lsi, lsi_set), key=lambda t: t[0], reverse=True)
        ]
        for x in lsi_set_sorted:
            V_x, mu_x = self.build_V(p_u, u, x, all_V)
            if mu_x:
                new_support.append(x)
                new_coefficients.append(mu * np.sign(p_u(x)[0]))
            all_V += V_x
        # Add unused old supports and coefficients
        for x, c in zip(u.support, u.coefficients):
            if all([not np.array_equal(x, arr) for arr in all_V]):
                new_support.append(x)
                new_coefficients.append(c)
        return Measure(new_support, new_coefficients)

    def solve(self, tol: float, u_0: Measure = Measure(), Psi_0: float = 1) -> tuple:
        u = u_0 * 1
        u_plus_tilde = u_0 * 1
        u_plus_hat = u_0 * 1
        p_u = self.p(u)
        if len(u.coefficients):
            max_P_A = np.max(np.abs(p_u(u.support)))
        else:
            max_P_A = 0
        true_Psi = self.Psi(u, p_u)
        epsilon = 0.5 * self.j(u) / self.M
        Psi_k = min(
            self.gamma * self.sigma / (5 * self.norm_K_star**2 * self.L**2), Psi_0
        )
        Phi_k = 1
        choice = "N/A"
        global_valid = False
        k = 1
        s = 1
        Phi_ks = []
        initial_time = time.time()
        times = []
        supports = []
        objective_values = []
        steps = []
        while Phi_k > tol:
            if k > 1:
                # Low-dimensional step
                if self.j(u_plus_hat) < self.j(u_plus_tilde):
                    u_plus = u_plus_hat * 1
                    choice = "Step: LSI,"
                else:
                    u_plus = u_plus_tilde * 1
                    choice = "Step: GCG,"
                # Peform SSN
                K_support = self.kappa(u_plus.support).T
                ssn = SSN(
                    K=K_support,
                    alpha=self.alpha,
                    target=self.target,
                    M=self.M,
                    minimum_iterations=0,
                )
                u_raw = ssn.solve(
                    tol=max(Psi_k, self.machine_precision), u_0=u_plus.coefficients
                )
                u_raw[np.abs(u_raw) < self.machine_precision] = 0
                # Reconstruct u
                u = Measure(
                    support=u_plus.support[u_raw != 0].copy(),
                    coefficients=u_raw[u_raw != 0].copy(),
                )
                p_u = self.p(u)
                max_P_A = np.max(np.abs(p_u(u.support)))
                true_Psi = self.Psi(u, p_u)

            # Find new support points
            # if Phi_k > 1e-3:
            #     # Do not perform local logic
            #     x_hat_lsi, x_tilde_lsi, x_check_lsi, lsi_set, lsi_valid = (
            #         np.array([]),
            #         np.array([]),
            #         np.array([]),
            #         np.array([]),
            #         False,
            #     )
            # else:
            x_hat_lsi, x_tilde_lsi, x_check_lsi, lsi_set, lsi_valid = self.lsi(
                p_u, u, epsilon, true_Psi
            )
            x_k = np.array([bound[0] for bound in self.Omega])
            if self.explicit_Phi(p_u, u, Measure()) >= self.M * epsilon:
                v_k = Measure()
                choice += f"x_k: {True} GCG"
            elif len(x_tilde_lsi):
                x_k = x_tilde_lsi
                v_k = Measure([x_k], [self.M * np.sign(p_u(x_k)[0])])
                choice += f"x_k: {True} LSI"
            else:
                x_k, global_valid = self.global_search(u, epsilon)
                if abs(p_u(x_k)[0]) < self.alpha:
                    v_k = Measure()  # The actual maximizer is v_k=0
                else:
                    v_k = Measure([x_k], [self.M * np.sign(p_u(x_k)[0])])
                choice += f"x_k: {global_valid} GCG"
                # In the future implement stopping for global search

            # Build Phi_k
            if lsi_valid:
                Phi_k = (
                    self.M
                    * (
                        max(
                            0,
                            abs(p_u(x_check_lsi)[0]) - max(self.alpha, max_P_A),
                        )
                    )
                    + true_Psi
                )
                if not len(x_tilde_lsi):
                    # Check if a greater value of P has been found
                    Phi_k_contender = (
                        self.M * (max(0, abs(p_u(x_k)[0]) - max(self.alpha, max_P_A)))
                        + true_Psi
                    )
                    Phi_k = max(
                        Phi_k, Phi_k_contender
                    )  # Choose global max if LSI is valid prematurely
            else:
                Phi_k = (
                    self.M * (max(0, abs(p_u(x_k)[0]) - max(self.alpha, max_P_A)))
                    + true_Psi
                )  # Using this form of Phi guarantees that we cover the case v_k=0

            # update metrics
            times.append(time.time() - initial_time)
            supports.append(len(u.support))
            objective_values.append(self.j(u))
            Phi_ks.append(Phi_k)

            # Prepare and check for recompute
            constant = (
                12
                * self.M
                * self.L
                * self.norm_K_star
                * np.sqrt(true_Psi)
                / np.sqrt(self.gamma)
                + 2 * true_Psi
            )
            if constant > Phi_k and Psi_k > self.machine_precision:
                # Recompute step and update running metrics
                Psi_k = Psi_k / 2
                logging.info(
                    f"Recompute {s}, Psi_k:{Psi_k:.3E}, Phi_k:{Phi_k:.3E}, constant:{constant:.3E}"
                )
                steps.append("recompute")
                s += 1
                continue

            # Normal step, construct new iterate
            eta = min(1, self.explicit_Phi(p_u, u, v_k) / self.C)
            if not (len(x_tilde_lsi) or global_valid):
                u_plus_tilde = u * (1 - eta) + v_k * eta
                epsilon = 0.5 * Phi_k / self.M
            else:
                u_plus_tilde = u * (1 - eta) + v_k * eta
            if lsi_valid:
                v_hat = self.local_measure_constructor(p_u, u, x_hat_lsi, lsi_set)
                nu_constant = 4 * (
                    32
                    * self.L
                    * self.M**2
                    * self.norm_K_star_L**2
                    * (1 + self.L * self.norm_K_star / (np.sqrt(self.gamma)))
                    / self.theta
                )
                nu = min(1, abs(v_hat.coefficients[0]) / nu_constant)
                u_plus_hat = u * (1 - nu) + v_hat * nu
            else:
                u_plus_hat = (
                    u_plus_tilde * 1
                )  # Create a new measure with the same parameters

            # Update running metrics
            steps.append("normal")
            logging.info(
                f"{k}: {choice}, Phi_k: {Phi_k}, epsilon: {epsilon}, support: {u.support}, coefs: {u.coefficients}"
            )
            logging.info("==============================================")
            k += 1
        return u, Phi_ks, times, supports, objective_values

    def solve_exact(self, tol: float) -> tuple:
        k = 1
        u = Measure()
        p_u = self.p(u)
        x, global_valid = self.global_search(u, False)
        P_value = np.abs(p_u(x))
        P_values = [P_value]
        initial_time = time.time()
        times = [time.time() - initial_time]
        supports = [0]
        objective_values = [self.j(u)]
        while (
            len(u.coefficients) == 0
            or P_value < self.alpha
            or P_value - self.alpha > tol
        ):
            v_k = Measure(support=np.array([x]), coefficients=[1])
            eta = min(1, self.explicit_Phi(p_u, u, v_k) / self.C)
            u_plus = u * (1 - eta) + v_k * eta
            K_support = self.kappa(u_plus.support)
            ssn = SSN(K=K_support, alpha=self.alpha, target=self.target, M=self.M)
            u_raw = ssn.solve(tol=self.machine_precision, u_0=u_plus.coefficients)
            u_raw[np.abs(u_raw) < self.machine_precision] = 0
            u = Measure(
                support=u_plus.support[u_raw != 0].copy(),
                coefficients=u_raw[u_raw != 0].copy(),
            )
            p_u = self.p(u)
            x, global_valid = self.global_search(u, 1000)
            P_value = np.abs(p_u(x))
            logging.info(
                f"{k}: P_value:{P_value-self.alpha:.3E}, support: {u.support}, coefs: {u.coefficients}, x: {x}"
            )
            logging.info("==============================================")
            k += 1
            P_values.append(P_value)
            times.append(time.time() - initial_time)
            supports.append(len(u.support))
            objective_values.append(self.j(u))
        return u, P_values, times, supports, objective_values

    def local_merging(self, u: Measure, p_u: Callable) -> tuple:
        sorting_values = [0] * len(u.support)
        for ind, (x, c) in enumerate(zip(u.support, u.coefficients)):
            for x_local, c_local in zip(u.support, u.coefficients):
                if np.linalg.norm(x - x_local) < 2 * self.R:
                    sorting_values[ind] += c_local * p_u(x_local)
        tuples = [(x, c) for x, c in zip(u.support, u.coefficients)]
        tuples_sorted = [
            x
            for _, x in sorted(
                zip(sorting_values, tuples), key=lambda t: t[0], reverse=True
            )
        ]
        clustered_tuples = []
        already_clustered = []
        for x, c in tuples_sorted:
            if not len(already_clustered) or not np.any(
                np.all(np.array(already_clustered) == x, axis=1)
            ):
                coefficient = 0
                for x_local, c_local in tuples_sorted:
                    if (
                        not len(already_clustered)
                        or not np.any(
                            np.all(np.array(already_clustered) == x_local, axis=1)
                        )
                    ) and np.linalg.norm(x - x_local) < 2 * self.R:
                        coefficient += c_local
                        already_clustered.append(x_local)
                clustered_tuples.append((x, coefficient))
        return clustered_tuples

    def compute_newton_step(
        self, points: np.ndarray, coefs: np.ndarray, damped: bool
    ) -> Measure:
        grad_j_z = self.grad_j(points, coefs)
        hess_j_z = self.hess_j(points, coefs)
        if damped:
            nu = min(
                1,
                (
                    -self.m
                    + np.sqrt(
                        self.m**2
                        + 8 * self.m * self.L * self.bar_m**3 * np.linalg.norm(grad_j_z)
                    )
                )
                / (4 * self.L * self.bar_m**3 * np.linalg.norm(grad_j_z)),
            )
        else:
            nu = 1
        update_direction = np.linalg.solve(hess_j_z, grad_j_z)
        # Transform vector into tuples
        coefs -= nu * update_direction[-len(coefs) :]
        for i, point in enumerate(points):
            new_point = point - (
                nu
                * update_direction[
                    i * self.Omega.shape[0] : (i + 1) * self.Omega.shape[0]
                ]
            )
            points[i] = self.project_into_omega(new_point)
        u_plus = Measure(points, coefs)
        return u_plus

    def solve_newton(self, tol: float, merging_frequency=5, damped=True) -> tuple:
        u = Measure()
        p_u = self.p(u)
        epsilon = 0.5 * self.j(u) / self.M
        Psi_1 = self.gamma * self.sigma / (5 * self.norm_K_star**2 * self.L**2)
        Psi_k = Psi_1
        k = 1
        steps_since_merging = 0
        last_value_merging = self.j(u)
        grad_norm = 1
        merged = False
        grad_norms = [grad_norm]
        initial_time = time.time()
        times = [time.time() - initial_time]
        supports = [0]
        objective_values = [self.j(u)]
        while True:
            # Local merging
            if len(u.coefficients):
                c_points, c_coefs = tuple(zip(*self.local_merging(u, p_u)))
                c_points = list(c_points)
                c_coefs = list(c_coefs)
                grad_j_z = self.grad_j(c_points, c_coefs)
                grad_norm = np.linalg.norm(grad_j_z)
                if (
                    self.j(u) < last_value_merging - 1e-3
                    and steps_since_merging > merging_frequency
                ) or grad_norm < tol:
                    # Force merging
                    last_value_merging = self.j(u)
                    steps_since_merging = 0
                    u = Measure(c_points, c_coefs)
                    merged = True
                else:
                    merged = False

            # Stoppong criterion
            if grad_norm < tol:
                if choice != "newton":
                    grad_norms.append(grad_norm)
                    times.append(time.time() - initial_time)
                    supports.append(len(u.support))
                    objective_values.append(self.j(u))
                break

            # Newton step
            if len(u.coefficients):
                u_tilde_plus = self.compute_newton_step(c_points, c_coefs, damped)
            else:
                u_tilde_plus = u

            # GCG step
            global_valid = "N/A"
            if grad_norm > 1e-3:  # Otherwise we assume that we're in Newton regime
                if self.explicit_Phi(p_u, u, Measure()) >= self.M * epsilon:
                    v_k = Measure()
                    global_valid = True
                else:
                    x_k, global_valid = self.global_search(u, epsilon)
                    if abs(p_u(x_k)) < self.alpha:
                        v_k = Measure()  # The actual maximizer is v_k=0
                    else:
                        v_k = Measure([x_k], [self.M * np.sign(p_u(x_k))])
                eta = min(1, self.explicit_Phi(p_u, u, v_k) / self.C)
                if not global_valid:
                    # We have a global maximum x_k
                    u_hat_plus = u * (1 - eta) + v_k * eta
                    epsilon = 0.5 * self.explicit_Phi(p_u, u, v_k) / self.M
                else:
                    u_hat_plus = u * (1 - eta) + v_k * eta
            else:
                u_hat_plus = u * 1

            if (
                self.j(u_hat_plus) > self.j(u_tilde_plus)
                or abs(self.j(u_hat_plus) - self.j(u_tilde_plus))
                < self.machine_precision
            ):
                choice = "newton"
                u_plus = u_tilde_plus
                local_Psi = Psi_1
                steps_since_merging = 0
            else:
                choice = "gcg"
                u_plus = u_hat_plus
                local_Psi = Psi_k
                Psi_k = max(Psi_k / 2, self.machine_precision)
                steps_since_merging += 1

            # Low-dimensional step
            K_support = self.k(u_plus.support)
            ssn = SSN(K=K_support, alpha=self.alpha, target=self.target, M=self.M)
            u_raw = ssn.solve(tol=local_Psi, u_0=u_plus.coefficients)
            u_raw[np.abs(u_raw) < self.machine_precision] = 0
            # Reconstruct u
            u = Measure(
                support=u_plus.support[u_raw != 0].copy(),
                coefficients=u_raw[u_raw != 0].copy(),
            )
            p_u = self.p(u)
            # if choice == "newton":
            #     last_value_merging = self.j(u)

            logging.info(
                f"{k}: {choice}, lazy: {global_valid}, merged {merged}, support: {u.support}, grad_norm:{grad_norm:.3E}, objective: {self.j(u):.3E}"
            )
            k += 1
            grad_norms.append(grad_norm)
            times.append(time.time() - initial_time)
            supports.append(len(u.support))
            objective_values.append(self.j(u))

        # Last merging
        c_points, c_coefs = tuple(zip(*self.local_merging(u, p_u)))
        u = Measure(c_points, c_coefs)
        return u, grad_norms, times, supports, objective_values
