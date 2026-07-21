import numpy as np
import sys
import logging
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Callable

module_path = Path(__file__).resolve().parent.parent
if module_path not in sys.path:
    sys.path.append(str(module_path))
src_path = (module_path / "src").resolve()
if src_path not in sys.path:
    sys.path.append(str(src_path))
from lib.measure import Measure
from rpdap import RPDAP
from rnlgcg import RNLGCG

results_dir = Path("results/rkhs")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

objective_offset = 10  # 30
X_size = 1000  # 1000
kernel_variance = 0.01  # 0.0001
reproducing_variance = 0.0001  # 0.01
source_nbr = 20  # 20
R = 0.1
rng = np.random.default_rng(seed=43)
omega_dim = 5  # 5
Omega = np.array([[-1, 1]] * omega_dim)
alpha = 3.5  # 1e-0
optimum = 6.97062025791239


def sample_domain(
    size: int, domain: np.ndarray, rng: np.random._generator.Generator
) -> np.ndarray:
    # Generate a uniform sample of shape (size,domain.shape[0]) in the given domain
    columns = []
    for i, bounds in enumerate(domain):
        if i == 0:
            columns.append(rng.random((size, 1)) * (bounds[1] - bounds[0]) + bounds[0])
        else:
            columns.append(rng.random((size, 1)) * (bounds[1] - bounds[0]) + bounds[0])
    sample = np.concatenate(columns, axis=1)
    return sample


def distribute_points(points_nbr, separation):
    to_return = []
    while len(to_return) < points_nbr:
        point = sample_domain(1, Omega, rng).flatten()
        if not len(to_return):
            to_return.append(point)
        elif not any(
            np.linalg.norm(point - old_point) < 2 * separation
            for old_point in to_return
        ) and not any(
            np.min([np.abs(poi - bound[0]), np.abs(poi - bound[1])]) < separation
            for poi, bound in zip(point, Omega)
        ):
            to_return.append(point)
    return np.array(to_return)


true_sources = distribute_points(source_nbr, 2 * R)
true_weights = sample_domain(source_nbr, np.array([[0.2, 1]]), rng).flatten()
# logging.info(true_sources)
# logging.info(true_weights)


def abstract_gaussian(mean: float, variance: float):
    constant = 1 / (np.sqrt(2 * np.pi * variance)) ** omega_dim

    def kernel(x):
        # Input is 2D array of shape (number of points, Omega dimension)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        inner = (-0.5 * np.sum((x - mean) ** 2, axis=1)) / variance
        outer = constant * np.exp(inner)
        return outer  # shape=(len(x),)

    return kernel


def abstract_gaussian_grad(mean: float, variance: float):
    first_order = abstract_gaussian(mean, variance)

    def grad_kernel(x):
        # Input is 2D array of shape (number of points, Omega dimension)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        grad_factor = -(x - mean) / variance
        return grad_factor * first_order(x)[:, None]  # shape=(len(x), Omega.shape[0])

    return grad_kernel


def abstract_gaussian_hess(mean: float, variance: float):
    first_order = abstract_gaussian(mean, variance)

    def hess_kernel(x):
        # Input is 2D array of shape (number of points, Omega dimension)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        diff = x - mean
        outer = (
            diff[:, :, None] * diff[:, None, :] / variance**2
            - np.eye(x.shape[1]) / variance
        )
        return (
            first_order(x)[:, None, None] * outer
        )  # shape=(len(x), Omega.shape[0], Omega.shape[0])

    return hess_kernel


kernel = abstract_gaussian(0, kernel_variance)
grad_kernel = abstract_gaussian_grad(0, kernel_variance)
hess_kernel = abstract_gaussian_hess(0, kernel_variance)

reproducing_kernel = abstract_gaussian(0, reproducing_variance)
grad_reproducing_kernel = abstract_gaussian_grad(0, reproducing_variance)
hess_reproducing_kernel = abstract_gaussian_hess(0, reproducing_variance)

k_tilde = abstract_gaussian(0, kernel_variance + reproducing_variance)
grad_k_tilde = abstract_gaussian_grad(0, kernel_variance + reproducing_variance)
hess_k_tilde = abstract_gaussian_hess(0, kernel_variance + reproducing_variance)

k_tilde_sigma = abstract_gaussian(0, 2 * kernel_variance + reproducing_variance)
grad_k_tilde_sigma = abstract_gaussian_grad(
    0, 2 * kernel_variance + reproducing_variance
)
hess_k_tilde_sigma = abstract_gaussian_hess(
    0, 2 * kernel_variance + reproducing_variance
)

# generate target
rng = np.random.default_rng(64)
peak_distribution = rng.multinomial(X_size, true_weights / np.sum(true_weights))
# logging.info(peak_distribution)
barycenters = []
sample = []
for i, peak_number in enumerate(peak_distribution):
    local_sample = rng.multivariate_normal(
        mean=true_sources[i],
        cov=kernel_variance * np.eye(true_sources.shape[1]),
        size=peak_number,
    )
    barycenters.append(np.mean(local_sample, axis=0))
    sample += list(local_sample)
# logging.info(np.linalg.norm(np.array(barycenters) - true_sources, axis=1))
X = np.array(sample)
# logging.info(X)


def diff_matrix(fct: Callable, a: np.ndarray, b: np.ndarray, output_dim: tuple = ()):
    final_dim = [len(a), len(b)] + list(output_dim)
    difference_matrix = a[:, None, :] - b[None, :, :]
    in_2d = difference_matrix.reshape(-1, omega_dim)
    applied = fct(in_2d)
    reshaped = applied.reshape(*final_dim)
    return reshaped  # shape=(len(a), len(b), *output_dim)


def t_vector(fct: Callable, a: np.ndarray, output_dim: tuple = ()):
    reshaped = diff_matrix(fct, X, a, output_dim)
    summed = np.sum(reshaped, axis=0) / len(X)
    return summed  # shape=(len(a), *output_dim)


def p(u):
    support = u.support.copy()
    coefs = u.coefficients.copy()

    def inner(x):
        # Input is 2D array of shape (number of points, Omega dimension)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        if len(coefs):
            diff_support = diff_matrix(k_tilde_sigma, x, support)
            phi_part = diff_support @ coefs
        else:
            phi_part = 0
        target_part = t_vector(k_tilde, x)
        return -phi_part + target_part

    return inner


def grad_p(u):
    support = u.support.copy()
    coefs = u.coefficients.copy()

    def inner(x):
        # Input is 2D array of shape (number of points, Omega dimension)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        if len(coefs):
            diff_support = diff_matrix(grad_k_tilde_sigma, x, support, (omega_dim,))
            phi_part = np.einsum("nmd,m->nd", diff_support, coefs)
        else:
            phi_part = 0
        target_part = t_vector(grad_k_tilde, x, (omega_dim,))
        return -phi_part - target_part

    return inner


def hess_p(u):
    support = u.support.copy()
    coefs = u.coefficients.copy()

    def inner(x):
        # Input is 2D array of shape (number of points, Omega dimension)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        if len(coefs):
            diff_support = diff_matrix(
                hess_k_tilde_sigma, x, support, (omega_dim, omega_dim)
            )
            phi_part = np.einsum("nmde,m->nde", diff_support, coefs)
        else:
            phi_part = 0
        target_part = t_vector(hess_k_tilde, x, (omega_dim, omega_dim))
        return -phi_part + target_part

    return inner


def J(u: Measure) -> float:
    if not len(u.coefficients):
        return objective_offset
    support = u.support.copy()
    weights = u.coefficients.copy()
    matrix_part = (
        0.5 * weights.T @ diff_matrix(k_tilde_sigma, support, support) @ weights
    )
    target_part = t_vector(k_tilde, support) @ weights
    reg_part = alpha * np.linalg.norm(weights, ord=1)
    return matrix_part - target_part + reg_part + objective_offset


def j_N(weights: np.ndarray, support: np.ndarray) -> float:
    if not len(weights):
        return objective_offset
    matrix_part = (
        0.5 * weights.T @ diff_matrix(k_tilde_sigma, support, support) @ weights
    )
    target_part = t_vector(k_tilde, support) @ weights
    reg_part = alpha * np.linalg.norm(weights, ord=1)
    return matrix_part - target_part + reg_part + objective_offset


def grad_j_N(coefs, positions):
    u = Measure(support=positions, coefficients=coefs)
    p_u = p(u)
    grad_p_u = grad_p(u)
    nabla_x = -coefs.reshape(-1, 1) * grad_p_u(positions)
    nabla_u = -p_u(positions) + alpha * np.sign(coefs)
    return np.concatenate([nabla_x.flatten(), nabla_u])


def hess_f_N(coefs, positions):
    u = Measure(support=positions, coefficients=coefs)
    grad_p_u = grad_p(u)
    grad_p_vals = grad_p_u(positions)
    hess_p_u = hess_p(u)
    hess_p_vals = hess_p_u(positions)
    positions = positions
    n = len(positions)
    nabla_uu = diff_matrix(k_tilde_sigma, positions, positions)
    nabla_xu = np.zeros((n * omega_dim, n))
    nabla_xx = np.zeros((n * omega_dim, n * omega_dim))
    for i in range(n):
        for j in range(n):
            nabla_xu[i * omega_dim : (i + 1) * omega_dim, j] = coefs[
                i
            ] * grad_k_tilde_sigma(positions[i] - positions[j])
            nabla_xx[
                i * omega_dim : (i + 1) * omega_dim, j * omega_dim : (j + 1) * omega_dim
            ] = (-coefs[i] * coefs[j] * hess_k_tilde_sigma(positions[i] - positions[j]))
            if i == j:
                nabla_xu[i * omega_dim : (i + 1) * omega_dim, j] -= grad_p_vals[i]
                nabla_xx[
                    i * omega_dim : (i + 1) * omega_dim,
                    j * omega_dim : (i + 1) * omega_dim,
                ] -= (
                    coefs[i] * hess_p_vals[i]
                )
    nabla_ux = nabla_xu.copy().T
    top = np.concatenate([nabla_xx, nabla_xu], axis=1)
    bottom = np.concatenate([nabla_ux, nabla_uu], axis=1)
    return np.concatenate([top, bottom], axis=0)


g = lambda u: alpha * np.linalg.norm(u, ord=1)


def adapt_time(times, residuals, frame=100, resolution=1):
    to_return = []
    last_pos = 0
    last_res = residuals[0]
    for t in range(int(frame / resolution)):
        minimim_time = t * resolution
        maximum_time = (t + 1) * resolution
        added = False
        for i, (res, tim) in enumerate(zip(residuals[last_pos:], times[last_pos:])):
            if tim < maximum_time and tim >= minimim_time:
                to_return.append(res)
                last_res = res
                last_pos += i + 1
                added = True
                break
        if not added:
            to_return.append(last_res)
        if t * resolution >= times[-1]:
            break
    to_return.append(residuals[-1])
    return to_return


def bring_to_same_length(arrays):
    max_length = max(len(arr) for arr in arrays)
    new_arrays = []
    for arr in arrays:
        if len(arr) < max_length:
            last_val = arr[-1]
            arr = arr + [last_val] * (max_length - len(arr))
        new_arrays.append(arr)
    return new_arrays


def compute_distances(u: Measure) -> tuple:
    cought = np.zeros(10)
    for x in true_sources:
        distances = np.linalg.norm(x - u.support, axis=1)
        for i in range(10):
            if any(distances < 0.01 * (i + 1)):
                cought[i:] += 1
                break
    logging.info(f"Number of true sources at distance 0.01*i: {cought}")


def experiment(n_runs=5):
    exp_rpdap = RPDAP(
        alpha=alpha,
        Omega=Omega,
        j=J,
        g=g,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        global_search_resolution=5,
        X=X,
        reproducing_kernel=reproducing_kernel,
        objective_offset=objective_offset,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
        sample_size=1000,
    )
    exp_rnlgcg = RNLGCG(
        g=g,
        hess_f_N=hess_f_N,
        j=J,
        j_N=j_N,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        grad_j_N=grad_j_N,
        alpha=alpha,
        Omega=Omega,
        global_search_resolution=5,
        X=X,
        reproducing_kernel=reproducing_kernel,
        objective_offset=objective_offset,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
        R=R,
        sample_size=210,
    )
    exp_rpdap.newton_tolerance = 0.2
    exp_rnlgcg.newton_tolerance = 0.2
    resolution = 0.1

    # RPDAP
    exp_rpdap.sampling_probability = 1 - 1e-16
    exp_rpdap.sample_size = 200
    exp_rpdap.newton_tolerance = 0.5
    rpdap_supports = []
    rpdap_objectives = []
    all_times_rpdap = []
    for i in range(n_runs):
        logging.info(f"Computing RPDAP solution {i+1}/{n_runs}")
        u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = (
            exp_rpdap.solve(
                tol=1e-13,
                sampling="stochastic",
                mode="exact",
                log_results=False,
                max_time=3600,
                # optimum=optimum,
            )
        )
        rpdap_objectives.append(objective_values_rpdap)
        rpdap_supports.append(supports_rpdap)
        all_times_rpdap.append(times_rpdap)
        compute_distances(u_rpdap)
    rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
        n_runs
    )

    # PDAP
    logging.info(f"Computing PDAP solution")
    exp_rpdap.global_search_resolution = 5
    u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, _ = exp_rpdap.solve(
        tol=1e-12,
        sampling="deterministic",
        mode="exact",
        log_results=False,
        max_time=3600,
        # optimum=optimum,
    )
    compute_distances(u_pdap)

    # # RLPDAP
    # exp_rpdap.sampling_probability = 1 - 1e-16
    # exp_rpdap.sample_size = 250
    # exp_rpdap.newton_tolerance = 0.5
    # rlpdap_supports = []
    # rlpdap_objectives = []
    # all_times_rlpdap = []
    # for i in range(n_runs):
    #     logging.info(f"Computing RLPDAP solution {i+1}/{n_runs}")
    #     u_rlpdap, times_rlpdap, supports_rlpdap, objective_values_rlpdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=1e-12,
    #             sampling="stochastic",
    #             mode="lazy",
    #             log_results=False,
    #         )
    #     )
    #     rlpdap_objectives.append(objective_values_rlpdap)
    #     rlpdap_supports.append(supports_rlpdap)
    #     all_times_rlpdap.append(times_rlpdap)
    #     compute_distances(u_rlpdap)
    # rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    # rlpdap_supports_ste = np.std(
    #     bring_to_same_length(rlpdap_supports), axis=0
    # ) / np.sqrt(n_runs)

    # # LPDAP
    # logging.info(f"Computing LPDAP solution")
    # exp_rpdap.global_search_resolution = 6
    # u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
    #     exp_rpdap.solve(
    #         tol=1e-12, sampling="deterministic", mode="lazy", log_results=False
    #     )
    # )
    # compute_distances(u_lpdap)

    # # RNLGCG
    # exp_rnlgcg.sampling_probability = 1 - 1e-16
    # exp_rnlgcg.sample_size = 250
    # exp_rnlgcg.newton_tolerance = 0.6
    # rnlgcg_supports = []
    # rnlgcg_objectives = []
    # all_times_rnlgcg = []
    # for i in range(1):
    #     logging.info(f"Computing RNLGCG solution {i+1}/{n_runs}")
    #     u_rnlgcg, times_rnlgcg, supports_rnlgcg, objective_values_rnlgcg, _, _ = (
    #         exp_rnlgcg.solve(
    #             tol=1e-12,
    #             sampling="stochastic",
    #             mode="lazy",
    #             log_results=True,
    #             # max_time=600,
    #         )
    #     )
    #     rnlgcg_objectives.append(objective_values_rnlgcg)
    #     rnlgcg_supports.append(supports_rnlgcg)
    #     all_times_rnlgcg.append(times_rnlgcg)
    #     compute_distances(u_rnlgcg)
    # rnlgcg_supports_mean = np.mean(bring_to_same_length(rnlgcg_supports), axis=0)
    # rnlgcg_supports_ste = np.std(
    #     bring_to_same_length(rnlgcg_supports), axis=0
    # ) / np.sqrt(n_runs)

    # # NLGCG
    # logging.info(f"Computing NLGCG solution")
    # exp_rnlgcg.global_search_resolution = 5
    # u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
    #     exp_rnlgcg.solve(
    #         tol=1e-12,
    #         sampling="deterministic",
    #         mode="lazy",
    #         log_results=True,
    #         max_time=600,
    #     )
    # )
    # compute_distances(u_nlgcg)

    # optimum = (
    #     min(
    #         [
    #             objective_values_pdap[-1],
    #             objective_values_lpdap[-1],
    #             objective_values_nlgcg[-1],
    #             min([obj[-1] for obj in rpdap_objectives]),
    #             min([obj[-1] for obj in rlpdap_objectives]),
    #             min([obj[-1] for obj in rnlgcg_objectives]),
    #         ]
    #     )
    #     - 1e-13
    # )

    # residuals_pdap = adapt_time(
    #     times_pdap,
    #     [obj - optimum for obj in objective_values_pdap],
    #     frame=100,
    #     resolution=resolution,
    # )
    # residuals_lpdap = adapt_time(
    #     times_lpdap,
    #     [obj - optimum for obj in objective_values_lpdap],
    #     frame=100,
    #     resolution=resolution,
    # )
    # residuals_nlgcg = adapt_time(
    #     times_nlgcg,
    #     [obj - optimum for obj in objective_values_nlgcg],
    #     frame=100,
    #     resolution=resolution,
    # )
    # rpdap_residuals = []
    # for times, obj in zip(all_times_rpdap, rpdap_objectives):
    #     rpdap_residuals.append(
    #         adapt_time(times, obj - optimum, frame=100, resolution=resolution)
    #     )
    # rpdap_residuals_mean = np.mean(bring_to_same_length(rpdap_residuals), axis=0)
    # rpdap_residuals_ste = np.std(
    #     bring_to_same_length(rpdap_residuals), axis=0
    # ) / np.sqrt(
    #     10
    # )  # standard error
    # rlpdap_residuals = []
    # for times, obj in zip(all_times_rlpdap, rlpdap_objectives):
    #     rlpdap_residuals.append(
    #         adapt_time(times, obj - optimum, frame=100, resolution=resolution)
    #     )
    # rlpdap_residuals_mean = np.mean(bring_to_same_length(rlpdap_residuals), axis=0)
    # rlpdap_residuals_ste = np.std(
    #     bring_to_same_length(rlpdap_residuals), axis=0
    # ) / np.sqrt(
    #     10
    # )  # standard error
    # rnlgcg_residuals = []
    # for times, obj in zip(all_times_rnlgcg, rnlgcg_objectives):
    #     rnlgcg_residuals.append(
    #         adapt_time(times, obj - optimum, frame=100, resolution=resolution)
    #     )
    # rnlgcg_residuals_mean = np.mean(bring_to_same_length(rnlgcg_residuals), axis=0)
    # rnlgcg_residuals_ste = np.std(
    #     bring_to_same_length(rnlgcg_residuals), axis=0
    # ) / np.sqrt(
    #     10
    # )  # standard error

    # logging.getLogger().setLevel(logging.WARNING)  # Reinstate logging

    # # Plot residuals
    # fig, ax = plt.subplots(figsize=(5, 5))
    # names = ["PDAP", "RPDAP", "LPDAP", "RLPDAP", "NLGCG", "RNLGCG"]
    # styles = ["-", ":", "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    # colors = ["red", "red", "green", "green", "blue", "blue"]
    # for array, name, style, color in zip(
    #     [
    #         residuals_pdap,
    #         rpdap_residuals_mean,
    #         residuals_lpdap,
    #         rlpdap_residuals_mean,
    #         residuals_nlgcg,
    #         rnlgcg_residuals_mean,
    #     ],
    #     names,
    #     styles,
    #     colors,
    # ):
    #     ax.semilogy(
    #         np.arange(len(array)) * resolution,
    #         array,
    #         linestyle=style,
    #         label=name,
    #         c=color,
    #     )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(rpdap_residuals_mean)) * resolution,
    #             np.arange(len(rpdap_residuals_mean))[::-1] * resolution,
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.maximum(
    #                 np.array(rpdap_residuals_mean) - np.array(rpdap_residuals_ste),
    #                 1e-13,
    #             ),
    #             np.array(rpdap_residuals_mean)[::-1]
    #             + np.array(rpdap_residuals_ste)[::-1],
    #         )
    #     ),
    #     "red",
    #     alpha=0.3,
    # )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(rlpdap_residuals_mean)) * resolution,
    #             np.arange(len(rlpdap_residuals_mean))[::-1] * resolution,
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.maximum(
    #                 np.array(rlpdap_residuals_mean) - np.array(rlpdap_residuals_ste),
    #                 1e-13,
    #             ),
    #             np.array(rlpdap_residuals_mean)[::-1]
    #             + np.array(rlpdap_residuals_ste)[::-1],
    #         )
    #     ),
    #     "green",
    #     alpha=0.3,
    # )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(rnlgcg_residuals_mean)) * resolution,
    #             np.arange(len(rnlgcg_residuals_mean))[::-1] * resolution,
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.maximum(
    #                 np.array(rnlgcg_residuals_mean) - np.array(rnlgcg_residuals_ste),
    #                 1e-13,
    #             ),
    #             np.array(rnlgcg_residuals_mean)[::-1]
    #             + np.array(rnlgcg_residuals_ste)[::-1],
    #         )
    #     ),
    #     "blue",
    #     alpha=0.3,
    # )
    # plt.ylabel("Objective residual")
    # plt.xlabel("Time (s)")
    # plt.ylim(1e-10, 1e-2)
    # plt.xlim(0, 0.35)
    # ax.legend()
    # plt.savefig(results_dir / "residuals.png", bbox_inches="tight")
    # plt.close()

    # # Plot supports
    # fig, ax = plt.subplots(figsize=(5, 5))
    # names = ["PDAP", "RPDAP", "LPDAP", "RLPDAP", "NLGCG", "RNLGCG"]
    # styles = ["-", ":", "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    # colors = ["red", "red", "green", "green", "blue", "blue"]
    # for array, name, style, color in zip(
    #     [
    #         supports_pdap,
    #         rpdap_supports_mean,
    #         supports_lpdap,
    #         rlpdap_supports_mean,
    #         supports_nlgcg,
    #         rnlgcg_supports_mean,
    #     ],
    #     names,
    #     styles,
    #     colors,
    # ):
    #     ax.plot(np.arange(len(array)), array, linestyle=style, label=name, c=color)
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(rpdap_supports_mean)),
    #             np.arange(len(rpdap_supports_mean))[::-1],
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.array(rpdap_supports_mean) - np.array(rpdap_supports_ste),
    #             np.array(rpdap_supports_mean)[::-1]
    #             + np.array(rpdap_supports_ste)[::-1],
    #         )
    #     ),
    #     "red",
    #     alpha=0.3,
    # )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(rlpdap_supports_mean)),
    #             np.arange(len(rlpdap_supports_mean))[::-1],
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.array(rlpdap_supports_mean) - np.array(rlpdap_supports_ste),
    #             np.array(rlpdap_supports_mean)[::-1]
    #             + np.array(rlpdap_supports_ste)[::-1],
    #         )
    #     ),
    #     "green",
    #     alpha=0.3,
    # )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(rnlgcg_supports_mean)),
    #             np.arange(len(rnlgcg_supports_mean))[::-1],
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.array(rnlgcg_supports_mean) - np.array(rnlgcg_supports_ste),
    #             np.array(rnlgcg_supports_mean)[::-1]
    #             + np.array(rnlgcg_supports_ste)[::-1],
    #         )
    #     ),
    #     "blue",
    #     alpha=0.3,
    # )
    # plt.ylabel("Support points")
    # plt.xlabel("Iterations")
    # ax.legend()
    # plt.savefig(results_dir / "supports.png", bbox_inches="tight")
    # plt.close()

    # # Plot solution
    # fig, ax = plt.subplots(figsize=(5, 5))
    # a = np.linspace(Omega[0][0], Omega[0][1], 1000)
    # true_vals = np.sum(
    #     np.array(
    #         [
    #             wgh * abstract_gaussian(src, 2)(a)
    #             for src, wgh in zip(true_sources, true_weights)
    #         ]
    #     ),
    #     axis=0,
    # )
    # pred_vals = np.sum(
    #     np.array(
    #         [
    #             wgh * abstract_gaussian(src, 2)(a)
    #             for src, wgh in zip(u_rpdap.support.flatten(), u_rpdap.coefficients)
    #         ]
    #     ),
    #     axis=0,
    # )
    # names = ["True distribution", "Predicted distribution"]
    # styles = ["-", "--"]
    # for signal, name, style in zip([true_vals, pred_vals], names, styles):
    #     plt.plot(a, signal, style, label=name)
    # plt.xlabel("Time")
    # ax.legend()
    # plt.savefig(results_dir / "solution.png", bbox_inches="tight")
    # plt.close()

    # logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
