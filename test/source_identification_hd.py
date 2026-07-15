import numpy as np
import sys
import logging
import matplotlib.pyplot as plt
from pathlib import Path

module_path = Path(__file__).resolve().parent.parent
if module_path not in sys.path:
    sys.path.append(str(module_path))
src_path = (module_path / "src").resolve()
if src_path not in sys.path:
    sys.path.append(str(src_path))
from lib.measure import Measure
from rpdap import RPDAP
from rnlgcg import RNLGCG

results_dir = Path("results/source_identification_hd")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

Omega = np.array([[-1, 1]] * 3)
source_nbr = 40
observation_nbr = 100
alpha = 1e-1
observation_resolution = 10
std_factor = 0.0175
rng = np.random.default_rng(seed=43)
R = 0.1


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
true_weights = sample_domain(source_nbr, np.array([[-1, 1]]), rng).flatten()
# weight_signs = np.sign(true_weights)
# true_weights = weight_signs * (np.sqrt(np.abs(true_weights)))

logging.info(true_weights)

# observations = distribute_points(observation_nbr, 0.5 * R)
observations = (
    np.array(
        np.meshgrid(
            *(
                np.linspace(bound[0], bound[1], observation_resolution + 2)[1:-1]
                for bound in Omega
            )
        )
    )
    .reshape(len(Omega), -1)
    .T
)


def kernel(x):
    # Input is 2D array of shape (number of points, Omega dimension)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    columns = []
    outer_factor = np.sqrt(std_factor * np.pi) ** Omega.shape[0]
    for point in observations:
        diff = point - x  # (len(x), Omega.shape[0])
        norms = -np.square(np.linalg.norm(diff, axis=1)) / std_factor  # (len(x),)
        exponentiated = np.exp(norms)  # (len(x),)
        columns.append(exponentiated)
    result = (
        np.transpose(np.array(columns), axes=(1, 0)) / outer_factor
    )  # shape=(len(x), len(observations))
    return result


def grad_kernel(x):
    # Input is 2D array of shape (number of points, Omega dimension)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    gradients = []
    outer_factor = std_factor * np.sqrt(std_factor * np.pi) ** Omega.shape[0] / 2
    for point in observations:
        diff = point - x  # (len(x), Omega.shape[0])
        norms = -np.square(np.linalg.norm(diff, axis=1)) / std_factor  # (len(x),)
        exponentiated = np.exp(norms)  # (len(x),)
        gradient = diff * exponentiated.reshape(-1, 1)  # shape=(len(x),Omega.shape[0])
        gradients.append(gradient)
    result = (
        np.transpose(np.array(gradients), axes=(1, 0, 2)) / outer_factor
    )  # The Jacobian of kappa, shape=(len(x), len(observations), Omega.shape[0])
    return result


def hess_kernel(x):
    # Input is 2D array of shape (number of points, Omega dimension)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    hessians = []
    outer_factors = [
        -std_factor * np.sqrt(std_factor * np.pi) ** Omega.shape[0] / 2,
        std_factor**2 * np.sqrt(std_factor * np.pi) ** Omega.shape[0] / 4,
    ]
    for point in observations:
        diff = point - x  # (len(x), Omega.shape[0])
        norms = -np.square(np.linalg.norm(diff, axis=1)) / std_factor  # (len(x),)
        exponentiated_normed_1 = np.exp(norms) / outer_factors[0]  # (len(x),)
        exponentiated_normed_2 = np.exp(norms) / outer_factors[1]  # (len(x),)
        first_part = np.repeat(
            np.eye(Omega.shape[0])[np.newaxis, :], len(x), axis=0
        ) * exponentiated_normed_1.reshape(
            -1, 1, 1
        )  # shape=(len(x),Omega.shape[0],Omega.shape[0])
        second_part = np.einsum(
            "ij,ik->ijk", diff, diff
        ) * exponentiated_normed_2.reshape(
            -1, 1, 1
        )  # shape=(len(x),Omega.shape[0],Omega.shape[0])
        hessians.append(first_part + second_part)
    result = np.transpose(
        np.array(hessians), axes=(1, 0, 2, 3)
    )  # The derivative of the Jacobian of kappa, shape=(len(x), len(observations), Omega.shape[0], Omega.shape[0])
    return result


u_hat = Measure(support=true_sources, coefficients=true_weights)
target = u_hat.duality_pairing(kernel)

g = lambda u: alpha * np.linalg.norm(u, ord=1)
f = lambda y: (0.5 * np.linalg.norm(y - target) ** 2) / len(observations)
grad_f = lambda x: (x - target) / len(observations)
hess_f = lambda x: np.identity(len(x)) / len(observations)
j = lambda u: f(u.duality_pairing(kernel)) + g(u.coefficients)


def p(u):
    Ku = u.duality_pairing(kernel)
    inner = (Ku - target) / len(observations)
    return lambda x: -kernel(x) @ inner


def grad_p(u):
    inner = (target - u.duality_pairing(kernel)) / len(observations)
    return lambda x: np.tensordot(grad_kernel(x), inner, axes=([1, 0]))


def hess_p(u):
    inner = (target - u.duality_pairing(kernel)) / len(observations)
    return lambda x: np.tensordot(hess_kernel(x), inner, axes=([1, 0]))


def j_N(coefs, positions):
    K_matrix = kernel(positions)
    grad_F = (K_matrix.T @ coefs).flatten() - target
    return (0.5 * np.linalg.norm(grad_F) ** 2) / len(
        observations
    ) + alpha * np.linalg.norm(coefs, ord=1)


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
    hess_p_u = hess_p(u)
    grad_p_vals = grad_p_u(positions)
    hess_p_vals = hess_p_u(positions)
    kappa_values = kernel(positions)
    grad_kappa_values = grad_kernel(positions)

    matrix_dimension = len(positions) * Omega.shape[0] + len(coefs)
    hesse_matrix = np.zeros((matrix_dimension, matrix_dimension))
    step = Omega.shape[0]
    coefs_delay = step * len(positions)
    for i in range(len(positions)):
        for j in range(len(positions)):
            if j < i:
                continue
            block_xx = (
                coefs[i]
                * coefs[j]
                * np.matmul(grad_kappa_values[i].T, grad_kappa_values[j])
            ) / len(observations)
            block_uu = np.dot(kappa_values[i], kappa_values[j]) / len(observations)
            if i == j:
                block_xx -= coefs[i] * hess_p_vals[i]

            # nabla_{x_i,x_j}
            hesse_matrix[i * step : (i + 1) * step, j * step : (j + 1) * step] = (
                block_xx
            )
            hesse_matrix[j * step : (j + 1) * step, i * step : (i + 1) * step] = (
                block_xx.T
            )
            # nabla_{u_i,u_j}
            hesse_matrix[coefs_delay + i, coefs_delay + j] = block_uu
            hesse_matrix[coefs_delay + j, coefs_delay + i] = block_uu
    for i in range(len(positions)):
        for j in range(len(positions)):
            block_xu = (
                coefs[i]
                * np.matmul(grad_kappa_values[i].T, kappa_values[j])
                / len(observations)
            )
            if i == j:
                block_xu -= grad_p_vals[i]
            # nabla_{x_i,u_j}
            hesse_matrix[i * step : (i + 1) * step, coefs_delay + j] = block_xu
            hesse_matrix[coefs_delay + j, i * step : (i + 1) * step] = block_xu.T
    return hesse_matrix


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
    cought_005 = 0
    cought_01 = 0
    cought_025 = 0
    cought_05 = 0
    for x in true_sources:
        distances = np.linalg.norm(x - u.support, axis=1)
        if any(distances < 0.005):
            cought_005 += 1
            cought_01 += 1
            cought_025 += 1
            cought_05 += 1
        elif any(distances < 0.01):
            cought_01 += 1
            cought_025 += 1
            cought_05 += 1
        elif any(distances < 0.025):
            cought_025 += 1
            cought_05 += 1
        elif any(distances < 0.05):
            cought_05 += 1
    logging.info(
        f"Number of true sources at distance 0.005: {cought_005}, 0.01: {cought_01}, 0.025: {cought_025}, 0.05: {cought_05}"
    )


def experiment(n_runs=5):
    exp_rpdap = RPDAP(
        alpha=alpha,
        Omega=Omega,
        target=target,
        kernel=kernel,
        j=j,
        g=g,
        f=f,
        grad_f=grad_f,
        hess_f=hess_f,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        global_search_resolution=3,
        sample_size=50,
    )
    exp_rnlgcg = RNLGCG(
        target=target,
        kernel=kernel,
        g=g,
        f=f,
        grad_f=grad_f,
        hess_f=hess_f,
        hess_f_N=hess_f_N,
        j=j,
        j_N=j_N,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        grad_j_N=grad_j_N,
        alpha=alpha,
        Omega=Omega,
        global_search_resolution=3,
        sample_size=50,
        R=R,
    )
    # exp_rpdap.newton_tolerance = (
    #     Omega[0][1] - Omega[0][0]
    # ) / exp_rpdap.global_search_resolution
    # exp_rnlgcg.newton_tolerance = (
    #     Omega[0][1] - Omega[0][0]
    # ) / exp_rnlgcg.global_search_resolution
    exp_rpdap.newton_tolerance = 2 / 3
    exp_rnlgcg.newton_tolerance = 0.2

    resolution = 1

    # # PDAP
    # logging.info(f"Computing PDAP solution")
    # u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, _ = exp_rpdap.solve(
    #     tol=1e-12,
    #     sampling="deterministic",
    #     mode="exact",
    #     log_results=False,
    # )
    # compute_distances(u_pdap)

    # # LPDAP
    # logging.info(f"Computing LPDAP solution")
    # u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
    #     exp_rpdap.solve(
    #         tol=1e-12,
    #         sampling="deterministic",
    #         mode="lazy",
    #         log_results=False,
    #     )
    # )
    # compute_distances(u_lpdap)

    # # NLGCG
    # logging.info(f"Computing NLGCG solution")
    # u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
    #     exp_rnlgcg.solve(
    #         tol=1e-12,
    #         sampling="deterministic",
    #         mode="lazy",
    #         log_results=False,
    #     )
    # )
    # compute_distances(u_nlgcg)

    # # RPDAP
    # rpdap_supports = []
    # rpdap_objectives = []
    # all_times_rpdap = []
    # for i in range(n_runs):
    #     logging.info(f"Computing RPDAP solution {i+1}/{n_runs}")
    #     u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=1e-12,
    #             sampling="stochastic",
    #             mode="exact",
    #             log_results=False,
    #         )
    #     )
    #     compute_distances(u_rpdap)
    #     rpdap_objectives.append(objective_values_rpdap)
    #     rpdap_supports.append(supports_rpdap)
    #     all_times_rpdap.append(times_rpdap)
    # rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    # rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
    #     n_runs
    # )

    # # PDAP
    # for res in [4]:
    #     exp_rpdap.global_search_resolution = res
    #     logging.info(f"Computing PDAP solution")
    #     u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=1e-18,
    #             sampling="deterministic",
    #             mode="exact",
    #             log_results=False,
    #             max_time=1800,
    #         )
    #     )
    #     compute_distances(u_pdap)

    # # RLPDAP
    # exp_rpdap.newton_tolerance = 0.2
    # exp_rpdap.sampling_probability = 1 - 1e-16
    # for sample_size in [2250]:
    #     exp_rpdap.sample_size = sample_size
    #     rlpdap_supports = []
    #     rlpdap_objectives = []
    #     all_times_rlpdap = []
    #     for i in range(1):
    #         logging.info(f"Computing RLPDAP solution {i+1}/{n_runs}")
    #         u_rlpdap, times_rlpdap, supports_rlpdap, objective_values_rlpdap, _, _ = (
    #             exp_rpdap.solve(
    #                 tol=1e-12,
    #                 sampling="stochastic",
    #                 mode="lazy",
    #                 log_results=False,
    #             )
    #         )
    #         compute_distances(u_rlpdap)
    #         rlpdap_objectives.append(objective_values_rlpdap)
    #         rlpdap_supports.append(supports_rlpdap)
    #         all_times_rlpdap.append(times_rlpdap)
    #     rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    #     rlpdap_supports_ste = np.std(
    #         bring_to_same_length(rlpdap_supports), axis=0
    #     ) / np.sqrt(n_runs)

    # # LPDAP
    # for res in [9]:
    #     exp_rpdap.global_search_resolution = res
    #     logging.info(f"Computing LPDAP solution")
    #     u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=1e-12,
    #             sampling="deterministic",
    #             mode="lazy",
    #             log_results=False,
    #             max_time=1800,
    #         )
    #     )
    #     compute_distances(u_lpdap)

    # # RNLGCG
    # exp_rnlgcg.sampling_probability = 1 - 1e-16
    # for sample_size in [250, 2250]:
    #     exp_rnlgcg.sample_size = sample_size
    #     rnlgcg_supports = []
    #     rnlgcg_objectives = []
    #     all_times_rnlgcg = []
    #     for i in range(1):
    #         logging.info(f"Computing RNLGCG solution {i+1}/{n_runs}")
    #         u_rnlgcg, times_rnlgcg, supports_rnlgcg, objective_values_rnlgcg, _, _ = (
    #             exp_rnlgcg.solve(
    #                 tol=1e-12,
    #                 sampling="stochastic",
    #                 mode="lazy",
    #                 log_results=False,
    #             )
    #         )
    #         rnlgcg_objectives.append(objective_values_rnlgcg)
    #         rnlgcg_supports.append(supports_rnlgcg)
    #         all_times_rnlgcg.append(times_rnlgcg)
    #         compute_distances(u_rnlgcg)
    #     rnlgcg_supports_mean = np.mean(bring_to_same_length(rnlgcg_supports), axis=0)
    #     rnlgcg_supports_ste = np.std(
    #         bring_to_same_length(rnlgcg_supports), axis=0
    #     ) / np.sqrt(n_runs)

    # NLGCG
    logging.info(f"Computing NLGCG solution")
    for res in [7, 8, 9]:
        exp_rnlgcg.global_search_resolution = res
        u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
            exp_rnlgcg.solve(
                tol=1e-18,
                sampling="deterministic",
                mode="lazy",
                log_results=False,
                max_time=1200,
            )
        )
        compute_distances(u_nlgcg)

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
    #     frame=3600,
    #     resolution=resolution,
    # )
    # residuals_lpdap = adapt_time(
    #     times_lpdap,
    #     [obj - optimum for obj in objective_values_lpdap],
    #     frame=3600,
    #     resolution=resolution,
    # )
    # residuals_nlgcg = adapt_time(
    #     times_nlgcg,
    #     [obj - optimum for obj in objective_values_nlgcg],
    #     frame=3600,
    #     resolution=resolution,
    # )
    # rpdap_residuals = []
    # for times, obj in zip(all_times_rpdap, rpdap_objectives):
    #     rpdap_residuals.append(
    #         adapt_time(times, obj - optimum, frame=3600, resolution=resolution)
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
    #         adapt_time(times, obj - optimum, frame=3600, resolution=resolution)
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
    #         adapt_time(times, obj - optimum, frame=3600, resolution=resolution)
    #     )
    # rnlgcg_residuals_mean = np.mean(bring_to_same_length(rnlgcg_residuals), axis=0)
    # rnlgcg_residuals_ste = np.std(
    #     bring_to_same_length(rnlgcg_residuals), axis=0
    # ) / np.sqrt(
    #     10
    # )  # standard error

    # logging.getLogger().setLevel(logging.WARNING)  # Supress logging

    # # Plot residuals
    # fig, ax = plt.subplots(figsize=(7, 5))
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
    # plt.ylim(1e-10, 1e1)
    # # plt.xlim(0, 1.12)
    # ax.legend()
    # plt.savefig(results_dir / "residuals.png", bbox_inches="tight")
    # plt.close()

    # # Plot supports
    # fig, ax = plt.subplots(figsize=(7, 5))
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

    # # Plot true and predicted support
    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")
    # for x in true_sources:
    #     ax.scatter(x[0], x[1], x[2], marker="o", c="r")
    # for x in u_rpdap.support:
    #     ax.scatter(x[0], x[1], x[2], marker="o", c="b")
    # plt.show()

    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
