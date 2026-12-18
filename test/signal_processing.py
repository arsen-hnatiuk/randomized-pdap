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

results_dir = Path("results/signal_processing")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

observation_resolution = 120
Omega = np.array([[0.0, observation_resolution // 2]])
alpha = 1e-1
true_sources = np.array([[3.125], [7], [np.sqrt(179)]])
true_weights = np.array([-1, 0.7, 0.5])
optimum = 0.219753862600123
convergence_tolerance = 2e-13

observations = np.arange(0, 1, 1 / observation_resolution)


def kernel(x):
    # Input is 2D array of shape (number of points, Omega dimension)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    columns = []
    for t in observations:
        column = np.sin(2 * np.pi * x * t).flatten()
        columns.append(column)
    result = np.transpose(
        np.array(columns), axes=(1, 0)
    )  # shape=(len(x), len(observations))
    return result


def grad_kernel(x):
    # Input is 2D array of shape (number of points, Omega dimension)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    gradients = []
    for t in observations:
        factor = 2 * np.pi * t
        column = np.cos(2 * np.pi * x * t)  # (len(x), Omega.shape[0])
        gradient = factor * column
        gradients.append(gradient)
    result = np.transpose(
        np.array(gradients), axes=(1, 0, 2)
    )  # The Jacobian of kappa, shape=(len(x), len(observations), Omega.shape[0])
    return result


def hess_kernel(x):
    # Input is 2D array of shape (number of points, Omega dimension)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    hessians = []
    for t in observations:
        factor = -4 * np.pi**2 * t**2
        column = np.sin(2 * np.pi * x * t).reshape(
            -1, 1, 1
        )  # (len(x), Omega.shape[0], Omega.shape[0])
        hessian = factor * column
        hessians.append(hessian)
    result = np.transpose(
        np.array(hessians), axes=(1, 0, 2, 3)
    )  # The derivative of the Jacobian of kappa, shape=(len(x), len(observations), Omega.shape[0], Omega.shape[0])
    return result


u_hat = Measure(support=true_sources, coefficients=true_weights)
target = u_hat.duality_pairing(kernel)

g = lambda u: alpha * np.linalg.norm(u, ord=1)
f = lambda y: 0.5 * np.linalg.norm(y - target) ** 2
grad_f = lambda x: x - target
hess_f = lambda x: np.identity(len(x))
j = lambda u: f(u.duality_pairing(kernel)) + g(u.coefficients)


def p(u):
    Ku = u.duality_pairing(kernel)
    inner = Ku - target
    return lambda x: -kernel(x) @ inner


def grad_p(u):
    inner = target - u.duality_pairing(kernel)
    return lambda x: np.tensordot(grad_kernel(x), inner, axes=([1, 0]))


def hess_p(u):
    inner = target - u.duality_pairing(kernel)
    return lambda x: np.tensordot(hess_kernel(x), inner, axes=([1, 0]))


def j_N(coefs, positions):
    K_matrix = kernel(positions)
    grad_F = (K_matrix.T @ coefs).flatten() - target
    return 0.5 * np.linalg.norm(grad_F) ** 2 + alpha * np.linalg.norm(coefs, ord=1)


def grad_j_N(coefs, positions):
    K_matrix = kernel(positions)
    grad_F = (K_matrix.T @ coefs).flatten() - target
    nabla_x = coefs.reshape(-1, 1) * np.tensordot(
        grad_kernel(positions), grad_F, axes=([1, 0])
    )
    nabla_u = np.dot(K_matrix, grad_F) + alpha * np.sign(coefs)
    return np.append(nabla_x.flatten(), nabla_u, axis=0).flatten()


def hess_f_N(coefs, positions):
    kappa_values = kernel(positions)
    grad_kappa_values = grad_kernel(positions)
    hess_kappa_values = hess_kernel(positions)
    matrix_dimension = len(positions) * Omega.shape[0] + len(coefs)
    hesse_matrix = np.zeros((matrix_dimension, matrix_dimension))
    step = Omega.shape[0]
    coefs_delay = step * len(positions)
    inner = (kappa_values.T @ coefs).flatten() - target
    for i in range(len(positions)):
        # nabla_{x_i,x_j}
        for j in range(len(positions)):
            if j < i:
                continue
            block = (
                coefs[i]
                * coefs[j]
                * np.matmul(grad_kappa_values[i].T, grad_kappa_values[j])
            )
            if i == j:
                block += coefs[i] * np.tensordot(
                    hess_kappa_values[i], inner, axes=([0, 0])
                )
            hesse_matrix[i * step : (i + 1) * step, j * step : (j + 1) * step] = block
            hesse_matrix[j * step : (j + 1) * step, i * step : (i + 1) * step] = block.T
        # nabla_{x_i,u_j}
        for j in range(len(coefs)):
            block = coefs[i] * np.matmul(grad_kappa_values[i].T, kappa_values[j])
            if i == j:
                block += np.matmul(grad_kappa_values[i].T, inner)
            hesse_matrix[i * step : (i + 1) * step, coefs_delay + j] = block
            hesse_matrix[coefs_delay + j, i * step : (i + 1) * step] = block.T
    for i in range(len(coefs)):
        # nabla_{u_i,u_j}
        for j in range(len(coefs)):
            if j < i:
                continue
            block = np.dot(kappa_values[i], kappa_values[j])
            hesse_matrix[coefs_delay + i, coefs_delay + j] = block
            hesse_matrix[coefs_delay + j, coefs_delay + i] = block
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
                to_return.append(min(res, last_res))
                last_res = min(res, last_res)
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
            arr = list(arr) + [last_val] * (max_length - len(arr))
        new_arrays.append(arr)
    return np.array(new_arrays)


def experiment(n_runs=10):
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
        global_search_resolution=80,
        sampling_probability=1 - 1e-6,
        sample_size=200,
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
        global_search_resolution=80,
        sample_size=200,
        sampling_probability=1 - 1e-16,
        R=0.1,
    )
    exp_rpdap.newton_tolerance = 0.5*(
        Omega[0][1] - Omega[0][0]
    ) / (exp_rpdap.global_search_resolution+1)
    exp_rnlgcg.newton_tolerance = 0.5*(
        Omega[0][1] - Omega[0][0]
    ) / (exp_rnlgcg.global_search_resolution+1)

    resolution = 0.05

    # PDAP
    logging.info(f"Computing PDAP solution")
    u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, us_pdap = exp_rpdap.solve(
        tol=convergence_tolerance,
        sampling="deterministic",
        mode="exact",
        log_results=False,
        optimum=optimum,
        max_time=10,
    )
    logging.info("=" * 75)

    # # LPDAP
    # logging.info(f"Computing LPDAP solution")
    # u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
    #     exp_rpdap.solve(
    #         tol=convergence_tolerance,
    #         sampling="deterministic",
    #         mode="lazy",
    #         log_results=False,
    #         optimum=optimum,
    #         max_time=10,
    #     )
    # )
    # logging.info("=" * 75)

    # # NLGCG
    # logging.info(f"Computing NLGCG solution")
    # u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
    #     exp_rnlgcg.solve(
    #         tol=convergence_tolerance,
    #         sampling="deterministic",
    #         mode="lazy",
    #         log_results=False,
    #         optimum=optimum,
    #         max_time=10,
    #     )
    # )
    # logging.info("=" * 75)

    # # RPDAP
    # rpdap_supports = []
    # rpdap_objectives = []
    # all_times_rpdap = []
    # for i in range(n_runs):
    #     logging.info(f"Computing RPDAP solution {i+1}/{n_runs}")
    #     u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=convergence_tolerance,
    #             sampling="stochastic",
    #             mode="exact",
    #             log_results=False,
    #             optimum=optimum,
    #             max_time=10,
    #         )
    #     )
    #     logging.info("=" * 75)
    #     rpdap_objectives.append(objective_values_rpdap)
    #     rpdap_supports.append(supports_rpdap)
    #     all_times_rpdap.append(times_rpdap)
    # rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    # rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
    #     n_runs
    # )

    # # RLPDAP
    # exp_rpdap.sampling_probability = 1 - 1e-16
    # rlpdap_supports = []
    # rlpdap_objectives = []
    # all_times_rlpdap = []
    # for i in range(n_runs):
    #     logging.info(f"Computing RLPDAP solution {i+1}/{n_runs}")
    #     u_rlpdap, times_rlpdap, supports_rlpdap, objective_values_rlpdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=convergence_tolerance,
    #             sampling="stochastic",
    #             mode="lazy",
    #             log_results=False,
    #             optimum=optimum,
    #             max_time=10,
    #         )
    #     )
    #     logging.info("=" * 75)
    #     rlpdap_objectives.append(objective_values_rlpdap)
    #     rlpdap_supports.append(supports_rlpdap)
    #     all_times_rlpdap.append(times_rlpdap)
    # rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    # rlpdap_supports_ste = np.std(
    #     bring_to_same_length(rlpdap_supports), axis=0
    # ) / np.sqrt(n_runs)

    # # RNLGCG
    # rnlgcg_supports = []
    # rnlgcg_objectives = []
    # all_times_rnlgcg = []
    # for i in range(n_runs):
    #     logging.info(f"Computing RNLGCG solution {i+1}/{n_runs}")
    #     u_rnlgcg, times_rnlgcg, supports_rnlgcg, objective_values_rnlgcg, _, _ = (
    #         exp_rnlgcg.solve(
    #             tol=convergence_tolerance,
    #             sampling="stochastic",
    #             mode="lazy",
    #             log_results=False,
    #             optimum=optimum,
    #             max_time=10,
    #         )
    #     )
    #     logging.info("=" * 75)
    #     rnlgcg_objectives.append(objective_values_rnlgcg)
    #     rnlgcg_supports.append(supports_rnlgcg)
    #     all_times_rnlgcg.append(times_rnlgcg)
    # rnlgcg_supports_mean = np.mean(bring_to_same_length(rnlgcg_supports), axis=0)
    # rnlgcg_supports_ste = np.std(
    #     bring_to_same_length(rnlgcg_supports), axis=0
    # ) / np.sqrt(n_runs)

    # # Single point sampling PDAP
    # single_supports = []
    # single_objectives = []
    # all_times_single = []
    # for i in range(n_runs):
    #     logging.info(f"Computing single sampling solution {i+1}/{n_runs}")
    #     u_single, times_single, supports_single, objective_values_single, _, _ = (
    #         exp_rpdap.solve(
    #             tol=-1,
    #             sampling="single",
    #             mode="exact",
    #             log_results=False,
    #             optimum=optimum,
    #             max_time=60,
    #         )
    #     )
    #     logging.info("=" * 75)
    #     single_objectives.append(objective_values_single)
    #     single_supports.append(supports_single)
    #     all_times_single.append(times_single)
    # single_supports_mean = np.mean(bring_to_same_length(single_supports), axis=0)
    # single_supports_ste = np.std(
    #     bring_to_same_length(single_supports), axis=0
    # ) / np.sqrt(n_runs)

    # residuals_pdap = adapt_time(
    #     times_pdap,
    #     [obj - optimum for obj in objective_values_pdap],
    #     frame=10,
    #     resolution=resolution,
    # )
    # residuals_lpdap = adapt_time(
    #     times_lpdap,
    #     [obj - optimum for obj in objective_values_lpdap],
    #     frame=10,
    #     resolution=resolution,
    # )
    # residuals_nlgcg = adapt_time(
    #     times_nlgcg,
    #     [obj - optimum for obj in objective_values_nlgcg],
    #     frame=10,
    #     resolution=resolution,
    # )
    # rpdap_residuals = []
    # for times, obj in zip(all_times_rpdap, rpdap_objectives):
    #     rpdap_residuals.append(
    #         adapt_time(times, obj - optimum, frame=10, resolution=resolution)
    #     )
    # rpdap_residuals_mean = np.mean(bring_to_same_length(rpdap_residuals), axis=0)
    # rpdap_residuals_ste = np.std(
    #     bring_to_same_length(rpdap_residuals), axis=0
    # ) / np.sqrt(
    #     n_runs
    # )  # standard error
    # rlpdap_residuals = []
    # for times, obj in zip(all_times_rlpdap, rlpdap_objectives):
    #     rlpdap_residuals.append(
    #         adapt_time(times, obj - optimum, frame=10, resolution=resolution)
    #     )
    # rlpdap_residuals_mean = np.mean(bring_to_same_length(rlpdap_residuals), axis=0)
    # rlpdap_residuals_ste = np.std(
    #     bring_to_same_length(rlpdap_residuals), axis=0
    # ) / np.sqrt(
    #     n_runs
    # )  # standard error
    # rnlgcg_residuals = []
    # for times, obj in zip(all_times_rnlgcg, rnlgcg_objectives):
    #     rnlgcg_residuals.append(
    #         adapt_time(times, obj - optimum, frame=10, resolution=resolution)
    #     )
    # rnlgcg_residuals_mean = np.mean(bring_to_same_length(rnlgcg_residuals), axis=0)
    # rnlgcg_residuals_ste = np.std(
    #     bring_to_same_length(rnlgcg_residuals), axis=0
    # ) / np.sqrt(
    #     n_runs
    # )  # standard error
    # single_residuals = []
    # for times, obj in zip(all_times_single, single_objectives):
    #     single_residuals.append(
    #         adapt_time(times, obj - optimum, frame=60, resolution=resolution)
    #     )
    # single_residuals_mean = np.mean(bring_to_same_length(single_residuals), axis=0)
    # single_residuals_ste = np.std(
    #     bring_to_same_length(single_residuals), axis=0
    # ) / np.sqrt(
    #     n_runs
    # )  # standard error

    # logging.getLogger().setLevel(logging.WARNING)  # Supress logging

    # # Plot residuals
    # fig, ax = plt.subplots(figsize=(5, 5))
    # names = [
    #     "PDAP",
    #     "RPDAP",
    #     "Single sample PDAP",
    #     "LPDAP",
    #     "RLPDAP",
    #     "NLGCG",
    #     "RNLGCG",
    # ]
    # styles = ["-", ":", (0, (3, 1, 1, 1)), "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    # colors = ["red", "red", "orange", "green", "green", "blue", "blue"]
    # for array, name, style, color in zip(
    #     [
    #         residuals_pdap,
    #         rpdap_residuals_mean,
    #         single_residuals_mean,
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
    #                 rpdap_residuals_mean - rpdap_residuals_ste,
    #                 1e-13,
    #             ),
    #             rpdap_residuals_mean[::-1] + rpdap_residuals_ste[::-1],
    #         )
    #     ),
    #     "red",
    #     alpha=0.3,
    # )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(single_residuals_mean)) * resolution,
    #             np.arange(len(single_residuals_mean))[::-1] * resolution,
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             np.maximum(
    #                 single_residuals_mean - single_residuals_ste,
    #                 1e-13,
    #             ),
    #             single_residuals_mean[::-1] + single_residuals_ste[::-1],
    #         )
    #     ),
    #     "orange",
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
    #                 rlpdap_residuals_mean - rlpdap_residuals_ste,
    #                 1e-13,
    #             ),
    #             rlpdap_residuals_mean[::-1] + rlpdap_residuals_ste[::-1],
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
    #                 rnlgcg_residuals_mean - rnlgcg_residuals_ste,
    #                 1e-13,
    #             ),
    #             rnlgcg_residuals_mean[::-1] + rnlgcg_residuals_ste[::-1],
    #         )
    #     ),
    #     "blue",
    #     alpha=0.3,
    # )
    # plt.ylabel("Objective residual")
    # plt.xlabel("Time (s)")
    # plt.ylim(1e-10, 100)
    # # plt.xlim(0, 7.5)
    # ax.legend()
    # plt.savefig(results_dir / "residuals.png", bbox_inches="tight")
    # plt.close()

    # # Plot supports
    # fig, ax = plt.subplots(figsize=(5, 5))
    # names = [
    #     "PDAP",
    #     "RPDAP",
    #     "Single sample PDAP",
    #     "LPDAP",
    #     "RLPDAP",
    #     "NLGCG",
    #     "RNLGCG",
    # ]
    # styles = ["-", ":", (0, (3, 1, 1, 1)), "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    # colors = ["red", "red", "orange", "green", "green", "blue", "blue"]
    # for array, name, style, color in zip(
    #     [
    #         supports_pdap,
    #         rpdap_supports_mean,
    #         single_supports_mean,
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
    #             rpdap_supports_mean - rpdap_supports_ste,
    #             rpdap_supports_mean[::-1] + rpdap_supports_ste[::-1],
    #         )
    #     ),
    #     "red",
    #     alpha=0.3,
    # )
    # ax.fill(
    #     np.hstack(
    #         (
    #             np.arange(len(single_supports_mean)),
    #             np.arange(len(single_supports_mean))[::-1],
    #         )
    #     ),
    #     np.hstack(
    #         (
    #             single_supports_mean - single_supports_ste,
    #             single_supports_mean[::-1] + single_supports_ste[::-1],
    #         )
    #     ),
    #     "orange",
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
    #             rlpdap_supports_mean - rlpdap_supports_ste,
    #             rlpdap_supports_mean[::-1] + rlpdap_supports_ste[::-1],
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
    #             rnlgcg_supports_mean - rnlgcg_supports_ste,
    #             rnlgcg_supports_mean[::-1] + rnlgcg_supports_ste[::-1],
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
    # names = ["True signal", "Predicted signal"]
    # styles = ["-", "--"]
    # for signal, name, style in zip(
    #     [target, u_rpdap.duality_pairing(kernel)], names, styles
    # ):
    #     plt.plot(np.arange(len(signal)) / len(signal), signal, style, label=name)
    # plt.xlabel("Time")
    # ax.legend()
    # plt.savefig(results_dir / "solution.png", bbox_inches="tight")
    # plt.close()

    # Plot dual variable
    u_int = us_pdap[7]
    u_fin = us_pdap[-1]
    a = np.arange(Omega[0][0], Omega[0][1], 0.005)
    for u, name in zip([u_int, u_fin], ["intermediate_dual_variable.png", "final_dual_variable.png"]):
        p_u = p(u)
        vals = np.abs(p_u(a))
        plt.plot(a, vals)
        plt.xlim(0, 20)
        plt.savefig(results_dir / name, bbox_inches="tight")
        plt.close()

    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
