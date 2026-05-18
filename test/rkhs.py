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

Omega = np.array([[-15, 25]])
alpha = 1e-2
true_sources = np.array([[-8], [4], [12], [16], [22]])
true_weights = np.array([0.1, 0.2, 0.4, 0.2, 0.1])


def abstract_gaussian(mean: float, variance: float):
    constant = 1 / (np.sqrt(2 * np.pi * variance))
    return lambda x: constant * np.exp((-0.5 * (x - mean) ** 2) / variance)


def abstract_gaussian_grad(mean: float, variance: float):
    first_order = abstract_gaussian(mean, variance)
    return lambda x: -(x - mean) * first_order(x) / variance


def abstract_gaussian_hess(mean: float, variance: float):
    first_order = abstract_gaussian(mean, variance)
    return lambda x: (((x - mean) / variance) ** 2 - 1 / variance) * first_order(x)


kernel_variance = 2
reproducing_variance = 1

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

# generate target, inspired by https://forge.inrae.fr/njouvin/particle_blasso/-/blob/main/particle_blasso/data/_gaussian_mixture.py?ref_type=heads
rng = np.random.default_rng(64)
peak_distribution = rng.multinomial(400, true_weights / np.sum(true_weights))
sample = []
for i, peak_number in enumerate(peak_distribution):
    local_sample = rng.normal(
        loc=true_sources[i], scale=np.sqrt(kernel_variance), size=peak_number
    )
    sample += list(local_sample)
X = np.array(sample)


def diff_matrix(fct: Callable, a: np.ndarray):
    return fct(np.subtract.outer(a, a))


def diff_matrix_gradient(grad_fct: Callable, a: np.ndarray):
    # gradient wrt a of a len(a)xlen(a) difference matrix fct(np.subtract.outer(a, a))
    to_return = np.zeros((len(a), len(a), len(a)))
    grad_values = diff_matrix(grad_fct, a)
    for i in range(len(a)):
        for j in range(len(a)):
            local_grad = np.zeros(len(a))
            if i == j:
                local_grad[i] = grad_values[i, i]
            elif i < j:
                local_grad[i] = grad_values[i, j]
                local_grad[j] = -grad_values[i, j]
            else:
                local_grad[i] = -grad_values[i, j]
                local_grad[j] = grad_values[i, j]
            to_return[i, j] = local_grad
    return to_return


def diff_matrix_hessian(hess_fct: Callable, a: np.ndarray):
    # Hessian wrt a of a len(a)xlen(a) difference matrix fct(np.subtract.outer(a))
    to_return = np.zeros((len(a), len(a), len(a), len(a)))
    hess_values = diff_matrix(hess_fct, a)
    for i in range(len(a)):
        for j in range(len(a)):
            local_hess = np.zeros((len(a), len(a)))
            if i == j:
                local_hess[i, i] = hess_values[i, i]
            else:
                local_hess[i, i] = hess_values[i, j]
                local_hess[j, j] = hess_values[i, j]
                local_hess[i, j] = -hess_values[i, j]
                local_hess[j, i] = -hess_values[i, j]
            to_return[i, j] = local_hess
    return to_return


def t_vector(fct: Callable, a: np.ndarray):
    return np.sum(fct(np.subtract.outer(X, a)), axis=0) / len(X)


def t_vector_gradient(grad_fct: Callable, a: np.ndarray):
    # gradient wrt a of t_vector
    to_return = np.zeros((len(a), len(a)))
    grad_values = t_vector(grad_fct, a)
    for i in range(len(a)):
        local_grad = np.zeros(len(a))
        local_grad[i] = -grad_values[i]
        to_return[i] = local_grad
    return to_return


def t_vector_hessian(hess_fct: Callable, a: np.ndarray):
    # Hessian wrt a of t_vector
    to_return = np.zeros((len(a), len(a), len(a)))
    hess_values = t_vector(hess_fct, a)
    for i in range(len(a)):
        local_hess = np.zeros((len(a), len(a)))
        local_hess[i, i] = hess_values[i]
        to_return[i] = local_hess
    return to_return


def p(u):
    support = u.support.flatten()
    coefs = u.coefficients

    def inner(x):
        x = x.flatten()
        diff_support = np.subtract.outer(x, support)
        # diff_X = np.subtract.outer(x, X)
        target_part = t_vector(k_tilde, x)  #  np.sum(k_tilde(diff_X), axis=1) / len(X)
        phi_part = k_tilde_sigma(diff_support) @ coefs
        return -phi_part + target_part

    return inner


def grad_p(u):
    support = u.support.flatten()
    coefs = u.coefficients

    def inner(x):
        x = x.flatten()
        diff_support = np.subtract.outer(x, support)
        diff_X = np.subtract.outer(x, X)
        target_part = np.sum(grad_k_tilde(diff_X), axis=1) / len(X)
        phi_part = grad_k_tilde_sigma(diff_support) @ coefs
        return (phi_part + target_part).reshape(-1, 1)

    return inner


def hess_p(u):
    support = u.support.flatten()
    coefs = u.coefficients

    def inner(x):
        x = x.flatten()
        diff_support = np.subtract.outer(x, support)
        diff_X = np.subtract.outer(x, X)
        target_part = np.sum(hess_k_tilde(diff_X), axis=1) / len(X)
        phi_part = hess_k_tilde_sigma(diff_support) @ coefs
        return (phi_part + target_part).reshape(-1, 1, 1)

    return inner


def J(u: Measure) -> float:
    support = u.support.flatten()
    weights = u.coefficients
    matrix_part = 0.5 * weights.T @ diff_matrix(k_tilde_sigma, support) @ weights
    target_part = t_vector(k_tilde, support) @ weights
    reg_part = alpha * np.linalg.norm(weights, ord=1)
    return matrix_part - target_part + reg_part + 1


def j_N(weights: np.ndarray, support: np.ndarray) -> float:
    support = support.flatten()
    matrix_part = 0.5 * weights.T @ diff_matrix(k_tilde_sigma, support) @ weights
    target_part = t_vector(k_tilde, support) @ weights
    reg_part = alpha * np.linalg.norm(weights, ord=1)
    return matrix_part - target_part + reg_part + 1


# def grad_j_N(coefs, positions):
#     support = positions.flatten()
#     nabla_u = (
#         diff_matrix(k_tilde_sigma, support) @ coefs
#         - t_vector(k_tilde, support)
#         + alpha * np.sign(coefs)
#     )
#     nabla_x = (
#         coefs
#         @ np.tensordot(
#             diff_matrix_gradient(grad_k_tilde_sigma, support), coefs, axes=([1], [0])
#         )
#         - t_vector_gradient(grad_k_tilde, support).T @ coefs
#     )
#     return np.append(nabla_x.flatten(), nabla_u, axis=0).flatten()


# def grad_j_N(coefs, positions):
#     u = Measure(support=positions, coefficients=coefs)
#     p_u = p(u)
#     grad_p_u = grad_p(u)
#     grad_p_vals = grad_p_u(positions)
#     nabla_x = -np.concatenate([c * g for c, g in zip(coefs, grad_p_vals)])
#     nabla_u = -p_u(positions) + alpha * np.sign(coefs)
#     return np.append(nabla_x.flatten(), nabla_u, axis=0).flatten()


def grad_j_N(coefs, positions):
    positions = positions.flatten()
    diff = positions[:, None] - positions[None, :]
    diff_vals = k_tilde_sigma(diff)
    grad_diff_vals = grad_k_tilde_sigma(diff)
    nabla_x = coefs * (grad_diff_vals @ coefs) + coefs * t_vector(
        grad_k_tilde, positions
    )
    nabla_u = diff_vals @ coefs - t_vector(k_tilde, positions) + alpha * np.sign(coefs)
    return np.concatenate([nabla_x, nabla_u])


# def grad_j_N(coefs, positions):
#     support = positions.flatten()
#     nabla_x = np.zeros(len(positions))
#     for i in range(len(positions)):
#         nabla_x[i] = 0.5 * np.sum(
#             [
#                 coefs[i] * coefs[j] * grad_k_tilde_sigma(support[i] - support[j])
#                 for j in range(len(coefs))
#             ]
#         )


# def hess_f_N(coefs, positions):
#     support = positions.flatten()
#     nabla_x_u = (
#         2
#         * np.tensordot(
#             diff_matrix_gradient(grad_k_tilde_sigma, support), coefs, axes=([1], [0])
#         )
#         - t_vector_gradient(grad_k_tilde, support).T
#     )
#     nabla_u_u = diff_matrix(k_tilde_sigma, support)
#     nabla_x_x = 2 * np.tensordot(
#         np.tensordot(
#             diff_matrix_hessian(hess_k_tilde_sigma, support), coefs, axes=([1], [0])
#         ),
#         coefs,
#         axes=([0], [0]),
#     ) - np.tensordot(t_vector_hessian(hess_k_tilde, support), coefs, axes=([0], [0]))
#     matrix_dimension = len(positions) * Omega.shape[0] + len(coefs)
#     hesse_matrix = np.zeros((matrix_dimension, matrix_dimension))
#     hesse_matrix[: len(positions), : len(positions)] = nabla_x_x
#     hesse_matrix[len(positions) :, : len(positions)] = nabla_x_u.T
#     hesse_matrix[: len(positions), len(positions) :] = nabla_x_u
#     hesse_matrix[len(positions) :, len(positions) :] = nabla_u_u
#     return hesse_matrix


# def hess_f_N(coefs, positions):
#     u = Measure(support=positions, coefficients=coefs)
#     grad_p_u = grad_p(u)
#     grad_p_vals = grad_p_u(positions)
#     hess_p_u = hess_p(u)
#     hess_p_vals = hess_p_u(positions)
#     nabla_x_x = np.zeros((len(coefs), len(coefs)))
#     for i in range(len(coefs)):
#         for j in range(len(coefs)):
#             nabla_x_x[i, j] = (
#                 -coefs[i]
#                 * coefs[j]
#                 * hess_k_tilde_sigma(positions.flatten()[i] - positions.flatten()[j])
#             )
#     # # nabla_x_x = np.tensordot(
#     # #     np.tensordot(
#     # #         diff_matrix_hessian(hess_k_tilde_sigma, positions.flatten()),
#     # #         coefs,
#     # #         axes=([1], [0]),
#     # #     ),
#     # #     coefs,
#     # #     axes=([0], [0]),
#     # # )
#     nabla_x_x_diagonal = -np.concatenate(
#         [c * h.flatten() for c, h in zip(coefs, hess_p_vals)]
#     )
#     nabla_x_x += np.multiply(np.eye(len(nabla_x_x_diagonal)), nabla_x_x_diagonal)
#     nabla_x_u = np.zeros((len(coefs), len(coefs)))
#     for i in range(len(coefs)):
#         for j in range(len(coefs)):
#             if j == i:
#                 extra = -grad_p_vals[i]
#             else:
#                 extra = 0
#             nabla_x_u[i, j] = (
#                 coefs[i]
#                 * grad_k_tilde_sigma(positions.flatten()[i] - positions.flatten()[j])
#                 + extra
#             )
#     nabla_u_u = diff_matrix(k_tilde_sigma, positions.flatten())
#     matrix_dimension = len(positions) * Omega.shape[0] + len(coefs)
#     hesse_matrix = np.zeros((matrix_dimension, matrix_dimension))
#     hesse_matrix[: len(positions), : len(positions)] = nabla_x_x
#     hesse_matrix[len(positions) :, : len(positions)] = nabla_x_u.T
#     hesse_matrix[: len(positions), len(positions) :] = nabla_x_u
#     hesse_matrix[len(positions) :, len(positions) :] = nabla_u_u
#     return hesse_matrix


def hess_f_N(coefs, positions):
    positions = positions.flatten()
    n = len(positions)
    diff = positions[:, None] - positions[None, :]
    diff_vals = k_tilde_sigma(diff)
    grad_diff_vals = grad_k_tilde_sigma(diff)
    hess_diff_vals = hess_k_tilde_sigma(diff)

    nabla_xx = -np.outer(coefs, coefs) * hess_diff_vals
    diag_xx = coefs * (hess_diff_vals @ coefs) - coefs * t_vector(
        hess_k_tilde, positions
    )
    np.fill_diagonal(nabla_xx, diag_xx)
    nabla_uu = diff_vals.copy()
    nabla_xu = np.outer(coefs, np.ones(n)) * grad_diff_vals
    diag_extra = (grad_diff_vals @ coefs) + t_vector(grad_k_tilde, positions)
    nabla_xu[np.arange(n), np.arange(n)] += diag_extra
    nabla_ux = nabla_xu.T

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


def experiment():
    exp_rpdap = RPDAP(
        alpha=alpha,
        Omega=Omega,
        j=J,
        g=g,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        global_search_resolution=8000,
        X=X,
        reproducing_kernel=reproducing_kernel,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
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
        global_search_resolution=8000,
        X=X,
        reproducing_kernel=reproducing_kernel,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
        R=0.1,
    )
    exp_rpdap.newton_tolerance = (
        Omega[0][1] - Omega[0][0]
    ) / exp_rpdap.global_search_resolution
    exp_rnlgcg.newton_tolerance = (
        Omega[0][1] - Omega[0][0]
    ) / exp_rnlgcg.global_search_resolution

    resolution = 0.5

    # # PDAP
    # logging.info(f"Computing PDAP solution")
    # u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, _ = exp_rpdap.solve(
    #     tol=1e-12, sampling="deterministic", mode="exact", log_results=False
    # )

    # # LPDAP
    # logging.info(f"Computing LPDAP solution")
    # u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
    #     exp_rpdap.solve(
    #         tol=1e-12, sampling="deterministic", mode="lazy", log_results=False
    #     )
    # )

    # NLGCG
    logging.info(f"Computing NLGCG solution")
    u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
        exp_rnlgcg.solve(
            tol=1e-12, sampling="deterministic", mode="lazy", log_results=True
        )
    )
    positions = u_nlgcg.support
    coefs = u_nlgcg.coefficients
    grad_p_u = grad_p(u_nlgcg)
    grad_p_vals = grad_p_u(positions)
    hess_p_u = hess_p(u_nlgcg)
    hess_p_vals = hess_p_u(positions)
    nabla_x_x = np.zeros((len(coefs), len(coefs)))
    for i in range(len(coefs)):
        for j in range(len(coefs)):
            nabla_x_x[i, j] = (
                -coefs[i]
                * coefs[j]
                * hess_k_tilde_sigma(positions.flatten()[i] - positions.flatten()[j])
            )
    nabla_x_x_diagonal = -np.concatenate(
        [c * h.flatten() for c, h in zip(coefs, hess_p_vals)]
    )
    nabla_x_x += np.multiply(np.eye(len(nabla_x_x_diagonal)), nabla_x_x_diagonal)
    nabla_x_u_1 = np.zeros((len(coefs), len(coefs)))
    nabla_x_u_2 = nabla_x_u_1.copy()
    for i in range(len(coefs)):
        for j in range(len(coefs)):
            if j == i:
                extra = -grad_p_vals[i]
            else:
                extra = 0
            nabla_x_u_1[i, j] = coefs[i] * grad_k_tilde_sigma(
                positions.flatten()[i] - positions.flatten()[j]
            )
            nabla_x_u_2[i, j] = extra
    nabla_x_u = nabla_x_u_1 + nabla_x_u_1
    nabla_u_u = diff_matrix(k_tilde_sigma, positions.flatten())
    e_xx = np.linalg.eigvals(nabla_x_x)
    logging.info(f"XX: {e_xx}")
    e_xu = np.linalg.eigvals(nabla_x_u)
    logging.info(f"XU: {e_xu}")
    e_uu = np.linalg.eigvals(nabla_u_u)
    logging.info(f"UU: {e_uu}")
    logging.info(f"kernel: {nabla_x_u_2}")
    logging.info(f"rest: {nabla_x_u_1}")
    # sup = u_nlgcg.support
    # logging.info(sup)
    # a = np.linspace(Omega[0][0], Omega[0][1], 10000)
    # grad_p_u = grad_p(u_nlgcg)
    # hess_p_u = hess_p(u_nlgcg)
    # logging.info(grad_p_u(sup))
    # logging.info(hess_p_u(sup))
    # vals = hess_p_u(a).flatten()
    # plt.plot(a, vals)
    # plt.show()

    # # RPDAP
    # rpdap_supports = []
    # rpdap_objectives = []
    # all_times_rpdap = []
    # for i in range(10):
    #     logging.info(f"Computing RPDAP solution {i+1}/10")
    #     u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = (
    #         exp_rpdap.solve(
    #             tol=1e-12, sampling="stochastic", mode="exact", log_results=False
    #         )
    #     )
    #     rpdap_objectives.append(objective_values_rpdap)
    #     rpdap_supports.append(supports_rpdap)
    #     all_times_rpdap.append(times_rpdap)
    # rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    # rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
    #     10
    # )

    # # RLPDAP
    # rlpdap_supports = []
    # rlpdap_objectives = []
    # all_times_rlpdap = []
    # for i in range(10):
    #     logging.info(f"Computing RLPDAP solution {i+1}/10")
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
    # rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    # rlpdap_supports_ste = np.std(
    #     bring_to_same_length(rlpdap_supports), axis=0
    # ) / np.sqrt(10)

    # # RNLGCG
    # rnlgcg_supports = []
    # rnlgcg_objectives = []
    # all_times_rnlgcg = []
    # for i in range(10):
    #     logging.info(f"Computing RNLGCG solution {i+1}/10")
    #     u_rnlgcg, times_rnlgcg, supports_rnlgcg, objective_values_rnlgcg, _, _ = (
    #         exp_rnlgcg.solve(
    #             tol=1e-12, sampling="stochastic", mode="lazy", log_results=False
    #         )
    #     )
    #     rnlgcg_objectives.append(objective_values_rnlgcg)
    #     rnlgcg_supports.append(supports_rnlgcg)
    #     all_times_rnlgcg.append(times_rnlgcg)
    # rnlgcg_supports_mean = np.mean(bring_to_same_length(rnlgcg_supports), axis=0)
    # rnlgcg_supports_ste = np.std(
    #     bring_to_same_length(rnlgcg_supports), axis=0
    # ) / np.sqrt(10)

    optimum = (
        min(
            [
                objective_values_pdap[-1],
                objective_values_lpdap[-1],
                objective_values_nlgcg[-1],
                min([obj[-1] for obj in rpdap_objectives]),
                min([obj[-1] for obj in rlpdap_objectives]),
                min([obj[-1] for obj in rnlgcg_objectives]),
            ]
        )
        - 1e-13
    )

    residuals_pdap = adapt_time(
        times_pdap,
        [obj - optimum for obj in objective_values_pdap],
        frame=100,
        resolution=resolution,
    )
    residuals_lpdap = adapt_time(
        times_lpdap,
        [obj - optimum for obj in objective_values_lpdap],
        frame=100,
        resolution=resolution,
    )
    residuals_nlgcg = adapt_time(
        times_nlgcg,
        [obj - optimum for obj in objective_values_nlgcg],
        frame=100,
        resolution=resolution,
    )
    rpdap_residuals = []
    for times, obj in zip(all_times_rpdap, rpdap_objectives):
        rpdap_residuals.append(
            adapt_time(times, obj - optimum, frame=100, resolution=resolution)
        )
    rpdap_residuals_mean = np.mean(bring_to_same_length(rpdap_residuals), axis=0)
    rpdap_residuals_ste = np.std(
        bring_to_same_length(rpdap_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error
    rlpdap_residuals = []
    for times, obj in zip(all_times_rlpdap, rlpdap_objectives):
        rlpdap_residuals.append(
            adapt_time(times, obj - optimum, frame=100, resolution=resolution)
        )
    rlpdap_residuals_mean = np.mean(bring_to_same_length(rlpdap_residuals), axis=0)
    rlpdap_residuals_ste = np.std(
        bring_to_same_length(rlpdap_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error
    rnlgcg_residuals = []
    for times, obj in zip(all_times_rnlgcg, rnlgcg_objectives):
        rnlgcg_residuals.append(
            adapt_time(times, obj - optimum, frame=100, resolution=resolution)
        )
    rnlgcg_residuals_mean = np.mean(bring_to_same_length(rnlgcg_residuals), axis=0)
    rnlgcg_residuals_ste = np.std(
        bring_to_same_length(rnlgcg_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error

    logging.getLogger().setLevel(logging.WARNING)  # Reinstate logging

    # Plot residuals
    fig, ax = plt.subplots(figsize=(5, 5))
    names = ["PDAP", "RPDAP", "LPDAP", "RLPDAP", "NLGCG", "RNLGCG"]
    styles = ["-", ":", "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    colors = ["red", "red", "green", "green", "blue", "blue"]
    for array, name, style, color in zip(
        [
            residuals_pdap,
            rpdap_residuals_mean,
            residuals_lpdap,
            rlpdap_residuals_mean,
            residuals_nlgcg,
            rnlgcg_residuals_mean,
        ],
        names,
        styles,
        colors,
    ):
        ax.semilogy(
            np.arange(len(array)) * resolution,
            array,
            linestyle=style,
            label=name,
            c=color,
        )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rpdap_residuals_mean)) * resolution,
                np.arange(len(rpdap_residuals_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(rpdap_residuals_mean) - np.array(rpdap_residuals_ste),
                    1e-13,
                ),
                np.array(rpdap_residuals_mean)[::-1]
                + np.array(rpdap_residuals_ste)[::-1],
            )
        ),
        "red",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rlpdap_residuals_mean)) * resolution,
                np.arange(len(rlpdap_residuals_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(rlpdap_residuals_mean) - np.array(rlpdap_residuals_ste),
                    1e-13,
                ),
                np.array(rlpdap_residuals_mean)[::-1]
                + np.array(rlpdap_residuals_ste)[::-1],
            )
        ),
        "green",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rnlgcg_residuals_mean)) * resolution,
                np.arange(len(rnlgcg_residuals_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(rnlgcg_residuals_mean) - np.array(rnlgcg_residuals_ste),
                    1e-13,
                ),
                np.array(rnlgcg_residuals_mean)[::-1]
                + np.array(rnlgcg_residuals_ste)[::-1],
            )
        ),
        "blue",
        alpha=0.3,
    )
    plt.ylabel("Objective residual")
    plt.xlabel("Time (s)")
    plt.ylim(1e-10, 1e-1)
    plt.xlim(0, 36)
    ax.legend()
    plt.savefig(results_dir / "residuals.png", bbox_inches="tight")
    plt.close()

    # Plot supports
    fig, ax = plt.subplots(figsize=(5, 5))
    names = ["PDAP", "RPDAP", "LPDAP", "RLPDAP", "NLGCG", "RNLGCG"]
    styles = ["-", ":", "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    colors = ["red", "red", "green", "green", "blue", "blue"]
    for array, name, style, color in zip(
        [
            supports_pdap,
            rpdap_supports_mean,
            supports_lpdap,
            rlpdap_supports_mean,
            supports_nlgcg,
            rnlgcg_supports_mean,
        ],
        names,
        styles,
        colors,
    ):
        ax.plot(np.arange(len(array)), array, linestyle=style, label=name, c=color)
    ax.fill(
        np.hstack(
            (
                np.arange(len(rpdap_supports_mean)),
                np.arange(len(rpdap_supports_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.array(rpdap_supports_mean) - np.array(rpdap_supports_ste),
                np.array(rpdap_supports_mean)[::-1]
                + np.array(rpdap_supports_ste)[::-1],
            )
        ),
        "red",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rlpdap_supports_mean)),
                np.arange(len(rlpdap_supports_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.array(rlpdap_supports_mean) - np.array(rlpdap_supports_ste),
                np.array(rlpdap_supports_mean)[::-1]
                + np.array(rlpdap_supports_ste)[::-1],
            )
        ),
        "green",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rnlgcg_supports_mean)),
                np.arange(len(rnlgcg_supports_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.array(rnlgcg_supports_mean) - np.array(rnlgcg_supports_ste),
                np.array(rnlgcg_supports_mean)[::-1]
                + np.array(rnlgcg_supports_ste)[::-1],
            )
        ),
        "blue",
        alpha=0.3,
    )
    plt.ylabel("Support points")
    plt.xlabel("Iterations")
    ax.legend()
    plt.savefig(results_dir / "supports.png", bbox_inches="tight")
    plt.close()

    # Plot solution
    fig, ax = plt.subplots(figsize=(5, 5))
    a = np.linspace(Omega[0][0], Omega[0][1], 1000)
    true_vals = np.sum(
        np.array(
            [
                wgh * abstract_gaussian(src, 2)(a)
                for src, wgh in zip(true_sources, true_weights)
            ]
        ),
        axis=0,
    )
    pred_vals = np.sum(
        np.array(
            [
                wgh * abstract_gaussian(src, 2)(a)
                for src, wgh in zip(u_rpdap.support.flatten(), u_rpdap.coefficients)
            ]
        ),
        axis=0,
    )
    names = ["True distribution", "Predicted distribution"]
    styles = ["-", "--"]
    for signal, name, style in zip([true_vals, pred_vals], names, styles):
        plt.plot(a, signal, style, label=name)
    plt.xlabel("Time")
    ax.legend()
    plt.savefig(results_dir / "solution.png", bbox_inches="tight")
    plt.close()

    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
