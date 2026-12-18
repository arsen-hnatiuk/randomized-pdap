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

objective_offset = 1
omega_dim = 1
Omega = np.array([[-15, 25]])
alpha = 1e-2
true_sources = np.array([[-8], [4], [12], [16], [22]])
true_weights = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
R = 1.5
kernel_variance = 2
reproducing_variance = 1
optimum = 0.984158882887278
convergence_tolerance = 2e-13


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

# generate target, inspired by https://forge.inrae.fr/njouvin/particle_blasso/-/blob/main/particle_blasso/data/_gaussian_mixture.py?ref_type=heads
rng = np.random.default_rng(64)
peak_distribution = rng.multinomial(400, true_weights / np.sum(true_weights))
sample = []
for i, peak_number in enumerate(peak_distribution):
    local_sample = rng.multivariate_normal(
        mean=true_sources[i],
        cov=kernel_variance * np.eye(true_sources.shape[1]),
        size=peak_number,
    )
    sample += list(local_sample)
X = np.array(sample)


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
            arr = list(arr) + [last_val] * (max_length - len(arr))
        new_arrays.append(arr)
    return np.array(new_arrays)


def experiment(n_runs=10):
    exp_rpdap = RPDAP(
        alpha=alpha,
        Omega=Omega,
        j=J,
        g=g,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        global_search_resolution=6,
        sampling_probability=1 - 1e-6,
        sample_size=200,
        X=X,
        reproducing_kernel=reproducing_kernel,
        objective_offset=objective_offset,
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
        global_search_resolution=6,
        sampling_probability=1 - 1e-16,
        sample_size=200,
        X=X,
        reproducing_kernel=reproducing_kernel,
        objective_offset=objective_offset,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
        R=R,
    )
    exp_rpdap.newton_tolerance = 0.5*(
        Omega[0][1] - Omega[0][0]
    ) / (exp_rpdap.global_search_resolution+1)
    exp_rnlgcg.newton_tolerance = 0.5*(
        Omega[0][1] - Omega[0][0]
    ) / (exp_rnlgcg.global_search_resolution+1)

    resolution = 0.01

    # PDAP
    logging.info(f"Computing PDAP solution")
    u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, us_pdap = exp_rpdap.solve(
        tol=convergence_tolerance,
        sampling="deterministic",
        mode="exact",
        log_results=False,
        optimum=optimum,
        max_time=1,
    )
    logging.info("=" * 75)

    # LPDAP
    logging.info(f"Computing LPDAP solution")
    u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
        exp_rpdap.solve(
            tol=convergence_tolerance,
            sampling="deterministic",
            mode="lazy",
            log_results=False,
            optimum=optimum,
            max_time=1,
        )
    )
    logging.info("=" * 75)

    # NLGCG
    logging.info(f"Computing NLGCG solution")
    u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
        exp_rnlgcg.solve(
            tol=convergence_tolerance,
            sampling="deterministic",
            mode="lazy",
            log_results=False,
            optimum=optimum,
            max_time=1,
        )
    )
    logging.info("=" * 75)

    # RPDAP
    rpdap_supports = []
    rpdap_objectives = []
    all_times_rpdap = []
    for i in range(n_runs):
        logging.info(f"Computing RPDAP solution {i+1}/{n_runs}")
        u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = (
            exp_rpdap.solve(
                tol=convergence_tolerance,
                sampling="stochastic",
                mode="exact",
                log_results=False,
                optimum=optimum,
                max_time=1,
            )
        )
        logging.info("=" * 75)
        rpdap_objectives.append(objective_values_rpdap)
        rpdap_supports.append(supports_rpdap)
        all_times_rpdap.append(times_rpdap)
    rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
        n_runs
    )

    # RLPDAP
    exp_rpdap.sampling_probability = 1 - 1e-16
    rlpdap_supports = []
    rlpdap_objectives = []
    all_times_rlpdap = []
    for i in range(n_runs):
        logging.info(f"Computing RLPDAP solution {i+1}/{n_runs}")
        u_rlpdap, times_rlpdap, supports_rlpdap, objective_values_rlpdap, _, _ = (
            exp_rpdap.solve(
                tol=convergence_tolerance,
                sampling="stochastic",
                mode="lazy",
                log_results=False,
                optimum=optimum,
                max_time=1,
            )
        )
        logging.info("=" * 75)
        rlpdap_objectives.append(objective_values_rlpdap)
        rlpdap_supports.append(supports_rlpdap)
        all_times_rlpdap.append(times_rlpdap)
    rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    rlpdap_supports_ste = np.std(
        bring_to_same_length(rlpdap_supports), axis=0
    ) / np.sqrt(n_runs)

    # RNLGCG
    rnlgcg_supports = []
    rnlgcg_objectives = []
    all_times_rnlgcg = []
    for i in range(n_runs):
        logging.info(f"Computing RNLGCG solution {i+1}/{n_runs}")
        u_rnlgcg, times_rnlgcg, supports_rnlgcg, objective_values_rnlgcg, _, _ = (
            exp_rnlgcg.solve(
                tol=convergence_tolerance,
                sampling="stochastic",
                mode="lazy",
                log_results=False,
                optimum=optimum,
                max_time=1,
            )
        )
        logging.info("=" * 75)
        rnlgcg_objectives.append(objective_values_rnlgcg)
        rnlgcg_supports.append(supports_rnlgcg)
        all_times_rnlgcg.append(times_rnlgcg)
    rnlgcg_supports_mean = np.mean(bring_to_same_length(rnlgcg_supports), axis=0)
    rnlgcg_supports_ste = np.std(
        bring_to_same_length(rnlgcg_supports), axis=0
    ) / np.sqrt(n_runs)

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
        n_runs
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
        n_runs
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
        n_runs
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
                    rpdap_residuals_mean - rpdap_residuals_ste,
                    1e-13,
                ),
                rpdap_residuals_mean[::-1] + rpdap_residuals_ste[::-1],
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
                    rlpdap_residuals_mean - rlpdap_residuals_ste,
                    1e-13,
                ),
                rlpdap_residuals_mean[::-1] + rlpdap_residuals_ste[::-1],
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
                    rnlgcg_residuals_mean - rnlgcg_residuals_ste,
                    1e-13,
                ),
                rnlgcg_residuals_mean[::-1] + rnlgcg_residuals_ste[::-1],
            )
        ),
        "blue",
        alpha=0.3,
    )
    plt.ylabel("Objective residual")
    plt.xlabel("Time (s)")
    plt.ylim(1e-10, 2e-2)
    # plt.xlim(0, 0.5)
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
                rpdap_supports_mean - rpdap_supports_ste,
                rpdap_supports_mean[::-1] + rpdap_supports_ste[::-1],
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
                rlpdap_supports_mean - rlpdap_supports_ste,
                rlpdap_supports_mean[::-1] + rlpdap_supports_ste[::-1],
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
                rnlgcg_supports_mean - rnlgcg_supports_ste,
                rnlgcg_supports_mean[::-1] + rnlgcg_supports_ste[::-1],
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
    a = np.linspace(Omega[0][0], Omega[0][1], 1000).reshape(-1, omega_dim)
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
                for src, wgh in zip(u_rpdap.support, u_rpdap.coefficients)
            ]
        ),
        axis=0,
    )
    names = ["True distribution", "Predicted distribution"]
    styles = ["-", "--"]
    for signal, name, style in zip([true_vals, pred_vals], names, styles):
        plt.plot(a, signal, style, label=name)
    # plt.xlabel("Time")
    ax.legend()
    plt.savefig(results_dir / "solution.png", bbox_inches="tight")
    plt.close()

    # Plot dual variable
    u_int = us_pdap[4]
    u_fin = us_pdap[-1]
    a = np.arange(Omega[0][0], Omega[0][1], 0.005).reshape(-1,1)
    for u, name in zip([u_int, u_fin], ["intermediate_dual_variable.png", "final_dual_variable.png"]):
        p_u = p(u)
        vals = np.abs(p_u(a))
        plt.plot(a, vals)
        plt.savefig(results_dir / name, bbox_inches="tight")
        plt.close()

    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
