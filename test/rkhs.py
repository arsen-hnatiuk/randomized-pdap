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
from spdap import SPDAP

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


def p(u):
    support = u.support.flatten()
    coefs = u.coefficients

    def inner(x):
        x = x.flatten()
        diff_support = np.subtract.outer(x, support)
        diff_X = np.subtract.outer(x, X)
        target_part = np.sum(k_tilde(diff_X), axis=1) / len(X)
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


def j(u: Measure) -> float:
    support = u.support.flatten()
    weights = u.coefficients
    diff_support = np.subtract.outer(support, support)
    matrix_part = 0.5 * weights.T @ k_tilde_sigma(diff_support) @ weights
    diff_X = np.subtract.outer(X, support)
    target_part = np.sum(k_tilde(diff_X) @ weights) / len(X)
    reg_part = alpha * np.linalg.norm(weights, ord=1)
    return matrix_part - target_part + reg_part + 1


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
    exp = SPDAP(
        alpha=alpha,
        Omega=Omega,
        j=j,
        g=g,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        global_search_resolution=8000,
        newton_tolerance=1,
        X=X,
        reproducing_kernel=reproducing_kernel,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
    )
    exp.newton_tolerance = (Omega[0][1] - Omega[0][0]) / exp.global_search_resolution

    resolution = 1

    # PDAP
    logging.info(f"Computing PDAP solution")
    u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, _ = exp.solve(
        tol=1e-12, sampling="deterministic", mode="exact", log_results=False
    )

    # LPDAP
    logging.info(f"Computing LPDAP solution")
    u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = exp.solve(
        tol=1e-12, sampling="deterministic", mode="lazy", log_results=False
    )

    # SPDAP
    spdap_supports = []
    spdap_objectives = []
    all_times_spdap = []
    for i in range(10):
        logging.info(f"Computing SPDAP solution {i+1}/10")
        u_spdap, times_spdap, supports_spdap, objective_values_spdap, _, _ = exp.solve(
            tol=1e-12, sampling="stochastic", mode="exact", log_results=False
        )
        spdap_objectives.append(objective_values_spdap)
        spdap_supports.append(supports_spdap)
        all_times_spdap.append(times_spdap)
    spdap_supports_mean = np.mean(bring_to_same_length(spdap_supports), axis=0)
    spdap_supports_std = np.std(bring_to_same_length(spdap_supports), axis=0)

    # SLPDAP
    slpdap_supports = []
    slpdap_objectives = []
    all_times_slpdap = []
    for i in range(10):
        logging.info(f"Computing SLPDAP solution {i+1}/10")
        u_slpdap, times_slpdap, supports_slpdap, objective_values_slpdap, _, _ = (
            exp.solve(tol=1e-12, sampling="stochastic", mode="lazy", log_results=False)
        )
        slpdap_objectives.append(objective_values_slpdap)
        slpdap_supports.append(supports_slpdap)
        all_times_slpdap.append(times_slpdap)
    slpdap_supports_mean = np.mean(bring_to_same_length(slpdap_supports), axis=0)
    slpdap_supports_std = np.std(bring_to_same_length(slpdap_supports), axis=0)

    optimum = (
        min(
            [
                objective_values_pdap[-1],
                objective_values_lpdap[-1],
                min([obj[-1] for obj in spdap_objectives]),
                min([obj[-1] for obj in slpdap_objectives]),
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
    spdap_residuals = []
    for times, obj in zip(all_times_spdap, spdap_objectives):
        spdap_residuals.append(
            adapt_time(times, obj - optimum, frame=100, resolution=resolution)
        )
    spdap_residuals_mean = np.mean(bring_to_same_length(spdap_residuals), axis=0)
    spdap_residuals_ste = np.std(
        bring_to_same_length(spdap_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error
    slpdap_residuals = []
    for times, obj in zip(all_times_slpdap, slpdap_objectives):
        slpdap_residuals.append(
            adapt_time(times, obj - optimum, frame=100, resolution=resolution)
        )
    slpdap_residuals_mean = np.mean(bring_to_same_length(slpdap_residuals), axis=0)
    slpdap_residuals_ste = np.std(
        bring_to_same_length(slpdap_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error

    # Plot residuals
    logging.getLogger().setLevel(logging.WARNING)  # Reinstate logging
    fig, ax = plt.subplots(figsize=(15, 5))
    names = ["PDAP", "LPDAP", "SPDAP", "SLPDAP"]
    styles = ["-", "-.", "--", ":"]
    for array, name, style in zip(
        [residuals_pdap, residuals_lpdap, spdap_residuals_mean, slpdap_residuals_mean],
        names,
        styles,
    ):
        ax.semilogy(np.arange(len(array)) * resolution, array, style, label=name)
    ax.fill(
        np.hstack(
            (
                np.arange(len(slpdap_residuals_mean)) * resolution,
                np.arange(len(slpdap_residuals_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(slpdap_residuals_mean) - np.array(slpdap_residuals_ste),
                    1e-13,
                ),
                np.array(slpdap_residuals_mean)[::-1]
                + np.array(slpdap_residuals_ste)[::-1],
            )
        ),
        "red",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(spdap_residuals_mean)) * resolution,
                np.arange(len(spdap_residuals_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(spdap_residuals_mean) - np.array(spdap_residuals_ste),
                    1e-13,
                ),
                np.array(spdap_residuals_mean)[::-1]
                + np.array(spdap_residuals_ste)[::-1],
            )
        ),
        "green",
        alpha=0.3,
    )
    plt.ylabel("Objective residual")
    plt.xlabel("Time (s)")
    plt.ylim(1e-10, 1e-1)
    plt.xlim(0, 42)
    ax.legend()
    plt.savefig(results_dir / "residuals.png")
    plt.close()
    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
