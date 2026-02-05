import numpy as np
import os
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

results_dir = Path("results/source_identification")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

Omega = np.array([[0, 1], [0, 1]])
alpha = 1e-1
observation_resolution = 4
std_factor = 0.1
true_sources = np.array([[0.28, 0.71], [0.51, 0.27], [0.71, 0.53]])
true_weights = np.array([1, -0.7, 0.8])

observations = (
    np.array(
        np.meshgrid(
            *(
                np.linspace(bound[0], bound[1], observation_resolution + 2)
                for bound in Omega
            )
        )
    )
    .reshape(len(Omega), -1)
    .T
)
observations = np.array(
    [obs for obs in observations if all(obs != 0) and all(obs != 1)]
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
        global_search_resolution=10,
        newton_tolerance=1,
    )
    exp.newton_tolerance = (Omega[0][1] - Omega[0][0]) / exp.global_search_resolution

    resolution = 0.02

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
        frame=5,
        resolution=resolution,
    )
    residuals_lpdap = adapt_time(
        times_lpdap,
        [obj - optimum for obj in objective_values_lpdap],
        frame=5,
        resolution=resolution,
    )
    spdap_residuals = []
    for times, obj in zip(all_times_spdap, spdap_objectives):
        spdap_residuals.append(
            adapt_time(times, obj - optimum, frame=5, resolution=resolution)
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
            adapt_time(times, obj - optimum, frame=5, resolution=resolution)
        )
    slpdap_residuals_mean = np.mean(bring_to_same_length(slpdap_residuals), axis=0)
    slpdap_residuals_ste = np.std(
        bring_to_same_length(slpdap_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error

    # Plot residuals
    logging.getLogger().setLevel(logging.WARNING)  # Supress logging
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
    plt.ylim(1e-10, 100)
    plt.xlim(0, 1.2)
    ax.legend()
    plt.savefig(results_dir / "residuals.png")
    plt.close()
    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
