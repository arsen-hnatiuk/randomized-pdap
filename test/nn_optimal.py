import numpy as np
import sys
import logging
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

module_path = Path(__file__).resolve().parent.parent
if module_path not in sys.path:
    sys.path.append(str(module_path))
src_path = (module_path / "src").resolve()
if src_path not in sys.path:
    sys.path.append(str(src_path))
from rpdap import RPDAP

results_dir = Path("results/nn_optimal")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

alpha = 1e-4

# California housing
housing = fetch_california_housing()
scaler = MinMaxScaler()
X = housing.data
y = housing.target
X_train, X_test, target, target_test = train_test_split(
    X, y, train_size=128, random_state=42
)
data = scaler.fit_transform(X_train)
observations_bias = np.append(np.ones((data.shape[0], 1)), data, axis=1)
Omega = np.array([[-1, 1] for _ in range(observations_bias.shape[1])])

activation_power = 2.2
activation = lambda omega: np.power(np.maximum(omega, 0), activation_power)
activation_grad = lambda omega: activation_power * np.power(
    np.maximum(omega, 0), activation_power - 1
)
activation_hess = (
    lambda omega: activation_power
    * (activation_power - 1)
    * np.power(np.maximum(omega, 0), activation_power - 2)
)


def kernel(x):
    # input is a 2D array of shape (number of points, dimension of observation space +1)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    linear_operation = x @ (observations_bias.T)
    activated = activation(linear_operation)
    return activated  # shape (len(x), len(observations))


def grad_kernel(x):
    # input is a 2D array of shape (number of points, dimension of observation space +1)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    linear_operation = x @ (observations_bias.T)
    activated = activation_grad(linear_operation)  # shape=(len(x), len(observations))
    inner_derivative = np.repeat(
        np.expand_dims(observations_bias, axis=0), len(x), axis=0
    )  # shape=(len(x), len(observations), Omega.shape[0])
    chain_rule = np.multiply(
        activated.reshape((len(x), len(observations_bias), 1)), inner_derivative
    )
    return chain_rule  # shape (len(x), len(observations), Omega.shape[0])


def hess_kernel(x):
    # Input is 2D array of shape (number of points, dimension of observation space +1)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    linear_operation = x @ (observations_bias.T)
    activated = activation_hess(linear_operation)
    inner_second_derivative_raw = np.array(
        [np.outer(vect, vect) for vect in observations_bias]
    )  # shape (len(observations),Omega.shape[0],Omega.shape[0])
    inner_second_derivative = np.repeat(
        np.expand_dims(inner_second_derivative_raw, axis=0), len(x), axis=0
    )  # shape (len(x),len(observations),Omega.shape[0],Omega.shape[0])
    chain_rule = np.multiply(
        activated.reshape((len(x), len(observations_bias), 1, 1)),
        inner_second_derivative,
    )
    return (
        chain_rule  # shape (len(x), len(observations), Omega.shape[0], Omega.shape[0])
    )


g = lambda u: alpha * np.linalg.norm(u, ord=1)
f = lambda y: 0.5 * (np.linalg.norm(y - target) ** 2) / len(target)
grad_f = lambda x: (x - target) / len(target)
hess_f = lambda x: np.identity(len(x)) / len(target)
j = lambda u: f(u.duality_pairing(kernel)) + g(u.coefficients)


def p(u):
    Ku = u.duality_pairing(kernel)
    inner = grad_f(Ku)
    return lambda x: -kernel(x) @ inner


def grad_p(u):
    inner = grad_f(u.duality_pairing(kernel))
    return lambda x: -np.tensordot(grad_kernel(x), inner, axes=([1, 0]))


def grad_p_sphere(u):
    inner = grad_f(u.duality_pairing(kernel))

    def grad_p_x(x):
        unprojected = -np.tensordot(grad_kernel(x), inner, axes=([1, 0]))
        to_return = np.zeros(unprojected.shape)
        for i, (grad, position) in enumerate(zip(unprojected, x)):
            # Project onto the ball
            projection = np.eye(len(position)) - np.outer(position, position)
            to_return[i] = projection @ grad
        return to_return

    return grad_p_x


def hess_p_sphere(u):
    grad_u = grad_p(u)
    inner = grad_f(u.duality_pairing(kernel))

    def hess_p_x(x):
        grads = grad_u(x)
        unprojected = -np.tensordot(hess_kernel(x), inner, axes=([1, 0]))
        to_return = np.zeros(unprojected.shape)
        for i, (grad, hess, position) in enumerate(zip(grads, unprojected, x)):
            # P_x(hess-position.T*grad*I)P_x
            projection = np.eye(len(position)) - np.outer(position, position)
            identity_factor = position @ grad
            to_return[i] = (
                projection
                @ (hess - identity_factor * np.eye(len(position)))
                @ projection
            )
        return to_return

    return hess_p_x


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
    exp = RPDAP(
        alpha=alpha,
        Omega=Omega,
        Omega_type="sphere",
        target=target,
        kernel=kernel,
        j=j,
        g=g,
        f=f,
        grad_f=grad_f,
        hess_f=hess_f,
        p=p,
        grad_p=grad_p_sphere,
        hess_p=hess_p_sphere,
        global_search_resolution=2,
        newton_tolerance=0.75,
        simple_batch=15000,
        grad_batch=2500,
    )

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

    # RPDAP
    rpdap_supports = []
    rpdap_objectives = []
    all_times_rpdap = []
    for i in range(10):
        logging.info(f"Computing RPDAP solution {i+1}/10")
        u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = exp.solve(
            tol=1e-12, sampling="stochastic", mode="exact", log_results=False
        )
        rpdap_objectives.append(objective_values_rpdap)
        rpdap_supports.append(supports_rpdap)
        all_times_rpdap.append(times_rpdap)
    rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
        10
    )

    # RLPDAP
    exp.sampling_probability = 1 - 1e-16
    rlpdap_supports = []
    rlpdap_objectives = []
    all_times_rlpdap = []
    for i in range(10):
        logging.info(f"Computing RLPDAP solution {i+1}/10")
        u_rlpdap, times_rlpdap, supports_rlpdap, objective_values_rlpdap, _, _ = (
            exp.solve(tol=1e-12, sampling="stochastic", mode="lazy", log_results=False)
        )
        rlpdap_objectives.append(objective_values_rlpdap)
        rlpdap_supports.append(supports_rlpdap)
        all_times_rlpdap.append(times_rlpdap)
    rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    rlpdap_supports_ste = np.std(
        bring_to_same_length(rlpdap_supports), axis=0
    ) / np.sqrt(10)

    optimum = (
        min(
            [
                objective_values_pdap[-1],
                objective_values_lpdap[-1],
                min([obj[-1] for obj in rpdap_objectives]),
                min([obj[-1] for obj in rlpdap_objectives]),
            ]
        )
        - 1e-13
    )

    residuals_pdap = adapt_time(
        times_pdap,
        [obj - optimum for obj in objective_values_pdap],
        frame=3600,
        resolution=resolution,
    )
    residuals_lpdap = adapt_time(
        times_lpdap,
        [obj - optimum for obj in objective_values_lpdap],
        frame=3600,
        resolution=resolution,
    )
    rpdap_residuals = []
    for times, obj in zip(all_times_rpdap, rpdap_objectives):
        rpdap_residuals.append(
            adapt_time(times, obj - optimum, frame=3600, resolution=resolution)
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
            adapt_time(times, obj - optimum, frame=3600, resolution=resolution)
        )
    rlpdap_residuals_mean = np.mean(bring_to_same_length(rlpdap_residuals), axis=0)
    rlpdap_residuals_ste = np.std(
        bring_to_same_length(rlpdap_residuals), axis=0
    ) / np.sqrt(
        10
    )  # standard error

    logging.getLogger().setLevel(logging.WARNING)  # Supress logging

    # Plot residuals
    fig, ax = plt.subplots(figsize=(15, 5))
    names = ["PDAP", "LPDAP", "RPDAP", "RLPDAP"]
    styles = ["-", "-.", "--", ":"]
    for array, name, style in zip(
        [residuals_pdap, residuals_lpdap, rpdap_residuals_mean, rlpdap_residuals_mean],
        names,
        styles,
    ):
        ax.semilogy(np.arange(len(array)) * resolution, array, style, label=name)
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
        "red",
        alpha=0.3,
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
        "green",
        alpha=0.3,
    )
    plt.ylabel("Objective residual")
    plt.xlabel("Time (s)")
    plt.ylim(1e-8, 1)
    plt.xlim(0, 1500)
    ax.legend()
    plt.savefig(results_dir / "residuals.png", bbox_inches="tight")
    plt.close()

    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
