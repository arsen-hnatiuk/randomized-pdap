import numpy as np
import sys
import logging
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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
from spdap import SPDAP

results_dir = Path("results/nn_test_set")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

alpha = 1e-6

# California housing
housing = fetch_california_housing()
scaler = MinMaxScaler()
X = housing.data
y = housing.target
X_train, X_test, target, target_test = train_test_split(
    X, y, train_size=18576, random_state=42
)
data = scaler.fit_transform(X_train)
observations_bias = np.append(np.ones((data.shape[0], 1)), data, axis=1)
data_test = scaler.transform(X_test)
target_test = target_test
observations_bias_test = np.append(np.ones((data_test.shape[0], 1)), data_test, axis=1)
Omega = np.array([[-1, 1] for _ in range(observations_bias.shape[1])])

activation_power = 1
activation = lambda omega: np.power(np.maximum(omega, 0), activation_power)
activation_grad = lambda omega: activation_power * np.power(
    np.maximum(omega, 0), activation_power - 1
)


def kernel(x):
    # input is a 2D array of shape (number of points, dimension of observation space +1)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    linear_operation = x @ (observations_bias.T)
    activated = activation(linear_operation)
    return activated  # shape (len(x), len(observations))


def test_kernel(x):
    # input is a 2D array of shape (number of points, dimension of observation space +1)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    linear_operation = x @ (observations_bias_test.T)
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


g = lambda u: alpha * np.linalg.norm(u, ord=1)
f = lambda y: 0.5 * (np.linalg.norm(y - target) ** 2) / len(target)
test_f = lambda y: 0.5 * (np.linalg.norm(y - target_test) ** 2) / len(target_test)
grad_f = lambda x: (x - target) / len(target)
hess_f = lambda x: np.identity(len(x)) / len(target)
j = lambda u: f(u.duality_pairing(kernel)) + g(u.coefficients)


def p(u):
    Ku = u.duality_pairing(kernel)
    inner = grad_f(Ku)
    return lambda x: -kernel(x) @ inner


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
    return None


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
        newton_tolerance=1,
        simple_batch=15000,
        grad_batch=2500,
        search_method="gradient",
    )
    exp.newton_tolerance = (Omega[0][1] - Omega[0][0]) / exp.global_search_resolution

    resolution = 1

    # PDAP
    logging.info(f"Computing PDAP solution")
    (
        u_pdap,
        times_pdap,
        supports_pdap,
        objective_values_pdap,
        loss_values_pdap,
        us_pdap,
    ) = exp.solve(
        tol=1e-12,
        sampling="deterministic",
        mode="exact",
        max_time=1000,
        log_results=False,
    )
    test_loss = []
    for u in us_pdap:
        prediction = u.duality_pairing(test_kernel)
        test_loss.append(2 * test_f(prediction))
    test_loss_pdap = np.array(test_loss)

    # LPDAP
    logging.info(f"Computing LPDAP solution")
    (
        u_lpdap,
        times_lpdap,
        supports_lpdap,
        objective_values_lpdap,
        loss_values_lpdap,
        us_lpdap,
    ) = exp.solve(
        tol=1e-12,
        sampling="deterministic",
        mode="lazy",
        max_time=1000,
        log_results=False,
    )
    test_loss = []
    for u in us_lpdap:
        prediction = u.duality_pairing(test_kernel)
        test_loss.append(2 * test_f(prediction))
    test_loss_lpdap = np.array(test_loss)

    # SPDAP
    spdap_supports = []
    spdap_test_losses = []
    all_times_spdap = []
    for i in range(10):
        logging.info(f"Computing SPDAP solution {i+1}/10")
        (
            u_spdap,
            times_spdap,
            supports_spdap,
            objective_values_spdap,
            loss_values_spdap,
            us_spdap,
        ) = exp.solve(
            tol=1e-12,
            sampling="stochastic",
            mode="exact",
            max_time=1000,
            log_results=False,
        )
        test_loss = []
        for u in us_spdap:
            prediction = u.duality_pairing(test_kernel)
            test_loss.append(2 * test_f(prediction))
        spdap_test_losses.append(np.array(test_loss))
        spdap_supports.append(supports_spdap)
        all_times_spdap.append(times_spdap)
    spdap_supports_mean = np.mean(bring_to_same_length(spdap_supports), axis=0)
    spdap_supports_std = np.std(bring_to_same_length(spdap_supports), axis=0)

    # SLPDAP
    exp.sampling_probability = 1 - 1e-16
    slpdap_supports = []
    slpdap_test_losses = []
    all_times_slpdap = []
    for i in range(10):
        logging.info(f"Computing SLPDAP solution {i+1}/10")
        (
            u_slpdap,
            times_slpdap,
            supports_slpdap,
            objective_values_slpdap,
            loss_values_slpdap,
            us_slpdap,
        ) = exp.solve(
            tol=1e-12,
            sampling="stochastic",
            mode="lazy",
            max_time=1000,
            log_results=False,
        )
        test_loss = []
        for u in us_slpdap:
            prediction = u.duality_pairing(test_kernel)
            test_loss.append(2 * test_f(prediction))
        slpdap_test_losses.append(np.array(test_loss))
        slpdap_supports.append(supports_slpdap)
        all_times_slpdap.append(times_slpdap)
    slpdap_supports_mean = np.mean(bring_to_same_length(slpdap_supports), axis=0)
    slpdap_supports_std = np.std(bring_to_same_length(slpdap_supports), axis=0)

    results_pdap = adapt_time(
        times_pdap, test_loss_pdap, frame=3600, resolution=resolution
    )
    results_lpdap = adapt_time(
        times_lpdap, test_loss_lpdap, frame=3600, resolution=resolution
    )
    spdap_results = []
    for times, loss in zip(all_times_spdap, spdap_test_losses):
        spdap_results.append(adapt_time(times, loss, frame=3600, resolution=resolution))
    spdap_results_mean = np.mean(bring_to_same_length(spdap_results), axis=0)
    spdap_results_ste = np.std(bring_to_same_length(spdap_results), axis=0) / np.sqrt(
        10
    )  # standard error
    slpdap_results = []
    for times, loss in zip(all_times_slpdap, slpdap_test_losses):
        slpdap_results.append(
            adapt_time(times, loss, frame=3600, resolution=resolution)
        )
    slpdap_results_mean = np.mean(bring_to_same_length(slpdap_results), axis=0)
    slpdap_results_ste = np.std(bring_to_same_length(slpdap_results), axis=0) / np.sqrt(
        10
    )  # standard error

    # Plot residuals
    logging.getLogger().setLevel(logging.WARNING)  # Supress logging
    fig, ax = plt.subplots(figsize=(15, 5))
    names = ["PDAP", "LPDAP", "SPDAP", "SLPDAP"]
    styles = ["-", "-.", "--", ":"]
    for array, name, style in zip(
        [results_pdap, results_lpdap, spdap_results_mean, slpdap_results_mean],
        names,
        styles,
    ):
        ax.loglog(np.arange(len(array)) * resolution, array, style, label=name)
    ax.fill(
        np.hstack(
            (
                np.arange(len(slpdap_results_mean)) * resolution,
                np.arange(len(slpdap_results_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(slpdap_results_mean) - np.array(slpdap_results_ste), 1e-13
                ),
                np.array(slpdap_results_mean)[::-1]
                + np.array(slpdap_results_ste)[::-1],
            )
        ),
        "red",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(spdap_results_mean)) * resolution,
                np.arange(len(spdap_results_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(spdap_results_mean) - np.array(spdap_results_ste), 1e-13
                ),
                np.array(spdap_results_mean)[::-1] + np.array(spdap_results_ste)[::-1],
            )
        ),
        "green",
        alpha=0.3,
    )
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    plt.ylabel("Test MSE")
    plt.xlabel("Time (s)")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    plt.xlim(1, 1000)
    ax.legend()
    plt.savefig(results_dir / "test_mse.png")
    plt.close()
    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
