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
from rpdap import RPDAP
from rnlgcg import RNLGCG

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


def hess_kernel(x):
    return np.zeros((len(x), len(observations_bias), Omega.shape[0], Omega.shape[0]))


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


def grad_j_N(coefs, positions):
    K_matrix = kernel(positions)
    grad_F = ((K_matrix.T @ coefs).flatten() - target) / len(target)
    nabla_x = coefs.reshape(-1, 1) * np.tensordot(
        grad_kernel(positions), grad_F, axes=([1, 0])
    )
    projected_nabla_x = np.zeros_like(positions)
    for i, (position, grad) in enumerate(
        zip(positions, nabla_x.reshape(positions.shape))
    ):
        # Project onto the tangent space of the sphere
        projection = np.eye(len(position)) - np.outer(position, position)
        projected_nabla_x[i] = projection @ grad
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
        simple_batch=15000,
        grad_batch=2500,
        search_method="gradient",
    )
    exp_rpdap.newton_tolerance = (
        Omega[0][1] - Omega[0][0]
    ) / exp_rpdap.global_search_resolution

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
    ) = exp_rpdap.solve(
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
    ) = exp_rpdap.solve(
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

    # RPDAP
    rpdap_supports = []
    rpdap_test_losses = []
    all_times_rpdap = []
    for i in range(10):
        logging.info(f"Computing RPDAP solution {i+1}/10")
        (
            u_rpdap,
            times_rpdap,
            supports_rpdap,
            objective_values_rpdap,
            loss_values_rpdap,
            us_rpdap,
        ) = exp_rpdap.solve(
            tol=1e-12,
            sampling="stochastic",
            mode="exact",
            max_time=1000,
            log_results=False,
        )
        test_loss = []
        for u in us_rpdap:
            prediction = u.duality_pairing(test_kernel)
            test_loss.append(2 * test_f(prediction))
        rpdap_test_losses.append(np.array(test_loss))
        rpdap_supports.append(supports_rpdap)
        all_times_rpdap.append(times_rpdap)
    rpdap_supports_mean = np.mean(bring_to_same_length(rpdap_supports), axis=0)
    rpdap_supports_ste = np.std(bring_to_same_length(rpdap_supports), axis=0) / np.sqrt(
        10
    )

    # RLPDAP
    exp_rpdap.sampling_probability = 1 - 1e-16
    rlpdap_supports = []
    rlpdap_test_losses = []
    all_times_rlpdap = []
    for i in range(10):
        logging.info(f"Computing RLPDAP solution {i+1}/10")
        (
            u_rlpdap,
            times_rlpdap,
            supports_rlpdap,
            objective_values_rlpdap,
            loss_values_rlpdap,
            us_rlpdap,
        ) = exp_rpdap.solve(
            tol=1e-12,
            sampling="stochastic",
            mode="lazy",
            max_time=1000,
            log_results=False,
        )
        test_loss = []
        for u in us_rlpdap:
            prediction = u.duality_pairing(test_kernel)
            test_loss.append(2 * test_f(prediction))
        rlpdap_test_losses.append(np.array(test_loss))
        rlpdap_supports.append(supports_rlpdap)
        all_times_rlpdap.append(times_rlpdap)
    rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    rlpdap_supports_ste = np.std(
        bring_to_same_length(rlpdap_supports), axis=0
    ) / np.sqrt(10)

    results_pdap = adapt_time(
        times_pdap, test_loss_pdap, frame=3600, resolution=resolution
    )
    results_lpdap = adapt_time(
        times_lpdap, test_loss_lpdap, frame=3600, resolution=resolution
    )
    rpdap_results = []
    for times, loss in zip(all_times_rpdap, rpdap_test_losses):
        rpdap_results.append(adapt_time(times, loss, frame=3600, resolution=resolution))
    rpdap_results_mean = np.mean(bring_to_same_length(rpdap_results), axis=0)
    rpdap_results_ste = np.std(bring_to_same_length(rpdap_results), axis=0) / np.sqrt(
        10
    )  # standard error
    rlpdap_results = []
    for times, loss in zip(all_times_rlpdap, rlpdap_test_losses):
        rlpdap_results.append(
            adapt_time(times, loss, frame=3600, resolution=resolution)
        )
    rlpdap_results_mean = np.mean(bring_to_same_length(rlpdap_results), axis=0)
    rlpdap_results_ste = np.std(bring_to_same_length(rlpdap_results), axis=0) / np.sqrt(
        10
    )  # standard error

    logging.getLogger().setLevel(logging.WARNING)  # Supress logging

    # Plot residuals
    fig, ax = plt.subplots(figsize=(15, 5))
    names = ["PDAP", "LPDAP", "RPDAP", "RLPDAP"]
    styles = ["-", "-.", "--", ":"]
    for array, name, style in zip(
        [results_pdap, results_lpdap, rpdap_results_mean, rlpdap_results_mean],
        names,
        styles,
    ):
        ax.loglog(np.arange(len(array)) * resolution, array, style, label=name)
    ax.fill(
        np.hstack(
            (
                np.arange(len(rlpdap_results_mean)) * resolution,
                np.arange(len(rlpdap_results_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(rlpdap_results_mean) - np.array(rlpdap_results_ste), 1e-13
                ),
                np.array(rlpdap_results_mean)[::-1]
                + np.array(rlpdap_results_ste)[::-1],
            )
        ),
        "red",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rpdap_results_mean)) * resolution,
                np.arange(len(rpdap_results_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(rpdap_results_mean) - np.array(rpdap_results_ste), 1e-13
                ),
                np.array(rpdap_results_mean)[::-1] + np.array(rpdap_results_ste)[::-1],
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
    plt.savefig(results_dir / "test_mse.png", bbox_inches="tight")
    plt.close()

    logging.getLogger().setLevel(logging.INFO)  # Reinstate logging


if __name__ == "__main__":
    experiment()
