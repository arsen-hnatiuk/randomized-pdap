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
from lib.measure import Measure
from rpdap import RPDAP
from rnlgcg import RNLGCG

results_dir = Path("results/nn_test_set")
results_dir.mkdir(parents=True, exist_ok=True)

# Generate data and define functions

alpha = 1e-4

# California housing
housing = fetch_california_housing()
scaler = MinMaxScaler()
X = housing.data
y = housing.target
X_train, X_test, target, target_test = train_test_split(
    X, y, test_size=0.1, random_state=314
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


def activation_hess(omega):
    if type(omega) == float:
        return 0
    elif type(omega) == np.ndarray:
        return np.zeros(omega.shape)
    return np.exp(-np.inf * omega)


# activation = lambda omega: np.log(1 + np.exp(omega))
# activation_grad = lambda omega: 1 / (1 + np.exp(omega))
# activation_hess = lambda omega: 1 / (2 + np.exp(omega) + np.exp(-omega))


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
    # Input is 2D array of shape (number of points, dimension of observation space +1)
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    linear_operation = x @ (observations_bias.T)  # shape (len(x), len(observaions))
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
test_f = lambda y: (np.linalg.norm(y - target_test) ** 2) / len(target_test)
test_F = lambda u: test_f(u.duality_pairing(test_kernel))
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


def hess_p(u):
    inner = grad_f(u.duality_pairing(kernel))
    return lambda x: -np.tensordot(hess_kernel(x), inner, axes=([1, 0]))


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
    grad_p_u = grad_p(u)
    hess_p_u = hess_p(u)

    def hess_p_x(x):
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        grads = grad_p_u(x)
        unprojected = hess_p_u(x)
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


def j_N(coefs, positions):
    K_matrix = kernel(positions)
    grad_F = (K_matrix.T @ coefs).flatten() - target
    return 0.5 * (np.linalg.norm(grad_F) ** 2) / len(target) + alpha * np.linalg.norm(
        coefs, ord=1
    )


def grad_j_N_euclidean(coefs, positions):
    u = Measure(support=positions, coefficients=coefs)
    p_u = p(u)
    grad_p_u = grad_p(u)
    nabla_x = -coefs.reshape(-1, 1) * grad_p_u(positions)
    nabla_u = -p_u(positions) + alpha * np.sign(coefs)
    return np.concatenate([nabla_x.flatten(), nabla_u])


def grad_j_N_riemannian(coefs, positions):
    grad = grad_j_N_euclidean(coefs, positions)
    nabla_x = grad[: -len(coefs)]
    projected_nabla_x = np.zeros_like(positions)
    for i, (position, grad_val) in enumerate(
        zip(positions, nabla_x.reshape(positions.shape))
    ):
        # Project onto the tangent space of the sphere
        projection = np.eye(len(position)) - np.outer(position, position)
        projected_nabla_x[i] = projection @ grad_val
    grad[: -len(coefs)] = projected_nabla_x.flatten()
    return grad


def hess_f_N_euclidean(coefs, positions):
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
            ) / len(target)
            block_uu = np.dot(kappa_values[i], kappa_values[j]) / len(target)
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
                / len(target)
            )
            if i == j:
                block_xu -= grad_p_vals[i]
            # nabla_{x_i,u_j}
            hesse_matrix[i * step : (i + 1) * step, coefs_delay + j] = block_xu
            hesse_matrix[coefs_delay + j, i * step : (i + 1) * step] = block_xu.T
    return hesse_matrix


def hess_f_N_riemannian(coefs, positions):
    nabla_x = grad_j_N_euclidean(coefs, positions)[: -len(coefs)].reshape(
        positions.shape
    )
    hesse_matrix = hess_f_N_euclidean(coefs, positions)
    step = Omega.shape[0]
    coefs_delay = step * len(positions)
    for i in range(len(positions)):
        point_i = positions[i].flatten()
        projection_i = np.eye(len(point_i)) - np.outer(point_i, point_i)
        for j in range(len(positions)):
            if j < i:
                continue
            point_j = positions[j].flatten()
            projection_j = np.eye(len(point_j)) - np.outer(point_j, point_j)

            block_xx = hesse_matrix[
                i * step : (i + 1) * step, j * step : (j + 1) * step
            ]
            if i == j:
                block_xx -= (point_i @ nabla_x[i]) * np.eye(len(point_i))
            block_xx = (
                projection_i @ block_xx @ projection_j
            )  # Hessian on Riemannian manifold

            # nabla_{x_i,x_j}
            hesse_matrix[i * step : (i + 1) * step, j * step : (j + 1) * step] = (
                block_xx
            )
            hesse_matrix[j * step : (j + 1) * step, i * step : (i + 1) * step] = (
                block_xx.T
            )
    for i in range(len(positions)):
        point_i = positions[i].flatten()
        projection_i = np.eye(len(point_i)) - np.outer(point_i, point_i)
        for j in range(len(positions)):
            block_xu = hesse_matrix[i * step : (i + 1) * step, coefs_delay + j]
            block_xu = projection_i @ block_xu  # Hessian on Riemannian manifold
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
        test_F=test_F,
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
    exp_rnlgcg = RNLGCG(
        target=target,
        kernel=kernel,
        g=g,
        f=f,
        test_F=test_F,
        grad_f=grad_f,
        hess_f=hess_f,
        hess_f_N=hess_f_N_riemannian,
        j=j,
        j_N=j_N,
        p=p,
        grad_p=grad_p_sphere,
        hess_p=hess_p_sphere,
        grad_j_N=grad_j_N_riemannian,
        alpha=alpha,
        Omega=Omega,
        Omega_type="sphere",
        global_search_resolution=2,
        simple_batch=15000,
        grad_batch=2500,
        search_method="gradient",
        R=0.1,
    )
    exp_rpdap.newton_tolerance = (
        Omega[0][1] - Omega[0][0]
    ) / exp_rpdap.global_search_resolution
    exp_rnlgcg.newton_tolerance = (
        Omega[0][1] - Omega[0][0]
    ) / exp_rnlgcg.global_search_resolution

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
        test_loss.append(test_F(u))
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
        test_loss.append(test_F(u))
    test_loss_lpdap = np.array(test_loss)

    # NLGCG
    logging.info(f"Computing NLGCG solution")
    (
        u_nlgcg,
        times_nlgcg,
        supports_nlgcg,
        objective_values_nlgcg,
        loss_values_nlgcg,
        us_nlgcg,
    ) = exp_rnlgcg.solve(
        tol=1e-12,
        sampling="deterministic",
        mode="lazy",
        max_time=1000,
        log_results=False,
    )
    test_loss = []
    for u in us_nlgcg:
        test_loss.append(test_F(u))
    test_loss_nlgcg = np.array(test_loss)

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
            test_loss.append(test_F(u))
        logging.info(np.min(test_loss))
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
            test_loss.append(test_F(u))
        rlpdap_test_losses.append(np.array(test_loss))
        rlpdap_supports.append(supports_rlpdap)
        all_times_rlpdap.append(times_rlpdap)
    rlpdap_supports_mean = np.mean(bring_to_same_length(rlpdap_supports), axis=0)
    rlpdap_supports_ste = np.std(
        bring_to_same_length(rlpdap_supports), axis=0
    ) / np.sqrt(10)

    # RNLGCG
    exp_rnlgcg.sampling_probability = 1 - 1e-16
    rnlgcg_supports = []
    rnlgcg_test_losses = []
    all_times_rnlgcg = []
    for i in range(10):
        logging.info(f"Computing RNLGCG solution {i+1}/10")
        (
            u_rnlgcg,
            times_rnlgcg,
            supports_rnlgcg,
            objective_values_rnlgcg,
            loss_values_rnlgcg,
            us_rnlgcg,
        ) = exp_rnlgcg.solve(
            tol=1e-12,
            sampling="stochastic",
            mode="lazy",
            max_time=1000,
            log_results=False,
        )
        test_loss = []
        for u in us_rnlgcg:
            test_loss.append(test_F(u))
        rnlgcg_test_losses.append(np.array(test_loss))
        rnlgcg_supports.append(supports_rnlgcg)
        all_times_rnlgcg.append(times_rnlgcg)
    rnlgcg_supports_mean = np.mean(bring_to_same_length(rnlgcg_supports), axis=0)
    rnlgcg_supports_ste = np.std(
        bring_to_same_length(rnlgcg_supports), axis=0
    ) / np.sqrt(10)

    results_pdap = adapt_time(
        times_pdap, test_loss_pdap, frame=3600, resolution=resolution
    )
    results_lpdap = adapt_time(
        times_lpdap, test_loss_lpdap, frame=3600, resolution=resolution
    )
    results_nlgcg = adapt_time(
        times_nlgcg, test_loss_nlgcg, frame=3600, resolution=resolution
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
    rnlgcg_results = []
    for times, loss in zip(all_times_rnlgcg, rnlgcg_test_losses):
        rnlgcg_results.append(
            adapt_time(times, loss, frame=3600, resolution=resolution)
        )
    rnlgcg_results_mean = np.mean(bring_to_same_length(rnlgcg_results), axis=0)
    rnlgcg_results_ste = np.std(bring_to_same_length(rnlgcg_results), axis=0) / np.sqrt(
        10
    )  # standard error

    logging.getLogger().setLevel(logging.WARNING)  # Supress logging

    # Plot residuals
    fig, ax = plt.subplots(figsize=(15, 5))
    names = ["PDAP", "RPDAP", "LPDAP", "RLPDAP", "NLGCG", "RNLGCG"]
    styles = ["-", ":", "--", (0, (5, 10)), "-.", (0, (3, 5, 1, 5))]
    colors = ["red", "red", "green", "green", "blue", "blue"]
    for array, name, style, color in zip(
        [
            results_pdap,
            rpdap_results_mean,
            results_lpdap,
            rlpdap_results_mean,
            results_nlgcg,
            rnlgcg_results_mean,
        ],
        names,
        styles,
        colors,
    ):
        ax.loglog(
            np.arange(len(array)) * resolution,
            array,
            linestyle=style,
            label=name,
            c=color,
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
        "red",
        alpha=0.3,
    )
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
        "green",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                np.arange(len(rnlgcg_results_mean)) * resolution,
                np.arange(len(rnlgcg_results_mean))[::-1] * resolution,
            )
        ),
        np.hstack(
            (
                np.maximum(
                    np.array(rnlgcg_results_mean) - np.array(rnlgcg_results_ste), 1e-13
                ),
                np.array(rnlgcg_results_mean)[::-1]
                + np.array(rnlgcg_results_ste)[::-1],
            )
        ),
        "blue",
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
