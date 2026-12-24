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

objective_offset = 10
X_size = 1000
kernel_variance = 0.005
reproducing_variance = 0.01
source_nbr = 20
R = 0.1
rng = np.random.default_rng(seed=43)
omega_dim = 5
Omega = np.array([[-1, 1]] * omega_dim)
alpha = 3
optimum = 7.04309022769685
convergence_tolerance = 2e-13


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
true_weights = sample_domain(
    source_nbr, np.array([[0.2, 1]]), rng
).flatten()  # sample_domain(source_nbr, np.array([[0.2, 1]]), rng).flatten()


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

# generate target
rng = np.random.default_rng(64)
peak_distribution = rng.multinomial(X_size, true_weights / np.sum(true_weights))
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


def compute_distances(u: Measure) -> tuple:
    cought = np.zeros(10)
    for x in true_sources:
        distances = np.linalg.norm(x - u.support, axis=1)
        for i in range(10):
            if any(distances < 0.01 * (i + 1)):
                cought[i:] += 1
                break
    return cought


def experiment(n_runs=10):
    exp_rpdap = RPDAP(
        alpha=alpha,
        Omega=Omega,
        j=J,
        g=g,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        global_search_resolution=5,
        sampling_probability=1 - 1e-6,
        X=X,
        reproducing_kernel=reproducing_kernel,
        objective_offset=objective_offset,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
        sample_size=200,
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
        global_search_resolution=5,
        sampling_probability=1 - 1e-16,
        X=X,
        reproducing_kernel=reproducing_kernel,
        objective_offset=objective_offset,
        k_tilde=k_tilde,
        k_tilde_sigma=k_tilde_sigma,
        problem="rkhs",
        R=R,
        sample_size=200,
    )

    # PDAP
    logging.info("PDAP")
    for res in [3, 4, 5]:
        logging.info("=" * 100)
        logging.info(f"Computing solution at resolution {res}")
        exp_rpdap.global_search_resolution = res
        u_pdap, times_pdap, supports_pdap, objective_values_pdap, _, _ = (
            exp_rpdap.solve(
                tol=convergence_tolerance,
                sampling="deterministic",
                mode="exact",
                log_results=False,
                max_time=1800,
                optimum=optimum,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_pdap)}")
    logging.info("&" * 100)
    logging.info("")

    # RPDAP
    logging.info("RPDAP")
    for tol in [1.0, 0.8, 0.6]:
        logging.info("=" * 100)
        logging.info(f"Computing solutions at tol={tol}")
        exp_rpdap.newton_tolerance = tol
        convergence_times = []
        converged = 0
        cought = []
        for i in range(n_runs):
            logging.info("-" * 100)
            logging.info(f"Run {i+1}/{n_runs}")
            u_rpdap, times_rpdap, supports_rpdap, objective_values_rpdap, _, _ = (
                exp_rpdap.solve(
                    tol=convergence_tolerance,
                    sampling="stochastic",
                    mode="exact",
                    log_results=False,
                    max_time=1800,
                    optimum=optimum,
                )
            )
            logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_rpdap)}")
            cought.append(compute_distances(u_rpdap)[4])
            if objective_values_rpdap[-1] - optimum < 1e-10:
                converged += 1
                convergence_times.append(times_rpdap[-1])
        logging.info("-" * 100)
        logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
        if converged:
            convergence_rate = 100 * converged / n_runs
            convergence_time_mean = np.mean(convergence_times)
            convergence_time_std = np.std(convergence_times)
            logging.info(
                f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
            )
        else:
            logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")

    # LPDAP
    logging.info("LPDAP")
    for res in [3, 4, 5]:
        logging.info("=" * 100)
        logging.info(f"Computing solution at resolution {res}")
        exp_rpdap.global_search_resolution = res
        u_lpdap, times_lpdap, supports_lpdap, objective_values_lpdap, _, _ = (
            exp_rpdap.solve(
                tol=convergence_tolerance,
                sampling="deterministic",
                mode="lazy",
                log_results=False,
                max_time=1800,
                optimum=optimum,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_lpdap)}")
    logging.info("&" * 100)
    logging.info("")

    # RLPDAP
    logging.info("RLPDAP")
    exp_rpdap.sampling_probability = 1 - 1e-16
    for tol in [1.0, 0.8, 0.6]:
        logging.info("=" * 100)
        logging.info(f"Computing solutions at tol={tol}")
        exp_rpdap.newton_tolerance = tol
        convergence_times = []
        converged = 0
        cought = []
        for i in range(n_runs):
            logging.info("-" * 100)
            logging.info(f"Run {i+1}/{n_runs}")
            u_rlpdap, times_rlpdap, supports_rlpdap, objective_values_rlpdap, _, _ = (
                exp_rpdap.solve(
                    tol=convergence_tolerance,
                    sampling="stochastic",
                    mode="lazy",
                    log_results=False,
                    optimum=optimum,
                    max_time=1800,
                )
            )
            logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_rlpdap)}")
            cought.append(compute_distances(u_rlpdap)[4])
            if objective_values_rlpdap[-1] - optimum < 1e-10:
                converged += 1
                convergence_times.append(times_rlpdap[-1])
        logging.info("-" * 100)
        logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
        if converged:
            convergence_rate = 100 * converged / n_runs
            convergence_time_mean = np.mean(convergence_times)
            convergence_time_std = np.std(convergence_times)
            logging.info(
                f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
            )
        else:
            logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")

    # NLGCG
    logging.info("NLGCG")
    for res in [3, 4, 5]:
        logging.info("=" * 100)
        logging.info(f"Computing solution at resolution {res}")
        exp_rnlgcg.global_search_resolution = res
        u_nlgcg, times_nlgcg, supports_nlgcg, objective_values_nlgcg, _, _ = (
            exp_rnlgcg.solve(
                tol=convergence_tolerance,
                sampling="deterministic",
                mode="lazy",
                log_results=False,
                max_time=1800,
                optimum=optimum,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_nlgcg)}")
    logging.info("&" * 100)
    logging.info("")

    # RNLGCG
    logging.info("RNLGCG")
    for tol in [1.0, 0.8, 0.6]:
        logging.info("=" * 100)
        logging.info(f"Computing solutions at tol={tol}")
        exp_rnlgcg.newton_tolerance = tol
        convergence_times = []
        converged = 0
        cought = []
        for i in range(n_runs):
            logging.info("-" * 100)
            logging.info(f"Run {i+1}/{n_runs}")
            u_rnlgcg, times_rnlgcg, supports_rnlgcg, objective_values_rnlgcg, _, _ = (
                exp_rnlgcg.solve(
                    tol=convergence_tolerance,
                    sampling="stochastic",
                    mode="lazy",
                    log_results=False,
                    max_time=1800,
                    optimum=optimum,
                )
            )
            logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_rnlgcg)}")
            cought.append(compute_distances(u_rnlgcg)[4])

            # # Visualize convergence behavior
            # logging.getLogger().setLevel(logging.WARNING)  # Supress logging
            # plt.semilogy(
            #     np.arange(len(objective_values_rnlgcg)),
            #     objective_values_rnlgcg - np.min(objective_values_rnlgcg),
            # )
            # plt.ylim(1e-10, 1)
            # plt.show()
            # logging.getLogger().setLevel(logging.DEBUG)  # Reinstate logging

            if objective_values_rnlgcg[-1] - optimum < 1e-10:
                converged += 1
                convergence_times.append(times_rnlgcg[-1])
        logging.info("-" * 100)
        logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
        if converged:
            convergence_rate = 100 * converged / n_runs
            convergence_time_mean = np.mean(convergence_times)
            convergence_time_std = np.std(convergence_times)
            logging.info(
                f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
            )
        else:
            logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")

    # Single point sampling PDAP
    logging.info("Single-Sample PDAP")
    convergence_times = []
    converged = 0
    cought = []
    for i in range(n_runs):
        logging.info("-" * 100)
        logging.info(f"Run {i+1}/{n_runs}")
        u_single, times_single, supports_single, objective_values_single, _, _ = (
            exp_rpdap.solve(
                tol=-1,
                sampling="single",
                mode="exact",
                log_results=False,
                optimum=optimum,
                max_time=1800,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_single)}")
        cought.append(compute_distances(u_single)[4])
        if objective_values_single[-1] - optimum < 1e-10:
            converged += 1
            convergence_times.append(times_single[-1])
    logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
    if converged:
        convergence_rate = 100 * converged / n_runs
        convergence_time_mean = np.mean(convergence_times)
        convergence_time_std = np.std(convergence_times)
        logging.info(
            f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
        )
    else:
        logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")
    
    # Single point sampling LPDAP
    logging.info("Single-Sample LPDAP")
    convergence_times = []
    converged = 0
    cought = []
    for i in range(n_runs):
        logging.info("-" * 100)
        logging.info(f"Run {i+1}/{n_runs}")
        u_single, times_single, supports_single, objective_values_single, _, _ = (
            exp_rpdap.solve(
                tol=-1,
                sampling="single",
                mode="lazy",
                log_results=False,
                optimum=optimum,
                max_time=1800,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_single)}")
        cought.append(compute_distances(u_single)[4])
        if objective_values_single[-1] - optimum < 1e-10:
            converged += 1
            convergence_times.append(times_single[-1])
    logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
    if converged:
        convergence_rate = 100 * converged / n_runs
        convergence_time_mean = np.mean(convergence_times)
        convergence_time_std = np.std(convergence_times)
        logging.info(
            f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
        )
    else:
        logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")

    # Single point sampling NLGCG
    logging.info("Single-Sample NLGCG")
    convergence_times = []
    converged = 0
    cought = []
    for i in range(n_runs):
        logging.info("-" * 100)
        logging.info(f"Run {i+1}/{n_runs}")
        u_single, times_single, supports_single, objective_values_single, _, _ = (
            exp_rnlgcg.solve(
                tol=-1,
                sampling="single",
                mode="lazy",
                log_results=False,
                optimum=optimum,
                max_time=1800,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_single)}")
        cought.append(compute_distances(u_single)[4])
        if objective_values_single[-1] - optimum < 1e-10:
            converged += 1
            convergence_times.append(times_single[-1])
    logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
    logging.info("-" * 100)
    if converged:
        convergence_rate = 100 * converged / n_runs
        convergence_time_mean = np.mean(convergence_times)
        convergence_time_std = np.std(convergence_times)
        logging.info(
            f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
        )
    else:
        logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")

    # RGCG
    logging.info("RGCG")
    convergence_times = []
    converged = 0
    exp_rpdap.newton_tolerance = 0.6
    cought = []
    for i in range(n_runs):
        logging.info("-" * 100)
        logging.info(f"Run {i+1}/{n_runs}")
        u_single, times_single, supports_single, objective_values_single, _, _ = (
            exp_rpdap.solve(
                tol=-1,
                sampling="stochastic",
                mode="exact",
                acceleration=False,
                log_results=False,
                optimum=optimum,
                max_time=1800,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_single)}")
        cought.append(compute_distances(u_single)[4])
        if objective_values_single[-1] - optimum < 1e-10:
            converged += 1
            convergence_times.append(times_single[-1])
    logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
    if converged:
        convergence_rate = 100 * converged / n_runs
        convergence_time_mean = np.mean(convergence_times)
        convergence_time_std = np.std(convergence_times)
        logging.info(
            f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
        )
    else:
        logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")

    # Single sample GCG
    logging.info("Single-Sample GCG")
    convergence_times = []
    converged = 0
    cought = []
    for i in range(n_runs):
        logging.info("-" * 100)
        logging.info(f"Run {i+1}/{n_runs}")
        u_single, times_single, supports_single, objective_values_single, _, _ = (
            exp_rpdap.solve(
                tol=-1,
                sampling="single",
                mode="exact",
                acceleration=False,
                log_results=False,
                optimum=optimum,
                max_time=1800,
            )
        )
        logging.info(f"Number of true sources at distance 0.01*i: {compute_distances(u_single)}")
        cought.append(compute_distances(u_single)[4])
        if objective_values_single[-1] - optimum < 1e-10:
            converged += 1
            convergence_times.append(times_single[-1])
    logging.info(f"Algorithm identified {np.mean(cought):.1f} +/- {np.std(cought):.1f} true sources")
    if converged:
        convergence_rate = 100 * converged / n_runs
        convergence_time_mean = np.mean(convergence_times)
        convergence_time_std = np.std(convergence_times)
        logging.info(
            f"Algorithm converged in {convergence_rate:.0f}% of the runs, with a mean +/- st.d. convergence time of {convergence_time_mean:.0f}+/-{convergence_time_std:.0f} seconds."
        )
    else:
        logging.info("None of the runs converged")
    logging.info("&" * 100)
    logging.info("")


if __name__ == "__main__":
    experiment()
