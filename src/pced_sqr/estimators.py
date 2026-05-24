from typing import Dict, List

import numpy as np
from statsmodels.regression.quantile_regression import QuantReg

from .kernels import (
    bw_worker,
    bw_central,
    epanechnikov_cdf,
    smoothed_hessian_weights,
)


def fit_quantile_regression(X: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """Fit classical quantile regression using statsmodels."""
    result = QuantReg(y, X).fit(q=tau, max_iter=1000, p_tol=1e-7)
    return np.asarray(result.params)


def epan_hessian(X: np.ndarray, y: np.ndarray, theta: np.ndarray, h: float) -> np.ndarray:
    """Epanechnikov Hessian of the smoothed quantile loss."""
    residuals = y - X @ theta
    weights = smoothed_hessian_weights(residuals, h)
    return (X.T * weights) @ X / len(y)


def plugin_se(
    theta: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    h1: float,
    tau: float,
    N: int,
) -> np.ndarray:
    """Sandwich plug-in standard error based on the central machine."""
    p = X1.shape[1]
    H = epan_hessian(X1, Y1, theta, h1)

    residuals = Y1 - X1 @ theta
    u = -residuals / h1
    psi = tau - epanechnikov_cdf(u)
    S = (X1.T * (psi ** 2)) @ X1 / len(Y1)

    try:
        H_inv = np.linalg.inv(H + 1e-9 * np.eye(p))
        var_diag = np.diag(H_inv @ S @ H_inv) / N
        return np.sqrt(np.maximum(var_diag, 0.0))
    except np.linalg.LinAlgError:
        return np.full(p, np.nan)


def fit_ced(
    local_thetas: List[np.ndarray],
    X1: np.ndarray,
    Y1: np.ndarray,
    ns: np.ndarray,
    h1: float,
) -> np.ndarray:
    """CED-SQR one-shot Hessian-weighted aggregation."""
    p = X1.shape[1]
    H_sum = np.zeros((p, p))
    b_sum = np.zeros(p)

    for k, theta_k in enumerate(local_thetas):
        H_k = epan_hessian(X1, Y1, theta_k, h1)
        H_sum += ns[k] * H_k
        b_sum += ns[k] * H_k @ theta_k

    return np.linalg.lstsq(H_sum, b_sum, rcond=None)[0]


def fit_csl(
    local_thetas: List[np.ndarray],
    Xs: List[np.ndarray],
    Ys: List[np.ndarray],
    ns: np.ndarray,
    X1: np.ndarray,
    Y1: np.ndarray,
    h1: float,
    tau: float,
) -> np.ndarray:
    """CSL-SQR one-step Newton update from the central-machine estimator."""
    theta_bar = local_thetas[0]
    N = ns.sum()
    H_bar = epan_hessian(X1, Y1, theta_bar, h1)
    grad_sum = np.zeros_like(theta_bar)

    for k, (Xk, Yk) in enumerate(zip(Xs, Ys)):
        hk = bw_worker(len(Yk), Xk.shape[1])
        residuals = Yk - Xk @ theta_bar
        u = -residuals / hk
        psi = tau - epanechnikov_cdf(u)
        grad_k = -Xk.T @ psi / len(Yk)
        grad_sum += ns[k] * grad_k

    return theta_bar - np.linalg.lstsq(H_bar, grad_sum / N, rcond=None)[0]


def add_laplace_noise(
    local_thetas: List[np.ndarray],
    ns: np.ndarray,
    epsilon: float,
    C_X: float,
    p: int,
    rng: np.random.Generator,
    mu: float = 1.0,
) -> List[np.ndarray]:
    """
    Add coordinate-wise Laplace noise to local estimators.

    Scale = 2 * C_X * p * mu / (n_k * epsilon).
    Set mu=1.0 to reproduce the original real-data script.
    """
    noisy_thetas = []
    for k, theta_k in enumerate(local_thetas):
        scale = 2.0 * C_X * p * mu / (ns[k] * epsilon)
        eta = rng.laplace(loc=0.0, scale=scale, size=p)
        noisy_thetas.append(theta_k + eta)
    return noisy_thetas


def fit_all_methods_for_tau(
    tau: float,
    stations: List[str],
    Xs_train: Dict[str, np.ndarray],
    Ys_train: Dict[str, np.ndarray],
    X_all_train: np.ndarray,
    Y_all_train: np.ndarray,
    X_all_test: np.ndarray,
    Y_all_test: np.ndarray,
    ns: np.ndarray,
    C_X: float,
    epsilons: List[float],
    random_seed: int,
    mu: float = 1.0,
):
    """Fit GSQR, CSL-SQR, CED-SQR, and PCED-SQR for one quantile level."""
    p = X_all_train.shape[1]
    N = int(ns.sum())

    Xs_list = [Xs_train[s] for s in stations]
    Ys_list = [Ys_train[s] for s in stations]

    X1 = Xs_train[stations[0]]
    Y1 = Ys_train[stations[0]]

    h1 = bw_central(len(Y1), p)

    results = {}

    theta_gsqr = fit_quantile_regression(X_all_train, Y_all_train, tau)
    results["gsqr"] = {
        "theta": theta_gsqr,
        "se": plugin_se(theta_gsqr, X1, Y1, h1, tau, N),
    }

    local_thetas = [
        fit_quantile_regression(Xs_list[k], Ys_list[k], tau)
        for k in range(len(stations))
    ]

    theta_csl = fit_csl(local_thetas, Xs_list, Ys_list, ns, X1, Y1, h1, tau)
    results["csl"] = {
        "theta": theta_csl,
        "se": plugin_se(theta_csl, X1, Y1, h1, tau, N),
    }

    theta_ced = fit_ced(local_thetas, X1, Y1, ns, h1)
    results["ced"] = {
        "theta": theta_ced,
        "se": plugin_se(theta_ced, X1, Y1, h1, tau, N),
    }

    rng = np.random.default_rng(random_seed + int(tau * 1000))
    for epsilon in epsilons:
        noisy_thetas = add_laplace_noise(
            local_thetas=local_thetas,
            ns=ns,
            epsilon=epsilon,
            C_X=C_X,
            p=p,
            rng=rng,
            mu=mu,
        )
        theta_pced = fit_ced(noisy_thetas, X1, Y1, ns, h1)
        results[f"pced_{epsilon}"] = {
            "theta": theta_pced,
            "se": None,
            "noisy_thetas": noisy_thetas,
        }

    return results, local_thetas, h1


def bootstrap_se_pced(
    theta_pv: np.ndarray,
    noisy_thetas: List[np.ndarray],
    X1: np.ndarray,
    Y1: np.ndarray,
    h1: float,
    ns: np.ndarray,
    tau: float,
    B: int = 200,
    random_seed: int = 20240901,
) -> np.ndarray:
    """
    Gaussian multiplier bootstrap standard error for PCED-SQR.

    This mirrors the bootstrap idea in the original script but returns only SEs.
    """
    p = X1.shape[1]
    n1 = len(Y1)
    rng = np.random.default_rng(random_seed)
    bootstrap_thetas = []

    for _ in range(B):
        xi = rng.standard_normal(n1)
        H_sum = np.zeros((p, p))
        b_sum = np.zeros(p)

        for k, theta_k in enumerate(noisy_thetas):
            H_k = epan_hessian(X1, Y1, theta_k, h1)

            residuals = Y1 - X1 @ theta_k
            u = -residuals / h1
            psi = tau - epanechnikov_cdf(u)
            g_k = -X1.T @ (xi * psi) / n1

            H_sum += ns[k] * H_k
            b_sum += ns[k] * (H_k @ theta_k - g_k / len(noisy_thetas))

        try:
            bootstrap_thetas.append(np.linalg.lstsq(H_sum, b_sum, rcond=None)[0])
        except np.linalg.LinAlgError:
            bootstrap_thetas.append(theta_pv.copy())

    return np.std(np.asarray(bootstrap_thetas), axis=0)
