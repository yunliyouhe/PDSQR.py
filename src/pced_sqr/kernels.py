import numpy as np


def bw_worker(n: int, p: int) -> float:
    """Worker bandwidth: h_k = (p / n_k)^(2/5)."""
    return (p / n) ** (2 / 5)


def bw_central(n: int, p: int) -> float:
    """Central-node bandwidth: h_1 = (p log n_1 / n_1)^(1/3)."""
    return (p * np.log(n) / n) ** (1 / 3)


def epanechnikov_kernel(u):
    """Epanechnikov kernel K(u) = 0.75(1-u^2) 1{|u| <= 1}."""
    u = np.asarray(u)
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u ** 2), 0.0)


def epanechnikov_cdf(u):
    """CDF of the Epanechnikov kernel."""
    u = np.asarray(u)
    return np.where(
        u <= -1.0,
        0.0,
        np.where(u >= 1.0, 1.0, 0.5 + 0.75 * u - 0.25 * u ** 3),
    )


def smoothed_score(residuals, h: float, tau: float):
    """Derivative of the convolution-smoothed quantile loss w.r.t. residual."""
    u = -residuals / h
    return tau - epanechnikov_cdf(u)


def smoothed_hessian_weights(residuals, h: float):
    """Second derivative weights K_h(-residual)."""
    u = -residuals / h
    return epanechnikov_kernel(u) / h
