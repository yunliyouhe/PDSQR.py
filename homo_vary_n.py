

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.stats import norm as scipy_norm
from scipy.stats import t as t_dist

warnings.filterwarnings("ignore")




THETA_STAR = np.array([1.0, -1.0, 0.5, 2.0])
P = len(THETA_STAR)

C_X = 3.0
MU = 2.0

TAU = 0.50
G = 500             

K_FIXED = 20
N_VALUES = [100, 200, 400, 800, 1600]

CASES = [1, 2, 3]
CASE_NAMES = {
    1: "Normal",
    2: "Student_t3",
    3: "Mixture",
}

METHODS = [
    "gsqr",
    "csl",
    "ced",
    "pced_0.5",
    "pced_1.0",
    "pced_5.0",
]

RNG_SEED = 20240303
_TAU = TAU




def set_tau(tau):
    global _TAU
    _TAU = tau


def ep_kernel(u):
    u = np.asarray(u)
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u ** 2), 0.0)


def ep_cdf(u):
    u = np.asarray(u)
    out = np.empty_like(u, dtype=float)

    out[u <= -1.0] = 0.0
    out[u >= 1.0] = 1.0

    mask = (u > -1.0) & (u < 1.0)
    z = u[mask]
    out[mask] = 0.5 + 0.75 * z - 0.25 * z ** 3

    return out


def smoothed_loss_value(residuals, h):
    """
    Epanechnikov convolution-smoothed check loss.
    """
    u = np.asarray(residuals)
    loss = np.empty_like(u, dtype=float)

    left = u < -h
    right = u > h
    middle = ~(left | right)

    loss[left] = (_TAU - 1.0) * u[left]
    loss[right] = _TAU * u[right]

    z = u[middle]
    loss[middle] = (
        (_TAU - 0.5) * z
        + 0.375 * z ** 2 / h
        - 0.0625 * z ** 4 / (h ** 3)
        + 0.1875 * h
    )

    return loss


def smoothed_loss_gradient(residuals, h):
    return _TAU - ep_cdf(-residuals / h)


def smoothed_loss_hessian_scalar(residuals, h):
    return ep_kernel(-residuals / h) / h


def bw_worker(n_k, p=P):
    return (p / n_k) ** 0.4


def bw_central(n_1, p=P):
    return (p * np.log(n_1) / n_1) ** (1.0 / 3.0)




def mixture_cdf(x):
    return 0.7 * scipy_norm.cdf(x) + 0.3 * scipy_norm.cdf(x / 3.0)


def mixture_quantile(tau):
    return brentq(lambda x: mixture_cdf(x) - tau, -20.0, 20.0)


def generate_error(n_total, case, tau, rng):
    if case == 1:
        raw = rng.standard_normal(n_total)
        shift = scipy_norm.ppf(tau)

    elif case == 2:
        raw = rng.standard_t(df=3, size=n_total)
        shift = t_dist.ppf(tau, df=3)

    elif case == 3:
        mix_idx = rng.uniform(size=n_total) < 0.7
        raw = np.where(
            mix_idx,
            rng.standard_normal(n_total),
            rng.standard_normal(n_total) * 3.0,
        )
        shift = mixture_quantile(tau)

    else:
        raise ValueError(f"Unknown case: {case}")

    return raw - shift


def generate_data_homo(n_total, case, tau, rng):
    X = rng.standard_normal((n_total, P))
    eps = generate_error(n_total, case, tau, rng)
    Y = X @ THETA_STAR + eps
    return X, Y




def safe_solve(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A) @ b


def fit_local_sqr(X, Y, h):
    n = len(Y)

    def objective(theta):
        residuals = Y - X @ theta
        loss = np.mean(smoothed_loss_value(residuals, h))
        psi = smoothed_loss_gradient(residuals, h)
        grad = -X.T @ psi / n
        return loss, grad

    theta0 = np.zeros(P)

    result = minimize(
        objective,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": 500,
            "ftol": 1e-12,
            "gtol": 1e-8,
        },
    )

    return result.x


def local_hessian(X1, Y1, theta_eval, h1):
    n1 = len(Y1)
    residuals = Y1 - X1 @ theta_eval
    weights = smoothed_loss_hessian_scalar(residuals, h1)
    return (X1.T * weights) @ X1 / n1


def fit_ced_sqr(local_thetas, X1, Y1, ns, h1):
    A_sum = np.zeros((P, P))
    b_sum = np.zeros(P)

    for k, theta_k in enumerate(local_thetas):
        H_k = local_hessian(X1, Y1, theta_k, h1)
        A_sum += ns[k] * H_k
        b_sum += ns[k] * H_k @ theta_k

    return safe_solve(A_sum, b_sum)


def fit_csl_sqr(local_data, theta_bar, X1, Y1, ns, h1):
    N = np.sum(ns)
    grad_global = np.zeros(P)

    for k, (Xk, Yk) in enumerate(local_data):
        residuals = Yk - Xk @ theta_bar
        psi = smoothed_loss_gradient(residuals, h1)
        grad_k = -Xk.T @ psi / ns[k]
        grad_global += ns[k] * grad_k

    grad_global /= N

    H1 = local_hessian(X1, Y1, theta_bar, h1)

    return theta_bar - safe_solve(H1, grad_global)


def mse(theta_hat):
    return float(np.sum((theta_hat - THETA_STAR) ** 2))


# ============================================================
# Simulation
# ============================================================

def one_replication(K, n, case, tau, rng):
    set_tau(tau)

    N = K * n
    ns = np.full(K, n, dtype=float)

    X_all, Y_all = generate_data_homo(N, case, tau, rng)

    Xs = [X_all[k * n:(k + 1) * n] for k in range(K)]
    Ys = [Y_all[k * n:(k + 1) * n] for k in range(K)]

    X1, Y1 = Xs[0], Ys[0]

    h_k = bw_worker(n)
    h_1 = bw_central(n)
    h_global = bw_worker(N)

    local_thetas = [
        fit_local_sqr(Xs[k], Ys[k], h_k)
        for k in range(K)
    ]

    output = {}

    # GSQR
    theta_gsqr = fit_local_sqr(X_all, Y_all, h_global)
    output["gsqr"] = theta_gsqr

    # CSL-SQR
    theta_bar = local_thetas[0]
    theta_csl = fit_csl_sqr(
        local_data=list(zip(Xs, Ys)),
        theta_bar=theta_bar,
        X1=X1,
        Y1=Y1,
        ns=ns,
        h1=h_1,
    )
    output["csl"] = theta_csl

    # CED-SQR
    theta_ced = fit_ced_sqr(
        local_thetas=local_thetas,
        X1=X1,
        Y1=Y1,
        ns=ns,
        h1=h_1,
    )
    output["ced"] = theta_ced

    # PCED-SQR
    for eps in [0.5, 1.0, 5.0]:
        noisy_thetas = []

        for k_idx, theta_k in enumerate(local_thetas):
            scale = 2.0 * C_X * P * MU / (ns[k_idx] * eps)
            eta_k = rng.laplace(loc=0.0, scale=scale, size=P)
            noisy_thetas.append(theta_k + eta_k)

        theta_pced = fit_ced_sqr(
            local_thetas=noisy_thetas,
            X1=X1,
            Y1=Y1,
            ns=ns,
            h1=h_1,
        )

        output[f"pced_{eps}"] = theta_pced

    return output


def run_one_cell(K, n, case, tau, g, seed):
    rng = np.random.default_rng(seed)

    squared_errors = {
        method: []
        for method in METHODS
    }

    for rep_id in range(g):
        estimates = one_replication(
            K=K,
            n=n,
            case=case,
            tau=tau,
            rng=rng,
        )

        for method in METHODS:
            squared_errors[method].append(
                mse(estimates[method])
            )

    mse_dict = {
        method: float(np.mean(squared_errors[method]))
        for method in METHODS
    }

    return mse_dict


def main():
    rows = []

    for case in CASES:
        for n in N_VALUES:
            seed = RNG_SEED + case * 10000 + n

            mse_dict = run_one_cell(
                K=K_FIXED,
                n=n,
                case=case,
                tau=TAU,
                g=G,
                seed=seed,
            )

            row = {
                "setting": "homoscedastic",
                "experiment": "vary_n",
                "case": case,
                "case_name": CASE_NAMES[case],
                "K": K_FIXED,
                "n": n,
                "tau": TAU,
                "G": G,
            }

            for method in METHODS:
                row[f"MSE_{method}"] = mse_dict[method]
                row[f"logMSE_{method}"] = float(np.log(mse_dict[method]))

            rows.append(row)

            print(f"Finished: homoscedastic, vary_n, case={case}, n={n}", flush=True)

    df = pd.DataFrame(rows)

    print("\n==============================")
    print("RESULTS: Homoscedastic, vary n")
    print("==============================")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()