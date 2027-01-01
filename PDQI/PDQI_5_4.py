"""Section 5.4. Estimation accuracy and coverage under two error scales (Tables 2 and 3)."""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy import optimize, stats
from scipy.special import ndtr, ndtri

RESULTS = Path(__file__).resolve().parent / "results" / "5_4"
R_PAPER, G_PAPER = 1500, 3999
SEED, PHASE = 2026121965, 31
P, K, N_LOCAL = 4, 10, 500
N = K * N_LOCAL
TRUE = np.array([1., -1., .5, 2.])
TAUS = (.25, .50, .75)
EPS = np.array([.5, 1., 5.])
C, BOUND = 6., 10.
H = 1.5 * (P / N_LOCAL)**.4
DELTA = min(1.e-8, N_LOCAL**-2)
LAM = .75 / (N_LOCAL * H * np.expm1(.33 * EPS))
BS = 2. * DELTA / (.001 * EPS)
EYE = np.eye(P)
SCALES = ("Constant", "Bounded")
LAWS = ("Gaussian", "t3", "Mixture")
METHODS = ("GSQR", "CSL-SQR", "CEN-SQR", "AVG-SQR", "OH-SQR", "CTD-SQR",
           "DP-CTD-SQR (eps=0.5)", "DP-CTD-SQR (eps=1)", "DP-CTD-SQR (eps=5)")
# Report intervals for CTD-SQR and the three privacy budgets.
CI_METHODS = METHODS[5:]
QUANT = np.array([[stats.norm.ppf(t) for t in TAUS],
                  [stats.t.ppf(t, 3) for t in TAUS],
                  [optimize.brentq(lambda u: .7 * ndtr(u) + .3 * ndtr(u / 3.) - t, -25., 25.)
                   for t in TAUS]])


def generate(d, e, t, r, seed):
    """Use separate streams for data, perturbations and interval simulation."""
    stream = np.random.SeedSequence([seed, PHASE, N_LOCAL, K, d, e, t, r])
    data, noise, sim = [np.random.default_rng(s) for s in stream.spawn(3)]
    x = np.clip(data.normal(size=(K, N_LOCAL, P)), -3., 3.)
    if e == 0:
        xi = data.normal(size=(K, N_LOCAL))
    elif e == 1:
        xi = data.standard_t(3, size=(K, N_LOCAL))
    else:
        xi = data.normal(size=(K, N_LOCAL)) * np.where(data.random((K, N_LOCAL)) < .7, 1., 3.)
    if d == 0:
        scale = 1.
    elif d == 1:
        scale = 1. + .5 * np.tanh(x[:, :, 0])
    else:
        raise ValueError("Unknown error scale.")
    y = x @ TRUE + scale * (xi - QUANT[e, t])
    # Rescale X and Y together. Only the penalty center uses the clipped response.
    divisor = np.maximum(1., np.linalg.norm(x, axis=-1))
    return x / divisor[..., None], y / divisor, noise, sim


def spherical(rng):
    """Draw two independent spherical Laplace arrays with zero noise at the center."""
    z = rng.normal(size=(2, K, P))
    z = z / np.linalg.norm(z, axis=-1, keepdims=True) * rng.gamma(P, size=(2, K, 1))
    z[:, 0] = 0.
    return z


def score(u, tau):
    """Evaluate the integrated Epanechnikov kernel minus the quantile level."""
    z = np.clip(u, -1., 1.)
    return .5 - tau + z * (.75 - .25 * z * z)


def gram(x):
    return (x[..., :, None] * x[..., None, :]).reshape(x.shape[:-1] + (P * P,))


def hessian(x, y, theta):
    u = (x @ theta - y) / H
    return (x.T * np.maximum(1. - u * u, 0.)) @ x * (.75 / (len(y) * H))


def fallback(x, y, start, tau, lam, offset):
    """Refit a single objective, applying the box constraint only to ordinary SQR."""
    m = len(y)

    def grad(beta):
        return (x.T @ score((x @ beta - y) / H, tau)) / m + lam * beta + offset

    def jac(beta):
        return hessian(x, y, beta) + lam * EYE

    if lam > 0:
        fit = optimize.root(grad, start, jac=jac, method="hybr", options={"xtol": 1.e-12})
        b = fit.x
        if not np.isfinite(b).all() or np.linalg.norm(grad(b)) > lam * DELTA:
            b = optimize.least_squares(grad, start, jac=jac, ftol=1.e-15, gtol=1.e-15,
                                       xtol=1.e-15, max_nfev=400).x
    else:
        def loss_grad(beta):
            u = (x @ beta - y) / H
            v = np.clip(u, -1., 1.)
            obj = H * np.mean(u * score(u, tau) + 3. / 16. * (1. - v * v)**2)
            return obj, grad(beta)
        b = optimize.minimize(loss_grad, np.clip(start, -BOUND, BOUND),
                              method="L-BFGS-B", jac=True, bounds=[(-BOUND, BOUND)] * P,
                              options={"gtol": 1.e-11, "ftol": 1.e-15,
                                       "maxiter": 500, "maxls": 60}).x
        if np.max(abs(b)) < BOUND - 1.e-6:
            alt = optimize.root(grad, b, jac=jac, options={"xtol": 1.e-12}).x
            if np.max(np.abs(alt)) <= BOUND and np.linalg.norm(grad(alt)) < np.linalg.norm(grad(b)):
                b = alt
    return b


def solve_batch(x, y, start, tau, lambdas, offsets):
    """Solve local SQR objectives with Newton steps and backtracking at each site."""
    count, m, _ = x.shape
    L = lambdas[None, :, None]
    target = np.where(lambdas > 0, .4 * DELTA * lambdas, 1.e-11)
    xt = x.transpose(0, 2, 1)
    xx = gram(x)
    beta = np.broadcast_to(start[:, None, :], offsets.shape).copy()

    def evaluate(b):
        u = (b @ xt - y[:, None, :]) / H
        return u, score(u, tau) @ x / m + L * b + offsets

    for _ in range(60):
        u, g = evaluate(beta)
        active = np.linalg.norm(g, axis=-1) > target[None, :]
        if not active.any():
            break
        matrices = (np.maximum(1. - u * u, 0.) @ xx).reshape(count, -1, P, P) * (.75 / (m * H))
        matrices += L[..., None] * EYE
        try:
            step = np.linalg.solve(matrices[active], g[active, :, None])[..., 0]
        except np.linalg.LinAlgError:
            break
        sites, cols = np.nonzero(active)
        slope = (g[active] * step).sum(axis=-1)
        rate = np.ones(len(step))
        check = np.flatnonzero((step * step).sum(axis=1) > 1.e-6)
        for _ in range(35):
            if not check.size:
                break
            i, j = sites[check], cols[check]
            cand = beta[i, j] - rate[check, None] * step[check]
            # Check the directional derivative at the proposed step using local data.
            if len(check) > 4:
                trial = beta.copy()
                trial[i, j] = cand
                g2 = evaluate(trial)[1][i, j]
            else:
                u2 = (np.einsum("bp,bnp->bn", cand, x[i]) - y[i]) / H
                g2 = np.einsum("bn,bnp->bp", score(u2, tau), x[i]) / m
                g2 += lambdas[j, None] * cand + offsets[i, j]
            check = check[(g2 * step[check]).sum(1) < -.1 * slope[check]]
            rate[check] *= .5
        beta[active] -= rate[:, None] * step

    _, g = evaluate(beta)
    norms = np.linalg.norm(g, axis=-1)
    redo = ((norms > np.where(lambdas > 0., DELTA * lambdas, 1.e-8))
            | ~np.isfinite(norms) | ~np.isfinite(beta).all(axis=-1))
    redo[:, 0] |= np.max(np.abs(beta[:, 0]), axis=-1) > BOUND
    for i, j in zip(*np.where(redo)):
        beta[i, j] = fallback(x[i], y[i], start[i], tau, lambdas[j], offsets[i, j])
    if redo.any():
        _, g = evaluate(beta)

    b = beta[:, 0]
    kkt = np.max(np.abs(np.clip(b - g[:, 0], -BOUND, BOUND) - b))
    worst = 0.
    if len(lambdas) > 1:
        worst = float(np.max(np.linalg.norm(g[:, 1:], axis=-1) / (lambdas[1:] * DELTA)))
    if not (np.isfinite(beta).all() and kkt <= 1.e-6 and worst <= 1.):
        raise ArithmeticError(("SQR residual check failed", kkt, worst))
    return beta, worst, int(redo.sum())


def inverse(A):
    """Floor eigenvalues at the inverse squared local sample size before inversion."""
    w, Q = np.linalg.eigh(A)
    return (Q / np.maximum(w[..., None, :], N_LOCAL**-2)) @ Q.swapaxes(-1, -2), int((w < N_LOCAL**-2).sum())


def box_solution(A, rhs):
    """Enumerate box faces to find the minimum-norm constrained solution."""
    cand = []
    for face in product((-1, 0, 1), repeat=P):
        b = BOUND * np.array(face, dtype=float)
        free = np.flatnonzero(b == 0)
        if free.size:
            b[free] = np.linalg.pinv(A[np.ix_(free, free)], rcond=1.e-13) @ (rhs - A @ b)[free]
        g = A @ b - rhs
        if np.max(abs(b)) <= BOUND + 1.e-8 and np.max(abs(np.clip(b - g, -BOUND, BOUND) - b)) < 1.e-7:
            cand.append(b)
    if not cand:
        raise ArithmeticError("No stationary point of the aggregation objective")
    return min(cand, key=lambda x: x @ x)


def aggregate(anchors, matrices):
    A = matrices.mean(1)
    rhs = np.einsum("akij,akj->ai", matrices, anchors) / K
    ok = np.linalg.eigvalsh(A)[:, 0] > 1.e-12
    est = np.empty_like(rhs)
    est[ok] = np.linalg.solve(A[ok], rhs[ok, :, None])[..., 0]
    ok[ok] = np.max(np.abs(est[ok]), axis=1) <= BOUND
    for i in np.flatnonzero(~ok):
        est[i] = box_solution(A[i], rhs[i])
    g = (A @ est[..., None])[..., 0] - rhs
    if not np.max(abs(np.clip(est - g, -BOUND, BOUND) - est)) <= 1.e-7:
        raise ArithmeticError("Failed aggregation KKT check")
    return est, int((~ok).sum())


def interval_radii(x, y, tau, center, ctd, b, sim, G):
    """Compute marginal interval half-widths from the central sample."""
    m = len(y)
    Jctd, floors = inverse(hessian(x, y, ctd))
    cov = tau * (1. - tau) / N * (Jctd @ (x.T @ x / m) @ Jctd)
    plain = ndtri(.975) * np.sqrt(np.diag(cov))

    # The first fit is ordinary SQR. The next three are unperturbed penalized fits.
    ll = np.r_[0., LAM]
    mat = np.stack([hessian(x, y, z) for z in center]) + ll[:, None, None] * EYE
    J, count = inverse(mat)
    u = (center @ x.T - y) / H
    q = C * np.clip(y, -1., 1.)
    scores = (score(u, tau) - ll[:, None] * q)[:, :, None] * x
    raw = ((u[1:] >= 0.) - tau - LAM[:, None] * q)[:, :, None] * x
    infl = (scores - scores.mean(1, keepdims=True)) @ J
    v0 = (raw - raw.mean(1, keepdims=True)) @ J[1:]
    # Retain the covariance of the two central fits on the estimator scale.
    d_diag = (((infl[:1] - (K - 1) / K * infl[1:])**2).sum(1)
              + (K - 1) / K**2 * (v0 * v0).sum(1)) / (m * (m - 1))
    j2 = (J[1:] * J[1:]).sum(-1)
    # For marginal intervals, add the gamma shapes of the K - 1 external sites.
    mixing = sim.gamma((K - 1) * (P + 1) / 2., size=(2, G))
    z2 = sim.standard_normal((P, G))**2
    sq = d_diag[..., None] + 2. / K**2 * ((b[:, None]**2 * j2)[..., None] * mixing[0]
                                      + (BS**2)[:, None, None] * mixing[1])
    sq *= z2
    # For G = 3999 the 95th percentile is the 3800th order statistic.
    rank = int(np.ceil(.95 * G)) - 1
    sq.partition(rank, axis=-1)
    return np.vstack([plain, np.sqrt(sq[..., rank])]), floors + count


def one(d, e, t, r, seed, G):
    tau = TAUS[t]
    x, y, rng, sim = generate(d, e, t, r, seed)
    x1, y1 = x[0], y[0]
    X, Y = x.reshape(-1, P), y.reshape(-1)
    # Local least squares initializes the solver. The penalty center is q_k.
    start = np.stack([np.linalg.lstsq(xx, yy, rcond=None)[0] for xx, yy in zip(x, y)])
    q = np.einsum("kni,kn->ki", x, C * np.clip(y, -1., 1.)) / N_LOCAL
    eta, nu = spherical(rng)
    b = 2. * (max(tau, 1. - tau) + C * LAM) / (N_LOCAL * .669 * EPS)
    offsets = np.zeros((K, 4, P))
    # Use common random numbers and calibrate each budget separately.
    offsets[:, 1:] = b[None, :, None] * eta[:, None, :] - LAM[None, :, None] * q[:, None, :]
    fits, ratio, retries = solve_batch(x, y, start, tau, np.r_[0., LAM], offsets)
    local = fits[:, 0]
    cen, avg = local[0], local.mean(axis=0)

    global_fit, _, extra = solve_batch(X[None], Y[None], avg[None], tau,
                                       np.zeros(1), np.zeros((1, 1, P)))
    pooled = global_fit[0, 0]
    # Take one projected Newton step using the pooled gradient and central Hessian.
    J, floors = inverse(hessian(x1, y1, cen))
    csl = np.clip(cen - J @ (X.T @ score((X @ cen - Y) / H, tau) / N), -BOUND, BOUND)

    # OH uses local Hessians. CTD evaluates all Hessians at the center.
    u = (np.einsum("kni,ki->kn", x, local) - y) / H
    oh_H = (x.transpose(0, 2, 1) * (.75 / (N_LOCAL * H) * np.maximum(0., 1. - u * u))[:, None, :]) @ x
    anchors = fits.transpose(1, 0, 2).copy()
    # Correct the perturbed anchors before evaluating the central Hessians.
    anchors[1:] = cen + (anchors[1:] - anchors[1:, :1]) + BS[:, None, None] * nu
    if not np.array_equal(anchors[:, 0], np.broadcast_to(cen, (4, P))):
        raise ArithmeticError("The center must not be perturbed")
    uc = (anchors @ x1.T - y1) / H
    central_H = (np.maximum(0., 1. - uc * uc) @ gram(x1) * (.75 / (N_LOCAL * H))).reshape(4, K, P, P)
    agg, qp = aggregate(np.concatenate((local[None], anchors)),
                        np.concatenate((oh_H[None], central_H)))
    # Aggregate in the order OH, CTD, and DP-CTD at each budget.
    theta = np.vstack((pooled, csl, cen, avg, agg))
    half, fl = interval_radii(x1, y1, tau, fits[0], theta[5], b, sim, G)
    return theta - TRUE, half, (ratio, retries + extra, qp, floors + fl)


def batch(job):
    d, e, t, lo, hi, seed, G = job
    output = []
    for r in range(lo, hi):
        try:
            output.append(one(d, e, t, r, seed, G))
        except Exception as ex:
            raise RuntimeError("Failed in (scale,law,tau_index,r)=" + str((d, e, t, r))) from ex
    err, hw, checks = zip(*output)
    return d, e, t, lo, hi, np.stack(err), np.stack(hw), np.array(checks)


def experiment(out, R, G, seed, workers):
    """Collect independent replication blocks in a fixed order."""
    shape = (len(SCALES), len(LAWS), len(TAUS), R)
    cells = list(product(*(range(n) for n in shape[:3])))
    jobs = [(d, e, t, i, min(i + 10, R), seed, G)
            for d, e, t in cells for i in range(0, R, 10)]
    errors = np.empty(shape + (len(METHODS), P))
    widths = np.empty(shape + (len(CI_METHODS), P))
    flags = np.empty(shape + (4,))
    start = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for d, e, t, lo, hi, err, hw, chk in (pool.map(batch, jobs) if pool else map(batch, jobs)):
            errors[d, e, t, lo:hi] = err
            widths[d, e, t, lo:hi] = hw
            flags[d, e, t, lo:hi] = chk
            if hi == R:
                print(f"[{9*d+3*e+t+1:02d}/{len(cells)}]", SCALES[d], LAWS[e], "tau =", TAUS[t],
                      "R =", R, "elapsed %.1f s" % (time.perf_counter() - start), flush=True)
    finally:
        if pool:
            pool.shutdown()
    if not (np.isfinite(errors).all() and np.isfinite(widths).all() and (widths > 0.).all()
            and np.isfinite(flags).all() and flags[..., 0].max() <= 1.):
        raise ArithmeticError("Replications did not pass the final checks")
    archive = out / "replications.npz"
    np.savez_compressed(archive, errors=errors, halfwidths=widths, checks=flags,
                        scale=SCALES, law=LAWS, tau=TAUS, methods=METHODS,
                        interval_methods=CI_METHODS, truth=TRUE, K=K, n=N_LOCAL, h=H,
                        eps=EPS, C=C, G=G, R=R, seed=seed, phase=PHASE,
                        diagnostics=["max_residual_ratio", "retries", "box_qp", "floors"],
                        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__)
    return archive


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_se(a):
    """Average settings equally and estimate Monte Carlo variance within each setting."""
    if a.ndim != 2:
        raise ValueError("Expect a cell-by-replication matrix")
    cells, R = a.shape
    return float(a.mean()), float(np.sqrt(a.var(axis=1, ddof=1).sum() / R) / cells)


def summarize(scale, law, tau, err, hw, G):
    # Sum squared errors over coefficients, but average coverage and length.
    cells, R = err.shape[:2]
    info = dict(scale=scale, law=law, tau=tau, R=R, G=G, K=K, n=N_LOCAL, cells=cells)
    loss = 1.e3 * np.sum(err * err, axis=-1)
    hit = 100. * (np.abs(err[:, :, 5:]) <= hw)
    length = 2. * hw
    output, coef, paired = [], [], []
    for i, method in enumerate(METHODS):
        mse, mse_se = mean_se(loss[:, :, i])
        rec = dict(**info, method=method, MSE_x1000=mse, MCSE_MSE_x1000=mse_se,
                   CP_percent="", MCSE_CP_pp="", AL="", MCSE_AL="")
        if i >= 5:
            # Average the four dependent coverage indicators within each replication first.
            cp = hit[:, :, i - 5]
            al = length[:, :, i - 5]
            rec["CP_percent"], rec["MCSE_CP_pp"] = mean_se(cp.mean(axis=-1))
            rec["AL"], rec["MCSE_AL"] = mean_se(al.mean(axis=-1))
            for j in range(P):
                prob, prob_se = mean_se(cp[:, :, j])
                avg, avg_se = mean_se(al[:, :, j])
                coef.append(dict(**info, method=method, coefficient=j + 1,
                                 CP_percent=prob, MCSE_CP_pp=prob_se, AL=avg, MCSE_AL=avg_se))
        output.append(rec)
    for i, comp in ((5, 1), (5, 3), (5, 4), (8, 1), (6, 5), (7, 5), (8, 5)):
        # Pair losses from the same sample and partition.
        diff, se = mean_se(loss[:, :, i] - loss[:, :, comp])
        base = output[comp]["MSE_x1000"]
        paired.append(dict(**info, method=METHODS[i], comparator=METHODS[comp],
                           difference_x1000=diff, paired_MCSE_x1000=se,
                           reduction_percent=(-100. * diff / base if base > 0 else "")))
    return output, coef, paired


def wide_row(law, tau, rows):
    line = dict(law=law, tau=tau)
    for m in rows:
        line[m["method"] + "_MSE_x1000"] = m["MSE_x1000"]
    for m in rows[5:]:
        line[m["method"] + "_CP_pct"] = m["CP_percent"]
        line[m["method"] + "_AL"] = m["AL"]
    return line


def report(archive, out):
    """Compute the tables and Monte Carlo diagnostics from saved replications."""
    with np.load(archive, allow_pickle=False) as data:
        for field, expected in (("methods", METHODS), ("interval_methods", CI_METHODS),
                                ("law", LAWS), ("tau", TAUS),
                                ("truth", TRUE), ("K", K), ("n", N_LOCAL),
                                ("C", C), ("eps", EPS), ("phase", PHASE)):
            if not np.array_equal(data[field], expected):
                raise ValueError("Incompatible archive field " + field)
        if not np.isclose(float(data["h"]), H, rtol=1.e-12):
            raise ValueError("Incompatible bandwidth")
        # Use the two designs in Tables 2 and 3, in that order.
        scale_names = data["scale"].tolist()
        if any(scale_names.count(label) != 1 for label in SCALES):
            raise ValueError("The archive must contain both error scales.")
        indices = [scale_names.index(label) for label in SCALES]
        errors, radii, flags = (data[key][indices] for key in ("errors", "halfwidths", "checks"))
        R, G, seed = int(data["R"]), int(data["G"]), int(data["seed"])
        versions = {key: str(data[key]) for key in ("python", "numpy", "scipy")}

    shape = (len(SCALES), len(LAWS), len(TAUS), R)
    if (R < 2 or G < 1 or errors.shape != shape + (len(METHODS), P)
            or radii.shape != shape + (len(CI_METHODS), P) or flags.shape != shape + (4,)
            or not np.isfinite(errors).all() or not np.isfinite(radii).all()
            or not np.isfinite(flags).all() or (radii <= 0).any() or flags[..., 0].max() > 1.):
        raise ValueError("Invalid simulation archive")
    records, by_coef, pairs = [], [], []

    def collect(scale, law, tau, err, hw):
        unit, coef, contrasts = summarize(scale, law, tau,
                                          err.reshape(-1, R, len(METHODS), P),
                                          hw.reshape(-1, R, len(CI_METHODS), P), G)
        records.extend(unit)
        by_coef.extend(coef)
        pairs.extend(contrasts)
        return unit

    all_groups = []
    for d, name in enumerate(SCALES):
        groups, wide = [], []
        for e, t in product(range(3), repeat=2):
            row = collect(name, LAWS[e], TAUS[t], errors[d, e, t], radii[d, e, t])
            groups.append(row)
            wide.append(wide_row(LAWS[e], "%.4f" % TAUS[t], row))
        avg = collect(name, "Equal-weight mean", "all", errors[d], radii[d])
        wide.append(wide_row("Mean", "", avg))
        all_groups.append(groups)
        write_csv(out / f"table{d+2}.csv", wide)
    regular = collect("Constant and Bounded", "Equal-weight mean", "all",
                      errors, radii)
    write_csv(out / "summary.csv", records)
    write_csv(out / "by_coefficient.csv", by_coef)
    write_csv(out / "paired_comparisons.csv", pairs)

    # Each of the 18 combinations receives the same weight.
    mse = np.array([[[unit["MSE_x1000"] for unit in row] for row in groups]
                    for groups in all_groups])
    main = mse.mean(axis=(0, 1))
    quartile = mse[1, [0, 2, 3, 5, 6, 8]]
    checks = dict(
        R=R, G=G, K=K, n=N_LOCAL, p=P, h=H, C=C, delta_n=DELTA, phase=PHASE,
        seed=seed, versions=versions, budgets=EPS.tolist(), split=[.33, .669, .001],
        total_datasets=len(SCALES) * len(LAWS) * len(TAUS) * R,
        max_residual_div_lambda_delta=float(flags[..., 0].max()),
        refits=int(flags[..., 1].sum()), constrained_qp=int(flags[..., 2].sum()),
        eigenvalues_floored=int(flags[..., 3].sum()),
        CTD_beats_CSL_count=int((mse[..., 5] < mse[..., 1]).sum()),
        CTD_MSE_reduction_vs_CSL_pct_by_design=(100 * (1 - mse[..., 5].mean(1) / mse[..., 1].mean(1))).tolist(),
        bounded_quartile_CTD_beats_AVG_count=int((quartile[:, 5] < quartile[:, 3]).sum()),
        bounded_quartile_AVG_CTD_scaled_MSE=quartile[:, [3, 5]].mean(0).tolist(),
        DP_MSE_decreasing_count=int((np.diff(mse[..., 6:], axis=2) < 0.).all(axis=2).sum()),
        DP5_beats_CSL_count=int((mse[..., 8] < mse[..., 1]).sum()),
        DP5_MSE_increase_vs_CTD_pct=float(100 * (main[8] / main[5] - 1)),
        mean_scaled_MSE_CTD_and_DP=main[5:].tolist(),
        mean_CP_CTD_and_DP=[a["CP_percent"] for a in regular[5:]],
        mean_AL_CTD_and_DP=[a["AL"] for a in regular[5:]])
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print("\nMean over the 18 settings")
    print("%-24s %11s %10s %10s" % ("Estimator", "1000*MSE", "CP (%)", "AL"))
    for item in regular:
        tail = "" if item["AL"] == "" else "%10.2f %10.4f" % (item["CP_percent"], item["AL"])
        print("%-24s %11.4f %s" % (item["method"], item["MSE_x1000"], tail))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--reps", type=int, default=R_PAPER, help="Replications per setting")
    parser.add_argument("--draws", type=int, default=G_PAPER, help="Draws per simulated interval")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, help="Output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Run 10 replications and 399 draws")
    mode.add_argument("--from-npz", type=Path, help="Summarize saved replications")
    args = parser.parse_args(argv)
    if args.quick:
        args.reps, args.draws = 10, 399
    if args.workers < 1 or args.reps < 2 or args.draws < 1 or args.seed < 0:
        parser.error("Require workers >= 1, reps >= 2, draws >= 1 and seed >= 0.")
    label = "run"
    if args.from_npz:
        if not args.from_npz.is_file():
            parser.error("Supply an existing replications.npz using --from-npz.")
        label = "summarize"
    elif args.quick:
        label = "quick"
    elif (args.reps, args.draws, args.seed) != (R_PAPER, G_PAPER, SEED):
        label = "custom"
    out = args.out or RESULTS / label
    out.mkdir(parents=True, exist_ok=True)
    archive = args.from_npz or experiment(out, args.reps, args.draws, args.seed, args.workers)
    report(archive, out)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
