"""Section 5.3. Calibration of privacy-aware marginal intervals for DP-CTD-SQR (Table 1)."""

import argparse
import csv
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy import optimize
from scipy.special import ndtr, ndtri, stdtrit

RESULTS = Path(__file__).resolve().parent / "results" / "5_3"
R_PAPER, G_PAPER, SEED = 1500, 3999, 20261222
P, K, TAU, C, BOUND = 4, 10, 0.25, 6., 10.
NS = (300, 600, 1200)
EPS = np.array([0.5, 1., 5.])
LAWS = ("Normal", "t3", "Mixture")
TRUE = np.array([1., -1., 0.5, 2.])
EYE, Z = np.eye(P), ndtri(.975)
QUANT = (ndtri(TAU), stdtrit(3, TAU), optimize.brentq(
    lambda q: .7 * ndtr(q) + .3 * ndtr(q / 3.) - TAU, -30., 30.))


def design(law, n, r, seed):
    """Clip covariates before generating the response, then rescale each (X, Y) pair."""
    seq = np.random.SeedSequence([seed, law, n, r])
    data, noise, sim = (np.random.default_rng(s) for s in seq.spawn(3))
    x = np.clip(data.standard_normal((K, n, P)), -3., 3.)
    if law == 0:
        err = data.standard_normal((K, n))
    elif law == 1:
        err = data.standard_t(3, size=(K, n))
    else:
        err = data.standard_normal((K, n)) * np.where(data.random((K, n)) < .7, 1., 3.)
    y = x @ TRUE + (err - QUANT[law])
    scale = np.maximum(1., np.linalg.norm(x, axis=-1))
    return x / scale[..., None], y / scale, noise, sim


def tuning(n):
    h = 1.5 * (P / n)**.4
    delta = min(1.e-8, n**-2)
    lam = .75 / (n * h * np.expm1(.33 * EPS))
    b = 2. * (max(TAU, 1. - TAU) + C * lam) / (n * .669 * EPS)
    bs = 2. * delta / (.001 * EPS)
    return h, delta, lam, b, bs


def radial(rng, shape):
    """Draw spherical Laplace vectors with uniform directions and Gamma(p, 1) radii."""
    vec = rng.standard_normal(shape + (P,))
    return vec * (rng.gamma(P, size=shape + (1,)) / np.linalg.norm(vec, axis=-1, keepdims=True))


def score(u):
    z = np.clip(u, -1., 1.)
    return .5 - TAU + z * (.75 - .25 * z * z)


def hessian(x, y, beta, h):
    u = (x @ beta - y) / h
    return (x.T * np.maximum(1. - u * u, 0.)) @ x * (.75 / (len(y) * h))


def fit(x, y, h, start, lam=0., offset=None, delta=0.):
    """Constrain only the unpenalized fit to the parameter box."""
    n = len(y)
    if offset is None:
        offset = np.zeros(P)

    def grad(t):
        return (x.T @ score((x @ t - y) / h)) / n + lam * t + offset

    def jac(t):
        return hessian(x, y, t, h) + lam * EYE

    def loss_grad(t):
        u = (x @ t - y) / h
        z = np.clip(u, -1., 1.)
        val = h * np.mean(u * score(u) + .1875 * (1. - z * z)**2)
        return val + .5 * lam * (t @ t) + offset @ t, grad(t)

    def solve(t):
        return optimize.root(grad, t, jac=jac, method="hybr",
                             options={"xtol": 1.e-11, "maxfev": 120}).x

    def residual(t):
        if lam:
            # Check the gradient norm relative to the tolerance lambda * delta.
            return np.linalg.norm(grad(t)) / (lam * delta)
        return np.linalg.norm(np.clip(t - grad(t), -BOUND, BOUND) - t) / 1.e-8

    t = solve(start)
    ratio = residual(t)
    if np.isfinite(ratio) and ratio <= 1 and (lam or np.max(abs(t)) <= BOUND):
        return t, ratio, 0
    # Retry the same replication if the residual or the box constraint fails.
    opt = optimize.minimize(loss_grad, start, jac=True, method="L-BFGS-B",
                            bounds=None if lam else [(-BOUND, BOUND)] * P,
                            options={"ftol": 1.e-15, "gtol": 1.e-12,
                                     "maxiter": 500, "maxls": 50})
    t = opt.x
    if lam or np.max(abs(t)) < BOUND - 1.e-6:
        alt = solve(t)
        if (lam or np.max(abs(alt)) <= BOUND) and residual(alt) < residual(t):
            t = alt
    ratio = residual(t)
    if not np.isfinite(ratio) or ratio > 1:
        raise ArithmeticError(("unresolved fit", n, lam, ratio))
    return t, ratio, 1


def box_qp(mat, rhs):
    """Select the minimum-norm stationary point over all faces of the box."""
    candidates = []
    for side in itertools.product((-1, 0, 1), repeat=P):
        t = BOUND * np.array(side, dtype=float)
        free = np.where(t == 0)[0]
        if free.size:
            t[free] = np.linalg.pinv(mat[np.ix_(free, free)], rcond=1.e-13) @ (rhs - mat @ t)[free]
        g = mat @ t - rhs
        if np.max(abs(t)) <= BOUND + 1.e-9 and np.max(abs(np.clip(t - g, -BOUND, BOUND) - t)) < 1.e-8:
            candidates.append(t)
    if not candidates:
        raise ArithmeticError("no stationary point in box")
    return min(candidates, key=lambda v: v @ v)


def aggregate(x1, y1, anchors, h):
    """Evaluate the Hessians at the anchors using only the central sample."""
    u = (anchors @ x1.T - y1) / h
    xx = (x1[:, :, None] * x1[:, None, :]).reshape(len(y1), -1)
    H = ((.75 / (len(y1) * h)) * np.maximum(1. - u * u, 0.) @ xx).reshape(-1, K, P, P)
    A = H.mean(axis=1)
    d = (H @ anchors[..., None])[..., 0].mean(axis=1)
    points, qps = [], 0
    for a, rhs in zip(A, d):
        t = np.linalg.solve(a, rhs) if np.linalg.eigvalsh(a)[0] > 1.e-12 else None
        if t is None or np.max(abs(t)) > BOUND:
            t = box_qp(a, rhs)
            qps += 1
        if np.max(abs(np.clip(t - (a @ t - rhs), -BOUND, BOUND) - t)) > 1.e-7:
            raise ArithmeticError("aggregation KKT residual too large")
        points.append(t)
    return np.array(points), qps


def central_covariance(x, y, t0, penal, h, lam):
    """Compute the sampling covariance on the estimator scale, including the factor 1/n."""
    n = len(y)
    theta = np.vstack((t0, penal))
    A = np.array([hessian(x, y, t, h) for t in theta]) + np.r_[0., lam][:, None, None] * EYE
    w, V = np.linalg.eigh(A)
    J = (V / np.maximum(w[:, None, :], n**-2)) @ V.transpose(0, 2, 1)
    u = (theta @ x.T - y) / h
    base = score(u)
    adjust = lam[:, None] * (C * np.clip(y, -1., 1.))
    U = (x * base[0, :, None]) @ J[0]
    v = (x * (base[1:] - adjust)[..., None]) @ J[1:]
    v0 = (x * ((u[1:] >= 0) - TAU - adjust)[..., None]) @ J[1:]

    def S(rows):
        centered = rows - rows.mean(axis=1, keepdims=True)
        return centered.transpose(0, 2, 1) @ centered / (n - 1)

    D = (S(U - (K - 1) / K * v) + (K - 1) / K**2 * S(v0)) / n
    return D, J[1:], int((w < n**-2).sum())


def intervals(D, J, b, bs, rng, G):
    """Compare three marginal intervals at the same perturbed estimate."""
    base = np.diagonal(D, axis1=-2, axis2=-1)
    extra = (P + 1) * (K - 1) / K**2 * (b[:, None]**2 * (J * J).sum(-1) + bs[:, None]**2)
    s0, s = np.sqrt(base), np.sqrt(base + extra)

    # For balanced sites, the sum of Laplace vectors has a normal-gamma mixture law.
    # Each vector is sqrt(2T) Z with T ~ Gamma((p+1)/2, 1) and Z ~ N(0, I).
    scales = np.sqrt(2. * rng.gamma((K - 1) * (P + 1) / 2., size=(2, G)))
    z0, ze, zs = rng.standard_normal((3, P, G))
    w, V = np.linalg.eigh(D)
    if w.min() < -1.e-12:
        raise ArithmeticError("D is not positive semidefinite")
    # A symmetric square root removes ambiguity in eigenvector signs.
    L = (V * np.sqrt(np.maximum(w, 0.))[:, None, :]) @ V.transpose(0, 2, 1)
    zeta = L @ z0 - (b[:, None, None] / K) * (J @ (ze * scales[0])) + (bs[:, None, None] / K) * (zs * scales[1])
    # The empirical 95th percentile is order statistic 3800 when G = 3999.
    ix = int(np.ceil(.95 * G)) - 1
    hw = np.partition(abs(zeta), ix, axis=-1)[..., ix]
    return s0, s, hw


def one(law, n, r, seed, G):
    x, y, rng, sim = design(law, n, r, seed)
    h, delta, lam, b, bs = tuning(n)
    q = C * (x * np.clip(y, -1., 1.)[..., None]).mean(axis=1)
    # Pair standardized draws across budgets in the simulation.
    eta, nu = radial(rng, (2, K))
    eta[0] = nu[0] = 0.
    start = np.linalg.solve(x.transpose(0, 2, 1) @ x, x.transpose(0, 2, 1) @ y[..., None])[..., 0]
    t0, _, retry = fit(x[0], y[0], h, start[0])
    offset = b[:, None, None] * eta - lam[:, None, None] * q
    penal = np.empty_like(offset)
    worst = 0.
    for d in range(len(EPS)):
        for k in range(K):
            penal[d, k], ratio, tries = fit(x[k], y[k], h, start[k], lam[d], offset[d, k], delta)
            worst = max(worst, ratio)
            retry += tries
    anchors = t0 + (penal - penal[:, :1]) + bs[:, None, None] * nu
    theta, qps = aggregate(x[0], y[0], anchors, h)
    D, J, floors = central_covariance(x[0], y[0], t0, penal[:, 0], h, lam)
    s0, s, hw = intervals(D, J, b, bs, sim, G)
    return np.stack((theta, s0, s, hw), axis=-1), (worst, retry, qps, floors)


def block(args):
    law, n, lo, hi, seed, G = args
    results = [one(law, n, r, seed, G) for r in range(lo, hi)]
    return law, n, lo, hi, np.stack([a for a, _ in results]), np.array([b for _, b in results])


def experiment(out, R, G, seed, workers):
    arr = np.empty((len(LAWS), len(NS), R, len(EPS), P, 4))
    diag = np.empty((len(LAWS), len(NS), R, 4))
    jobs = [(e, n, lo, min(lo + 10, R), seed, G)
            for e in range(len(LAWS)) for n in NS for lo in range(0, R, 10)]
    start = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for e, n, lo, hi, a, flags in (pool.map(block, jobs) if pool else map(block, jobs)):
            idx = NS.index(n)
            arr[e, idx, lo:hi] = a
            diag[e, idx, lo:hi] = flags
            if hi == R:
                print(LAWS[e], "n =", n, "R =", R, "elapsed %.1f s" % (time.perf_counter() - start), flush=True)
    finally:
        if pool:
            pool.shutdown()
    if not np.isfinite(arr).all() or not np.isfinite(diag).all() or diag[..., 0].max() > 1.:
        raise ArithmeticError("simulation failed checks")
    np.savez_compressed(out / "replications.npz", draws=arr, diagnostics=diag, G=G, seed=seed,
                        laws=LAWS, ns=NS, eps=EPS, truth=TRUE, tau=TAU, K=K,
                        fields=["theta", "s0", "s", "critical_radius"],
                        checks=["max_residual_ratio", "retries", "box_qp", "floors"],
                        numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0])
    return out / "replications.npz"


def summarize_cell(a, meta, j=None):
    """Estimate each coefficient SD across replications before averaging across coefficients."""
    theta, s0, s, hw = np.moveaxis(a, -1, 0)
    err = theta - TRUE
    R = len(theta)
    subset = slice(None) if j is None else slice(j, j + 1)

    def mean(v):
        return float(v[..., subset].mean())

    def mcse(v):
        return float(v.std(ddof=1) / np.sqrt(R))

    rec = dict(meta)
    if j is not None:
        rec["coefficient"] = j + 1
        rec["bias"] = mean(err)
    rec.update(ESD=mean(theta.std(axis=0, ddof=1)), ASE0=mean(s0), ASE=mean(s))
    rec["ASE_over_ESD"] = rec["ASE"] / rec["ESD"]
    cover, lengths = {}, {}
    for tag, radius in [("0", Z * s0), ("N", Z * s), ("", hw)]:
        # Estimate Monte Carlo errors across replications to allow dependent coefficients.
        cover[tag] = 100. * (abs(err[:, subset]) <= radius[:, subset]).mean(axis=1)
        lengths[tag] = 2. * radius[:, subset].mean(axis=1)
        rec["CP" + tag] = float(cover[tag].mean())
        rec["AL" + tag] = float(lengths[tag].mean())
        rec["MCSE_CP" + tag] = mcse(cover[tag])
        rec["MCSE_AL" + tag] = mcse(lengths[tag])
    for tag in ("0", "N"):
        for name, v in [("CP", cover), ("AL", lengths)]:
            diff = v[""] - v[tag]
            rec[name + "_minus_" + tag] = float(diff.mean())
            rec["paired_MCSE_" + name + "_minus_" + tag] = mcse(diff)
    return rec


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def report(archive, out):
    with np.load(archive, allow_pickle=False) as data:
        a, diag = data["draws"], data["diagnostics"]
        R, G, seed = a.shape[2], int(data["G"]), int(data["seed"])
        for key, expected in (("laws", LAWS), ("ns", NS), ("eps", EPS), ("truth", TRUE),
                              ("tau", TAU), ("K", K)):
            if not np.array_equal(data[key], expected):
                raise ValueError("incompatible archive field " + key)
        versions = {key: str(data[key]) for key in ("python", "numpy", "scipy")}
    if (a.shape != (len(LAWS), len(NS), R, len(EPS), P, 4) or not np.isfinite(a).all()
            or (a[..., 2] < a[..., 1]).any() or (a[..., 1:] < 0).any()
            or not np.isfinite(diag).all() or diag[..., 0].max() > 1.):
        raise ValueError("invalid replicate data")
    rows, coef = [], []
    for e, law in enumerate(LAWS):
        for i, n in enumerate(NS):
            for d, eps in enumerate(EPS):
                meta = dict(law=law, n=n, epsilon=eps, K=K, tau=TAU, R=R, G=G, seed=seed)
                arr = a[e, i, :, d]
                rows.append(summarize_cell(arr, meta))
                coef.extend(summarize_cell(arr, meta, j) for j in range(P))
    write_csv(out / "summary.csv", rows)
    write_csv(out / "by_coefficient.csv", coef)
    checks = dict(R=R, G=G, seed=seed, versions=versions, K=K, p=P, tau=TAU,
                  C=C, budget_fractions=[.33, .669, .001], bandwidth_factor=1.5,
                  theta_bound=BOUND, design="constant scale before row transformation",
                  num_datasets=len(LAWS) * len(NS) * R, num_DP_estimates=len(rows) * R,
                  num_penalized_fits=len(rows) * R * K, num_rows=len(rows),
                  max_residual_ratio=float(diag[..., 0].max()), retries=int(diag[..., 1].sum()),
                  box_fallbacks=int(diag[..., 2].sum()), eigenvalues_floored=int(diag[..., 3].sum()),
                  max_abs_CP_gap_N_pp=max(abs(row["CP_minus_N"]) for row in rows),
                  min_CP=min(row["CP"] for row in rows), max_CP=max(row["CP"] for row in rows),
                  min_individual_CP=min(row["CP"] for row in coef),
                  max_individual_CP=max(row["CP"] for row in coef))
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print("law       n   eps   100ESD  100ASE0  100ASE    CP_S    CP_N   CP_Sim  AL_Sim")
    for row in rows:
        print("%-8s %4d %4g   %6.3f   %6.3f  %6.3f   %5.2f   %5.2f    %5.2f   %.3f" %
              (row["law"], row["n"], row["epsilon"], 100 * row["ESD"], 100 * row["ASE0"],
               100 * row["ASE"], row["CP0"], row["CPN"], row["CP"], row["AL"]))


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
