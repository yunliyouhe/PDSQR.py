"""Section 5.8. Communication counts and single-threaded estimation times (Table 6)."""

import argparse
import csv
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy import optimize, stats
from scipy.special import ndtr
from threadpoolctl import threadpool_limits, threadpool_info

RESULTS = Path(__file__).resolve().parent / "results" / "5_8"
R_TIME = 100
SEED = 2026122468
TRUE = np.array([1., -1., .5, 2.])
P = len(TRUE)
TAUS = (.25, .5, .75)
EPS = np.array([.5, 1., 5.])
C, BOUND = 6., 10.
EYE = np.eye(P)
SCALES = ("Constant", "Bounded")
LAWS = ("Gaussian", "t3", "Mixture")
METHODS = ("GSQR", "CSL", "CEN", "AVG", "OH", "CTD", "DP0.5", "DP1", "DP5")
SIZES = ((50, 500), (80, 800))
CELLS = tuple(product(range(2), range(3), range(3)))
WARMUPS = 3


def configure(k, n):
    global K, N_LOCAL, N, H, DELTA
    K, N_LOCAL, N = k, n, k * n
    H = 1.5 * (P / n)**.4
    DELTA = min(1.e-8, n**-2)


configure(*SIZES[0])
QUANT = np.array([[stats.norm.ppf(t) for t in TAUS],
                  [stats.t.ppf(t, 3) for t in TAUS],
                  [optimize.brentq(lambda u: .7 * ndtr(u) + .3 * ndtr(u / 3.) - t, -25., 25.)
                   for t in TAUS]])


def generate(d, e, t, r, seed=SEED, warmup=False):
    """Share the data across timings and generate perturbations from a separate stream."""
    stream = np.random.SeedSequence([seed, int(warmup), N_LOCAL, K, d, e, t, r])
    data_seed, noise_seed = stream.spawn(2)
    data = np.random.default_rng(data_seed)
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
        raise ValueError("Only the two main designs are used.")
    y = x @ TRUE + scale * (xi - QUANT[e, t])
    # Rescale X and Y together. Only the penalty center uses the clipped response.
    divisor = np.maximum(1., np.linalg.norm(x, axis=-1))
    return x / divisor[..., None], y / divisor, noise_seed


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
    """Solve one timed method or budget at a time using Newton steps with backtracking."""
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
    penalized = lambdas[0] > 0
    if not penalized:
        redo[:, 0] |= np.max(np.abs(beta[:, 0]), axis=-1) > BOUND
    for i, j in zip(*np.where(redo)):
        beta[i, j] = fallback(x[i], y[i], start[i], tau, lambdas[j], offsets[i, j])
    if redo.any():
        _, g = evaluate(beta)

    # Only ordinary SQR has a box constraint.
    if penalized:
        kkt = 0.
        worst = float(np.max(np.linalg.norm(g[:, 0], axis=-1) / (lambdas[0] * DELTA)))
    else:
        b = beta[:, 0]
        kkt = np.max(np.abs(np.clip(b - g[:, 0], -BOUND, BOUND) - b))
        worst = 0.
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


def initial(x, y):
    return np.stack([np.linalg.lstsq(xx, yy, rcond=None)[0] for xx, yy in zip(x, y)])


def fit(x, y, tau, start=None, lam=0., shift=None):
    if start is None:
        start = initial(x, y)
    if shift is None:
        shift = np.zeros((len(x), P))
    b, ratio, retry = solve_batch(x, y, start, tau, np.array([lam]), shift[:, None, :])
    return b[:, 0, :], ratio, retry


def ctd_aggregate(x1, y1, anchors):
    u = (anchors @ x1.T - y1) / H
    matrices = ((np.maximum(1. - u * u, 0.) @ gram(x1)) * (.75 / (N_LOCAL * H))).reshape(K, P, P)
    b, qp = aggregate(anchors[None], matrices[None])
    return b[0], qp


def estimate(j, x, y, tau, rng):
    """Fit one method independently and return the estimate and numerical diagnostics."""
    ratio, retries, qp, floors = 0., 0, 0, 0
    if j == 0:  # GSQR
        pooled, _, retries = fit(x.reshape(1, N, P), y.reshape(1, N), tau)
        theta = pooled[0]
    elif j in (1, 2):  # CSL，CEN
        central, _, retries = fit(x[:1], y[:1], tau)
        theta = central[0]
        if j == 1:
            # Evaluate each local gradient at the initial central fit.
            score_values = score((x @ theta - y) / H, tau)
            gradients = np.einsum("kni,kn->ki", x, score_values) / N_LOCAL
            J, floors = inverse(hessian(x[0], y[0], theta))
            theta = np.clip(theta - J @ gradients.mean(0), -BOUND, BOUND)
    elif j in (3, 4, 5):
        anchors, _, retries = fit(x, y, tau)
        if j == 3:  # AVG
            theta = anchors.mean(0)
        elif j == 4:  # OH
            u = (np.einsum("kni,ki->kn", x, anchors) - y) / H
            matrices = (x.transpose(0, 2, 1) * (.75 / (N_LOCAL * H) * np.maximum(0., 1. - u * u))[:, None, :]) @ x
            z, qp = aggregate(anchors[None], matrices[None])
            theta = z[0]
        else:  # CTD
            theta, qp = ctd_aggregate(x[0], y[0], anchors)
    elif 6 <= j <= 8:  # DP-CTD-SQR
        eps = EPS[j - 6]
        lam = .75 / (N_LOCAL * H * np.expm1(.33 * eps))
        b = 2. * (max(tau, 1. - tau) + C * lam) / (N_LOCAL * .669 * eps)
        bs = 2. * DELTA / (.001 * eps)
        init = initial(x, y)
        q = np.einsum('kni,kn->ki', x, C * np.clip(y, -1., 1.)) / N_LOCAL
        eta, nu = spherical(rng)
        # The central site has zero perturbation and also fits ordinary SQR.
        penal, ratio, retries = fit(x, y, tau, init, lam, b * eta - lam * q)
        cen, _, extra = fit(x[:1], y[:1], tau, init[:1])
        retries += extra
        anchors = np.empty_like(penal)
        anchors[0] = cen[0]
        released = penal[1:] + bs * nu[1:]
        anchors[1:] = released + (cen[0] - penal[0])
        theta, qp = ctd_aggregate(x[0], y[0], anchors)
    else:
        raise ValueError("Unknown estimator")
    return theta, (ratio, retries, qp, floors)


def time_block(d, e, t, r, warmup=False):
    x, y, noise = generate(d, e, t, r, warmup=warmup)
    tau = TAUS[t]
    z = np.empty((len(METHODS), P))
    diagnostics = np.empty((len(METHODS), 4))
    elapsed = np.empty(len(METHODS), dtype=np.int64)
    orders = np.empty(len(METHODS), dtype=int)
    order = np.random.default_rng([SEED, 73, int(warmup), K, N_LOCAL, d, e, t, r]).permutation(len(METHODS))
    for pos, j in enumerate(order):
        # Time the noise draws and exclude generator initialization.
        rng = np.random.default_rng(noise) if j >= 6 else None
        tick = time.perf_counter_ns()
        theta, chk = estimate(int(j), x, y, tau, rng)
        elapsed[j] = time.perf_counter_ns() - tick
        z[j] = theta
        diagnostics[j] = chk
        orders[j] = pos + 1
    if (elapsed <= 0).any() or not np.isfinite(z).all() or (abs(z) > BOUND + 1.e-7).any():
        raise ArithmeticError("Invalid estimator or timer")
    return elapsed, orders, z, diagnostics


def environment(R):
    """Record software versions, BLAS thread settings and the experimental design."""
    return dict(
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
        blas=[{k: x.get(k) for k in ('internal_api', 'version', 'num_threads')}
              for x in threadpool_info()], R=R, seed=SEED, methods=list(METHODS),
        sizes=list(SIZES), models=list(SCALES), laws=list(LAWS), tau=list(TAUS),
        eps=EPS.tolist(), C=C, p=P, truth=TRUE.tolist(), bound=BOUND, multiplier=1.5,
        allocation=[.33, .669, .001], warmups_per_size=WARMUPS,
        time_measure='elapsed wall time, perf_counter_ns, independent fits, random method order')


def experiment(out, R):
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        info = environment(R)
        if any(b['num_threads'] != 1 for b in info['blas']):
            raise RuntimeError("Use a single BLAS thread.")
        print(f"Timing {R} replications per setting", flush=True)
        (out / 'environment.json').write_text(json.dumps(info, indent=2), encoding="utf-8")
        trials = [(s, d, e, t, r) for s in range(len(SIZES)) for d, e, t in CELLS for r in range(R)]
        np.random.default_rng([SEED, 86]).shuffle(trials)
        for k, n in SIZES:
            configure(k, n)
            for i in range(WARMUPS):
                time_block(i % 2, i % 3, i % 3, i, True)
        start = time.perf_counter()
        with (out / 'timings.csv').open("w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(['K', 'n', 'model', 'law', 'tau', 'replication', 'method', 'position', 'time_ns',
                       'residual_ratio', 'retries', 'qp', 'floors'] + ['beta' + str(i + 1) for i in range(P)])
            for count, (s, d, e, t, r) in enumerate(trials, 1):
                configure(*SIZES[s])
                elapsed, orders, z, diag = time_block(d, e, t, r)
                for j, m in enumerate(METHODS):
                    writer.writerow([K, N_LOCAL, d + 1, LAWS[e], TAUS[t], r + 1, m, orders[j], elapsed[j],
                                       diag[j, 0], *diag[j, 1:].astype(int), *z[j]])
                if count % 200 == 0 or count == len(trials):
                    fp.flush()
                    print(f"{count}/{len(trials)} trials in {time.perf_counter()-start:.1f} seconds", flush=True)
    return out


def counts(method, k, n, p=P):
    """Count transmitted scalars, including each recipient of the CSL broadcast."""
    if method not in METHODS:
        raise ValueError(method)
    if method == "GSQR":
        up, down = n * (p + 1), 0
    elif method == "CEN":
        up, down = 0, 0
    elif method == "CSL":
        up, down = p, p
    elif method == "OH":
        up, down = p + p * (p + 1) // 2, 0
    else:
        up, down = p, 0
    return dict(K=k, n=n, N=k * n, method=method, p=p, up_each=up, down_each=down,
                external_count=k - 1, upload=(k - 1) * up, download=(k - 1) * down,
                sum_both=(k - 1) * (up + down))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_raw(folder):
    summary = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    R = summary["R"]
    if R < 1:
        raise ValueError("Invalid timing repetition count.")
    for key, ref in dict(methods=list(METHODS), models=list(SCALES), laws=list(LAWS),
                        tau=list(TAUS), p=P, eps=list(EPS), sizes=[list(x) for x in SIZES],
                        C=C, allocation=[.33, .669, .001], multiplier=1.5, bound=BOUND,
                        truth=TRUE.tolist(), seed=SEED).items():
        if summary[key] != ref:
            raise ValueError("Setting differs from the script: " + key)
    shape = (len(SIZES), len(CELLS), R, len(METHODS))
    ms = np.full(shape, np.nan)
    pos = np.full(shape, -1, dtype=int)
    maxratio = 0.
    diagnostics = np.zeros(3, dtype=int)
    with (folder / 'timings.csv').open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            size = SIZES.index((int(row["K"]), int(row["n"])))
            cell = CELLS.index((int(row["model"]) - 1, LAWS.index(row["law"]), TAUS.index(float(row["tau"]))))
            rep = int(row["replication"]) - 1
            ix = (size, cell, rep, METHODS.index(row["method"]))
            if not 0 <= rep < R or not np.isnan(ms[ix]):
                raise ValueError("Duplicate or invalid replication")
            ms[ix] = int(row['time_ns']) / 1.e6
            pos[ix] = int(row['position'])
            r = float(row['residual_ratio'])
            if not 0. <= r <= 1.:
                raise ValueError("Numerical tolerance failed")
            maxratio = max(maxratio, r)
            diagnostics += np.array([int(row[k]) for k in ('retries', 'qp', 'floors')])
            if not all(abs(float(row['beta' + str(i + 1)])) <= BOUND + 1.e-7 for i in range(P)):
                raise ValueError("Coefficient out of bounds")
    if not (np.isfinite(ms).all() and (ms > 0).all() and
            np.all(np.sort(pos, axis=-1) == np.arange(1, len(METHODS) + 1))):
        raise ValueError("Missing observations, incomplete order or invalid elapsed times")
    return ms, dict(fits=int(ms.size), replications_per_size=len(CELLS) * R,
               R=R, max_residual_ratio=maxratio, retries=int(diagnostics[0]),
               qp=int(diagnostics[1]), eigenvalue_floors=int(diagnostics[2]))


def quantiles(ms):
    x = np.ravel(ms)
    a, b, c = np.percentile(x, [25, 50, 75])
    return dict(fits=x.size, median_ms=b, iqr_ms=c - a, q1_ms=a, q3_ms=c, mean_ms=np.mean(x))


def report(folder, out):
    ms, diagnostics = load_raw(folder)
    out.mkdir(exist_ok=True, parents=True)
    tab, details, pairs, volume = [], [], [], []
    for i, (k, n) in enumerate(SIZES):
        for j, m in enumerate(METHODS):
            base = dict(K=k, n=n, N=k * n, method=m)
            tab.append(dict(**base, **quantiles(ms[i, :, :, j])))
            volume.append(counts(m, k, n))
            for u, (d, e, t) in enumerate(CELLS):
                details.append(dict(**base, model=d + 1, law=LAWS[e], tau=TAUS[t],
                                    **quantiles(ms[i, u, :, j])))
            if j != 5:
                ref = ms[i, :, :, 5]
                current = ms[i, :, :, j]
                pairs.append(dict(**base, reference="CTD", median_of_diff_ms=np.median(current - ref),
                      median_of_ratio=np.median(current / ref),
                      ratio_of_medians=np.median(current) / np.median(ref)))
    for name, rows in [('summary_ms', tab), ('by_setting_ms', details),
                      ('communication', volume), ('paired_vs_ctd', pairs)]:
        save_csv(out / (name + '.csv'), rows)
    (out / 'checks.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    print("Validated", diagnostics)
    return tab


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Empty output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Time two replications per setting")
    mode.add_argument("--from-dir", type=Path, help="Summarize saved timings and settings")
    args = parser.parse_args(argv)
    source = args.from_dir
    if source and not all((source / name).is_file() for name in ("environment.json", "timings.csv")):
        parser.error("--from-dir must contain environment.json and timings.csv.")
    label = "summarize" if source else "quick" if args.quick else "run"
    out = args.out or RESULTS / label
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        if args.out:
            parser.error("Choose an empty --out directory.")
        index = 2
        while (RESULTS / f"{label}_{index}").exists():
            index += 1
        out = RESULTS / f"{label}_{index}"
    out.mkdir(exist_ok=True, parents=True)
    if source is None:
        source = experiment(out, 2 if args.quick else R_TIME)
    report(source, out)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
