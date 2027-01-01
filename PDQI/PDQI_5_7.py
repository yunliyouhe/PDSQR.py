"""Section 5.7. Effects of machine count and local sample size (Figures 4 and 5, Table 5)."""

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
from scipy.special import ndtr

RESULTS = Path(__file__).resolve().parent / "results" / "5_7"
R_MAIN = 500
SEED = 2026121965
TRUE = np.array([1., -1., .5, 2.])
P = len(TRUE)
TAUS = (.25, .5, .75)
EPS = np.array([.5, 1., 5.])
C, BOUND = 6., 10.
EYE = np.eye(P)
SCALES = ("Constant", "Bounded")
LAWS = ("Gaussian", "t3", "Mixture")
METHODS = ("GSQR", "CSL", "CEN", "AVG", "OH", "CTD", "DP0.5", "DP1", "DP5")
K_GRID = (5, 10, 20, 40, 80)
N_GRID = (100, 200, 400, 800, 1600)
TOTAL = 12000
VARY_K = [(k, 300) for k in K_GRID]
VARY_NLOCAL = [(20, n) for n in N_GRID]
FIXED_N = [(k, TOTAL // k) for k in K_GRID]
# The two designs share (K, n) = (40, 300). Fit it only once.
CONFIGS = list(dict.fromkeys(VARY_K + VARY_NLOCAL + FIXED_N))
CELLS = list(product(range(2), range(3), range(3)))


def configure(k, n):
    """Recompute the bandwidth and perturbation scales for the current sample sizes."""
    global K, N_LOCAL, N, H, DELTA, LAM, BS
    K, N_LOCAL, N = k, n, k * n
    H = 1.5 * (P / n)**.4
    DELTA = min(1.e-8, n**-2)
    LAM = .75 / (n * H * np.expm1(.33 * EPS))
    BS = 2. * DELTA / (.001 * EPS)


configure(10, 500)
QUANT = np.array([[stats.norm.ppf(t) for t in TAUS],
                  [stats.t.ppf(t, 3) for t in TAUS],
                  [optimize.brentq(lambda u: .7 * ndtr(u) + .3 * ndtr(u / 3.) - t, -25., 25.)
                   for t in TAUS]])


def generate(d, e, t, r, seed):
    """Repartition the same 12,000 records for all fixed-total configurations."""
    phase = 32 if (K, N_LOCAL) == (10, 300) else 34
    if N == TOTAL:
        n_data, k_data = 300, 40
    else:
        n_data, k_data = N_LOCAL, K
    stream = np.random.SeedSequence([seed, phase, n_data, k_data, d, e, t, r])
    data_seed, noise_seed = stream.spawn(2)
    if N == TOTAL and K != 40:
        noise_seed = np.random.SeedSequence([seed, 36, N_LOCAL, K, d, e, t, r]).spawn(2)[1]
    data, noise = np.random.default_rng(data_seed), np.random.default_rng(noise_seed)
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
    return x / divisor[..., None], y / divisor, noise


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


def one(d, e, t, r, seed):
    tau = TAUS[t]
    x, y, rng = generate(d, e, t, r, seed)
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
    return theta - TRUE, (ratio, retries + extra, qp, floors)


def work(job):
    k, n, d, e, t, lo, hi = job
    configure(k, n)
    rows = [one(d, e, t, r, SEED) for r in range(lo, hi)]
    diag = np.array([x[1] for x in rows])
    return job, np.stack([x[0] for x in rows]), diag[:, 0].max(), diag[:, 1:].sum(0)


def meta(R):
    return dict(version=1, seed=SEED, R=R, p=P, theta=TRUE.tolist(), C=C, multiplier=1.5,
                bound=BOUND, scales=list(SCALES), laws=list(LAWS), tau=list(TAUS),
                epsilon=EPS.tolist(), shares=[.33, .669, .001], methods=list(METHODS),
                configs=[list(x) for x in CONFIGS], fixed_total=TOTAL)


def read_cell(path, R):
    a = np.load(path, allow_pickle=False)
    if a.shape != (R, len(METHODS), P) or not np.isfinite(a).all():
        raise ValueError('Invalid replication array.')
    return a


def save_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def run(root, R, workers, resume=False):
    root.mkdir(parents=True, exist_ok=True)
    info = root / 'params.json'
    if info.is_file() and json.loads(info.read_text(encoding='utf-8')) != meta(R):
        raise ValueError('Run settings differ. Choose another --out folder.')
    if not info.is_file() and any(root.glob('*.npy')):
        raise ValueError('Found data without parameters. Choose another --out folder.')
    save_json(info, meta(R))
    tic = time.monotonic()
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for k, n in CONFIGS:
            tasks = []
            for d, e, t in CELLS:
                key = f'{k}_{n}_{d}_{e}_{t}'
                file = root / (key + '.npy')
                if resume and file.exists() and (root / (key + '.json')).exists():
                    read_cell(file, R)
                    continue
                tasks.extend((k, n, d, e, t, lo, min(R, lo + 10)) for lo in range(0, R, 10))
            replies = pool.map(work, tasks) if pool else map(work, tasks)
            for job, block, w, stats_block in replies:
                _, _, d, e, t, lo, hi = job
                if lo == 0:
                    a = np.empty((R, len(METHODS), P))
                    worst, counts = 0., np.zeros(3)
                a[lo:hi] = block
                worst = max(worst, w)
                counts += stats_block
                if hi == R:
                    key = f'{k}_{n}_{d}_{e}_{t}'
                    if not np.isfinite(a).all() or worst > 1.:
                        raise ArithmeticError('Unverified numerical fit at ' + key)
                    temp = root / (key + '.npy.tmp')
                    with temp.open('wb') as fp:
                        np.save(fp, a, allow_pickle=False)
                    temp.replace(root / (key + '.npy'))
                    save_json(root / (key + '.json'), dict(max_residual_ratio=worst,
                              retries=int(counts[0]), box_solves=int(counts[1]), floors=int(counts[2])))
                    print(f'K={k} n={n} | {SCALES[d]} {LAWS[e]} tau={TAUS[t]}'
                          f' | {time.monotonic()-tic:.1f} s', flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_se(a):
    """Average settings equally and estimate Monte Carlo variance within each setting."""
    return a.mean(axis=(0, 1)), np.sqrt(a.var(axis=1, ddof=1).sum(axis=0) / a.shape[1]) / len(a)


def summarize(root, out):
    info = json.loads((root / 'params.json').read_text(encoding='utf-8'))
    R = info['R']
    if R < 2 or info != meta(R):
        raise ValueError('Unexpected replication count or parameters.')
    details, means, differences, calibration = [], [], [], []
    for k, n in CONFIGS:
        configure(k, n)
        for tau in TAUS:
            b = 2. * (max(tau, 1. - tau) + C * LAM) / (n * .669 * EPS)
            for j, eps in enumerate(EPS):
                calibration.append(dict(K=k, n=n, N=N, h=H, epsilon=eps, tau=tau,
                                        penalty=LAM[j], b_k=b[j], b_s=BS[j]))
        err = np.stack([read_cell(root / f'{k}_{n}_{d}_{e}_{t}.npy', R) for d, e, t in CELLS])
        # The difference of paired errors equals the difference of estimates.
        loss = np.sum(err**2, axis=-1)
        dist = np.sum((err - err[:, :, :1])**2, axis=-1)
        config = dict(K=k, n=n, N=N, h=H, R=R)
        for ic, (d, e, t) in enumerate(CELLS):
            for j, method in enumerate(METHODS):
                m = loss[ic, :, j].mean()
                details.append(dict(**config, model=d + 1, scale=SCALES[d], law=LAWS[e], tau=TAUS[t],
                        method=method, MSE=m, MCSE=loss[ic, :, j].std(ddof=1) / np.sqrt(R),
                        distance_to_GSQR=dist[ic, :, j].mean()))
        for d, model in enumerate([1, 2, 'both']):
            idx = [i for i, (di, e, t) in enumerate(CELLS) if d == 2 or d == di]
            m, se = mean_se(loss[idx])
            dd, sd = mean_se(dist[idx])
            for j, method in enumerate(METHODS):
                means.append(dict(**config, model=model, cells=len(idx), method=method,
                    MSE_x1000=m[j] * 1000, MCSE_x1000=se[j] * 1000, MSE_ratio_to_GSQR=m[j] / m[0],
                    distance_x1000=dd[j] * 1000, N_times_distance=dd[j] * N, MCSE_N_times_distance=sd[j] * N))
            for left, right in [('CTD', 'GSQR'), ('CTD', 'CSL'), ('CTD', 'AVG'), ('CTD', 'OH'),
                                ('DP0.5', 'CTD'), ('DP1', 'CTD'), ('DP5', 'CTD')]:
                i, j = METHODS.index(left), METHODS.index(right)
                z = (loss[idx, :, i] - loss[idx, :, j]) * 1000.
                delta, paired = mean_se(z)
                differences.append(dict(**config, model=model, cells=len(idx), left=left, right=right,
                       diff_x1000=delta, paired_MCSE=paired, lower_MSE_cells=int((z.mean(1) < 0).sum())))
    save_csv(out / 'by_setting.csv', details)
    save_csv(out / 'design_means.csv', means)
    save_csv(out / 'paired_contrasts.csv', differences)
    save_csv(out / 'calibration.csv', calibration)
    save_json(out / 'run_info.json', dict(R=R, sizes=len(CONFIGS), setting_replications=R * len(CONFIGS) * len(CELLS),
              unique_datasets=R * len(VARY_K + VARY_NLOCAL) * len(CELLS),
              python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__))


def read_data(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    keys = {(int(x['K']), int(x['n']), int(x['model']), x['law'], float(x['tau']), x['method']):
            float(x['MSE']) for x in rows}
    if len(keys) != len(rows) or len(keys) != len(CONFIGS) * len(CELLS) * len(METHODS):
        raise ValueError('Missing or duplicated study settings.')
    if len({x['R'] for x in rows}) != 1 or not all(np.isfinite(v) and v > 0 for v in keys.values()):
        raise ValueError('Check R and MSE in by_setting.csv.')
    return keys, int(rows[0]['R'])


def curves(keys):
    """Take the natural log after averaging unscaled MSE over the three quantile levels."""
    return {(k, n, model, law, method):
            np.log(np.mean([keys[k, n, model, law, tau, method] for tau in TAUS]))
            for k, n in VARY_K + VARY_NLOCAL for model in (1, 2) for law in LAWS for method in METHODS}


def save_fixed_total(out, keys):
    """Average scaled MSE over nine settings for each model and partition."""
    table = []
    for model in (1, 2):
        for k, n in FIXED_N:
            values = {
                m: 1000 * np.mean([keys[k, n, model, law, tau, m] for law in LAWS for tau in TAUS])
                for m in METHODS
            }
            table.append(dict(model=model, K=k, n=n, **values))
    save_csv(out / "fixed_N.csv", table)


def draw(out, source):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context
    data, R = read_data(source)
    logmse = curves(data)
    save_fixed_total(out, data)
    save_csv(out / 'figure_values.csv', [dict(K=k, n=n, model=d, law=law, method=m, log_mean_MSE=v)
             for (k, n, d, law, m), v in logmse.items()])
    labels = ['GSQR', 'CSL', 'CEN', 'AVG', 'OH', 'CTD', 'DP (0.5)', 'DP (1)', 'DP (5)']
    colors = ['#222B34', '#AC6D0B', '#657386', '#BE436A', '#1692AD', '#173E81', '#C24A10', '#007961', '#8443A5']
    markers = ['o', '^', 's', 'v', 'd', 'o', '^', 's', 'D']
    styles = [(0, (2, 1.6)), (0, (4.6, 1.9)), (0, (5, 2, 1.2, 2)), (0, (1, 1.5)), (0, (3, 2.2)), '-',
              (0, (4.3, 2.2)), (0, (5, 1.7, 1.1, 1.7)), (0, (2, 1.55))]
    zorder = [7, 5, 3, 6, 8, 9, 4, 5, 6]
    with rc_context({'pdf.fonttype': 42, 'font.family': 'STIXGeneral', 'text.usetex': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .68,
                     'axes.edgecolor': '#566270', 'axes.axisbelow': True, 'xtick.major.size': 2.8,
                     'ytick.major.size': 2.8, 'xtick.major.width': .6, 'ytick.major.width': .6,
                     'text.color': '#142238', 'axes.labelcolor': '#142238', 'savefig.bbox': None}):
        for model in (1, 2):
            for pos in range(6):
                law = LAWS[pos % 3]
                conf = VARY_K if pos < 3 else VARY_NLOCAL
                xticks = K_GRID if pos < 3 else N_GRID
                fig = Figure(figsize=(3.55, 2.89), dpi=140)
                canvas = FigureCanvasAgg(fig)
                ax = fig.add_axes([.157, .161, .797, .553])
                ax.grid(axis='y', color='#DDE4EB', lw=.56)
                lines = []
                for j, name in enumerate(METHODS):
                    y = [logmse[k, n, model, law, name] for k, n in conf]
                    line, = ax.plot(np.arange(5), y, lw=1.36 if j == 5 else 1.08,
                             color=colors[j], ls=styles[j], marker=markers[j], markersize=2.9 if j == 5 else 2.6,
                             markerfacecolor=colors[j], markeredgewidth=.12, zorder=zorder[j])
                    lines.append(line)
                ax.set_xlim(-.14, 4.16)
                ax.set_xticks(range(5))
                ax.set_xticklabels([str(x) for x in xticks])
                ax.set_xlabel('Machines K' if pos < 3 else 'Local sample size n', fontsize=12.4, labelpad=1.8)
                ax.set_ylabel('ln(MSE)', fontsize=12.4, labelpad=2.)
                ax.tick_params(labelsize=11.5, pad=2.5)
                lower, upper = (-8.64, -2.22) if pos < 3 else (-9., -1.42)
                vals = np.array([l.get_ydata() for l in lines])
                if vals.min() > lower and vals.max() < upper:
                    ax.set_ylim(lower, upper)
                    ax.set_yticks(range(-8, -2) if pos < 3 else [-9, -8, -7, -6, -5, -4, -3, -2])
                order = [0, 3, 6, 1, 4, 7, 2, 5, 8]
                leg = fig.legend([lines[i] for i in order], [labels[i] for i in order],
                         loc='upper center', bbox_to_anchor=(.527, .991), ncol=3, frameon=True,
                         facecolor='white', framealpha=1, edgecolor='#AAB4C0', fancybox=False,
                         borderaxespad=0, borderpad=.31, handlelength=1.75, handletextpad=.35,
                         columnspacing=1.20, labelspacing=.18, fontsize=10.1, markerscale=1.05)
                leg.get_frame().set_linewidth(.5)
                if R != R_MAIN:
                    fig.text(.53, .755, f'R = {R}', fontsize=8, ha='center', va='center')
                canvas.draw()
                renderer = canvas.get_renderer()
                if leg.get_window_extent(renderer).y0 <= ax.get_window_extent(renderer).y1:
                    raise ValueError('Legend overlaps plot.')
                for a in (leg, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()):
                    p = a.get_window_extent(renderer)
                    if min(p.x0, p.y0) < -1 or p.x1 > fig.bbox.width + 1 or p.y1 > fig.bbox.height + 1:
                        raise ValueError('Check label bounds.')
                tag = 'abcdef'[pos]
                file = out / f'Fig{model+3}{tag}.pdf'
                fig.savefig(file, format='pdf', facecolor='white', metadata={
                    'Title': f'Model {model}, {law}, varying ' + ('K' if pos < 3 else 'n'),
                    'CreationDate': None, 'ModDate': None})
                fig.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("run", "quick", "summarize", "plot"), default="run")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--resume", action="store_true", help="Reuse completed settings")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--source", type=Path, help="Directory of saved replications for summarize")
    parser.add_argument("--csv", type=Path, help="Read by_setting.csv in plot mode")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.source and args.mode != "summarize":
        parser.error("--source requires summarize mode.")
    if args.resume and args.mode not in ("run", "quick"):
        parser.error("--resume requires run or quick mode.")
    if args.csv and args.mode != "plot":
        parser.error("--csv requires plot mode.")
    local = RESULTS / "run"
    out = args.out or RESULTS / args.mode
    out.mkdir(parents=True, exist_ok=True)
    quick = args.mode == "quick"

    if args.mode == "plot":
        src = args.csv or local / "by_setting.csv"
        if not src.is_file():
            parser.error("Run the simulation first or supply by_setting.csv with --csv.")
    else:
        if args.mode == "summarize":
            source = args.source or local
            if not (source / "params.json").is_file():
                parser.error("Use --source to select a directory containing replications and params.json.")
        else:
            source = out
            run(out, 3 if quick else R_MAIN, args.workers, args.resume)
        summarize(source, out)
        src = out / "by_setting.csv"
    draw(out, src)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
