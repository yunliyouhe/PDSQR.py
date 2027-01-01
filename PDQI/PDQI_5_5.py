"""Section 5.5. Bandwidth selection and sensitivity of CTD-SQR and DP-CTD-SQR (Figure 3)."""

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
from scipy import optimize, stats
from scipy.special import ndtr, ndtri

RESULTS = Path(__file__).resolve().parent / "results" / "5_5"
PANEL_LETTERS = True
MARKER_SIZE = 2.45
LINE_WIDTH = 1.15
LEGEND_SIZE = 10.4
R_PILOT, R_MAIN, G_PAPER = 400, 1500, 3999
SEED = 2026121965
P, K, N_LOCAL = 4, 10, 500
M = K - 1
N = K * N_LOCAL
TRUE = np.array([1., -1., .5, 2.])
TAU = [.25, .50, .75]
EPS = np.array([.5, 1., 5.])
C, BOUND = 6., 10.
EYE = np.eye(P)
Z95 = ndtri(.975)
SCALE = ['Constant', 'Bounded']
LAW = ['Gaussian', 't3', 'Mixture']
METHODS = ['CTD-SQR', 'DP-CTD-SQR (0.5)', 'DP-CTD-SQR (1)', 'DP-CTD-SQR (5)']
GRID = np.array([.75, 1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 3.])
L = len(GRID)
BASE = list(GRID).index(1.5)
CELLS = list(product(range(2), range(3), range(3)))
# The second pilot criterion applies to the six nonmedian settings in Model 2.
SIX = [i for i, (d, e, t) in enumerate(CELLS) if d == 1 and t != 1]
NAMES = ['Fig3' + tag + '.pdf' for tag in 'abcdef']

# Use the same local and central bandwidth for each multiplier.
HS = GRID * (P / N_LOCAL)**.4
DELTA = min(1.e-8, N_LOCAL**-2)
LAM = .75 / (N_LOCAL * HS[:, None] * np.expm1(.33 * EPS))
BS = 2. * DELTA / (.001 * EPS)


def tilt_scale(tau):
    return 2. * (max(tau, 1. - tau) + C * LAM) / (N_LOCAL * .669 * EPS)


QUANT = np.array([[stats.norm.ppf(t) for t in TAU],
                  [stats.t.ppf(t, 3) for t in TAU],
                  [optimize.brentq(lambda u: .7 * ndtr(u) + .3 * ndtr(u / 3.) - t, -25., 25.)
                   for t in TAU]])


def generate(phase, d, e, t, r):
    """Use separate streams for data, perturbations and interval simulation."""
    stream = np.random.SeedSequence([SEED, phase, N_LOCAL, K, d, e, t, r])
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
        raise ValueError("Only Model 1 and Model 2 are used.")
    y = x @ TRUE + scale * (xi - QUANT[e, t])
    # Rescale X and Y together. Only the penalty center uses the clipped response.
    # Use local least squares only to initialize the solver.
    start = np.stack([np.linalg.lstsq(xx, yy, rcond=None)[0] for xx, yy in zip(x, y)])
    divisor = np.maximum(1., np.linalg.norm(x, axis=-1))
    return x / divisor[..., None], y / divisor, start, noise, sim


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


def hessian(x, y, theta, H):
    u = (x @ theta - y) / H
    return (x.T * np.maximum(1. - u * u, 0.)) @ x * (.75 / (len(y) * H))


def fallback(x, y, start, tau, lam, offset, H, DELTA):
    """Refit a single objective, applying the box constraint only to ordinary SQR."""
    m = len(y)

    def grad(beta):
        return (x.T @ score((x @ beta - y) / H, tau)) / m + lam * beta + offset

    def jac(beta):
        return hessian(x, y, beta, H) + lam * EYE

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


def solve_batch(x, y, start, tau, lambdas, offsets, H, DELTA):
    """Solve local SQR objectives with Newton steps and backtracking at each site."""
    count, m, _ = x.shape
    ridge = lambdas[None, :, None]
    target = np.where(lambdas > 0, .4 * DELTA * lambdas, 1.e-11)
    xt = x.transpose(0, 2, 1)
    xx = gram(x)
    beta = np.broadcast_to(start[:, None, :], offsets.shape).copy()

    def evaluate(b):
        u = (b @ xt - y[:, None, :]) / H
        return u, score(u, tau) @ x / m + ridge * b + offsets

    for _ in range(60):
        u, g = evaluate(beta)
        active = np.linalg.norm(g, axis=-1) > target[None, :]
        if not active.any():
            break
        matrices = (np.maximum(1. - u * u, 0.) @ xx).reshape(count, -1, P, P) * (.75 / (m * H))
        matrices += ridge[..., None] * EYE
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
        beta[i, j] = fallback(x[i], y[i], start[i], tau, lambdas[j], offsets[i, j], H, DELTA)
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


def center_hessians(x, xx, y, theta, bandwidths):
    """Evaluate central Hessians with one bandwidth per anchor."""
    u = (theta.reshape(-1, P) @ x.T - y) / bandwidths[:, None]
    weights = np.maximum(1. - u * u, 0.)
    H = (weights @ xx) * (.75 / N_LOCAL / bandwidths[:, None])
    return H.reshape(*theta.shape[:-1], P, P)


def inverse(H):
    """Floor eigenvalues at the inverse squared local sample size before inversion."""
    eig, U = np.linalg.eigh(H)
    floor = N_LOCAL**-2
    J = (U / np.maximum(eig[..., None, :], floor)) @ U.swapaxes(-1, -2)
    return J, int(np.sum(eig[..., 0] < floor))


def aggregate(anchors, x, xx, y):
    """Evaluate the Hessians at the anchors using only the central sample."""
    z = anchors.reshape(-1, K, P)
    H = center_hessians(x, xx, y, z, np.repeat(HS, len(METHODS) * K))
    A = H.mean(1)
    rhs = np.einsum('akij,akj->ai', H, z) / K
    good = np.linalg.eigvalsh(A)[:, 0] > 1.e-12
    out = np.empty_like(rhs)
    out[good] = np.linalg.solve(A[good], rhs[good, :, None])[..., 0]
    redo = ~good
    redo[good] = np.max(abs(out[good]), axis=1) > BOUND
    for i in np.flatnonzero(redo):
        out[i] = box_solution(A[i], rhs[i])
    grad = np.einsum('aij,aj->ai', A, out) - rhs
    if np.max(abs(np.clip(out - grad, -BOUND, BOUND) - out)) > 1.e-7:
        raise ArithmeticError("Aggregation residual is too large")
    return out.reshape(L, len(METHODS), P), int(redo.sum())


def interval_radii(x, xx, y, tau, center, theta, b, sim, G):
    """Compute marginal interval half-widths from the central sample."""
    n = N_LOCAL
    # Evaluate the normal approximation at the CTD estimate.
    Jctd, count1 = inverse(center_hessians(x, xx, y, theta[:, 0], HS))
    cov = tau * (1. - tau) / N * (Jctd @ (x.T @ x / n) @ Jctd)
    half = np.empty_like(theta)
    half[:, 0] = Z95 * np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))

    # Both central fits use the same data in the covariance estimate.
    ll = np.column_stack((np.zeros(L), LAM))
    H = center_hessians(x, xx, y, center, np.repeat(HS, len(METHODS)))
    J, count2 = inverse(H + ll[..., None, None] * EYE)
    u = (center @ x.T - y) / HS[:, None, None]
    clipped = C * np.clip(y, -1., 1.)
    base = (score(u, tau) - ll[..., None] * clipped)[..., None] * x
    raw = ((u[:, 1:] >= 0.) - tau - LAM[..., None] * clipped)[..., None] * x
    infl = (base - base.mean(2, keepdims=True)) @ J
    v0 = (raw - raw.mean(2, keepdims=True)) @ J[:, 1:]
    # Retain the covariance of the two central fits on the estimator scale.
    d_diag = (((infl[:, :1] - M / K * infl[:, 1:])**2).sum(2)
              + M / (K * K) * (v0**2).sum(2)) / (n * (n - 1))
    j2 = (J[:, 1:]**2).sum(-1)

    # Use the normal-gamma mixture for each sum of spherical Laplace vectors.
    mixing = sim.gamma(M * (P + 1) / 2., size=(2, G))
    z2 = sim.standard_normal(size=(P, G))**2
    sq = d_diag[..., None] + (2. / K**2) * (
        (b[..., None]**2 * j2)[..., None] * mixing[0] + (BS**2)[None, :, None, None] * mixing[1])
    sq *= z2
    rank = int(np.ceil(.95 * G)) - 1
    sq.partition(rank, axis=-1)
    half[:, 1:] = np.sqrt(sq[..., rank])
    return half, count1 + count2


def one(phase, d, e, t, r, G):
    """Use the same observations and standardized perturbations for all candidates."""
    tau = TAU[t]
    x, y, start, noise, sim = generate(phase, d, e, t, r)
    q = np.einsum("kni,kn->ki", x, C * np.clip(y, -1., 1.)) / N_LOCAL
    eta, nu = spherical(noise)
    b = tilt_scale(tau)
    fits = np.empty((L, len(METHODS), K, P))
    offsets = np.zeros((K, len(METHODS), P))
    worst, retries = 0., 0
    for i, h in enumerate(HS):
        # The full gradient is the smoothed score + lambda*(theta - q_k) + b*eta_k.
        offsets[:, 1:] = b[i, None, :, None] * eta[:, None, :] - LAM[i, None, :, None] * q[:, None, :]
        fit, ratio, count = solve_batch(x, y, start, tau, np.r_[0., LAM[i]], offsets, h, DELTA)
        fits[i] = fit.transpose(1, 0, 2)
        worst = max(worst, ratio)
        retries += count

    # Perturb only external sites. Apply central correction before aggregation.
    anchors = fits.copy()
    anchors[:, 1:] = (fits[:, :1, 0:1] + (fits[:, 1:] - fits[:, 1:, 0:1])
                      + BS[None, :, None, None] * nu)
    if not np.all(anchors[:, :, 0] == fits[:, :1, 0]):
        raise ArithmeticError("The central anchor must be unperturbed")
    xx = gram(x[0])
    theta, qp = aggregate(anchors, x[0], xx, y[0])
    half, floors = interval_radii(x[0], xx, y[0], tau, fits[:, :, 0], theta, b, sim, G)
    return np.stack([theta - TRUE, half], axis=-1), worst, retries, qp, floors


def phase_params(phase, R, G):
    return dict(phase=phase, locals=GRID.tolist(), rule='common', designs=2,
                n=N_LOCAL, K=K, G=G, reps=R, seed=SEED, h=HS.tolist(), hc=HS.tolist(),
                p=P, true=TRUE.tolist(), tau=TAU, eps=EPS.tolist(), C=C, bound=BOUND,
                delta=DELTA, fractions=[.33, .669, .001], engine='Python')


def work(job):
    phase, d, e, t, lo, hi, G = job
    results = [one(phase, d, e, t, r, G) for r in range(lo, hi)]
    return (job, np.stack([a[0] for a in results]), max(a[1] for a in results),
            sum(a[2] for a in results), sum(a[3] for a in results), sum(a[4] for a in results))


def check_array(arr, R):
    if (arr.shape != (R, L, len(METHODS), P, 2) or
            not np.isfinite(arr).all() or np.any(arr[..., 1] <= 0)):
        raise ValueError("Invalid simulation results. Check dimensions, errors and interval radii.")


def save_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def run_phase(folder, phase, R, G, workers, resume):
    """Save each completed setting atomically so interrupted runs can resume."""
    folder.mkdir(parents=True, exist_ok=True)
    pfile = folder / 'params.json'
    meta = phase_params(phase, R, G)
    if pfile.exists():
        if json.loads(pfile.read_text(encoding='utf-8')) != meta:
            raise ValueError("Existing settings differ. Choose another --out directory.")
    elif any(folder.glob('*.npy')):
        raise ValueError("Missing params.json. Choose another --out directory.")
    save_json(pfile, meta)
    tasks = []
    for d, e, t in CELLS:
        key = f'{d}_{e}_{t}'
        file = folder / (key + '.npy')
        if resume and file.exists() and (folder / (key + '.json')).exists():
            check_array(np.load(file, allow_pickle=False), R)
            print('Completed setting', phase, key, flush=True)
            continue
        tasks.extend((phase, d, e, t, i, min(i + 10, R), G) for i in range(0, R, 10))
    if not tasks:
        return

    tic = time.monotonic()
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        batches = pool.map(work, tasks) if pool else map(work, tasks)
        for job, block, w, retries, qp, floors in batches:
            _, d, e, t, lo, hi, _ = job
            if lo == 0:
                arr = np.empty((R,) + block.shape[1:])
                worst, nredo, nqp, nfloors = 0., 0, 0, 0
            arr[lo:hi] = block
            worst = max(worst, w)
            nredo += retries
            nqp += qp
            nfloors += floors
            if hi % 100 == 0 or hi == R:
                print(f'Phase {phase} | {SCALE[d]} {LAW[e]} tau={TAU[t]} | {hi}/{R}'
                      f' | {time.monotonic()-tic:.1f}s', flush=True)
            if hi == R:
                check_array(arr, R)
                key = f'{d}_{e}_{t}'
                tmp = folder / (key + '.npy.tmp')
                with tmp.open('wb') as fp:
                    np.save(fp, arr, allow_pickle=False)
                tmp.replace(folder / (key + '.npy'))
                save_json(folder / (key + '.json'), dict(max_residual_ratio=worst, retries=nredo,
                          box_solves=nqp, floored_matrices=nfloors))
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def save_csv(path, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_se(a):
    # The first two axes index independent settings and replications within settings.
    return a.mean((0, 1)), np.sqrt(a.var(1, ddof=1).sum(0) / a.shape[1]) / a.shape[0]


def design_summary(out, mse, cp, al, err, R, G):
    """Summarize each model separately, grouping coefficients within each replication."""
    rows = []
    for d, design in enumerate(SCALE):
        nine = [i for i, (scale, e, t) in enumerate(CELLS) if scale == d]
        six = [i for i, (scale, e, t) in enumerate(CELLS) if scale == d and t != 1]
        if len(nine) != 9 or len(six) != 6:
            raise ValueError("Unexpected design")
        vals = {'MSE_x1000': mse[nine],
              'CP_pct': cp[nine].mean(-1),
              'CP1_quartiles_pct': cp[six, ..., 0],
              'AL': al[nine].mean(-1),
              'AL1_quartiles': al[six, ..., 0]}
        v = {k: mean_se(arr) for k, arr in vals.items()}
        abs_bias = np.abs(err[six, ..., 0].mean(1)).mean(0)
        for i, l in enumerate(GRID):
            for j, method in enumerate(METHODS):
                r = dict(scale=design, l=l, h=HS[i], method=method, R=R, G=G)
                for name, (mean, se) in v.items():
                    r[name] = mean[i, j]
                    r[name + '_mcse'] = se[i, j]
                r['abs_bias1_quartiles'] = abs_bias[i, j]
                r['relative_MSE'] = v['MSE_x1000'][0][i, j] / v['MSE_x1000'][0][BASE, j]
                rows.append(r)
    save_csv(out / 'figure3_values.csv', rows)


def save_calibration(out):
    rows = []
    for tau in TAU:
        b = tilt_scale(tau)
        for i, h in enumerate(HS):
            for j, eps in enumerate(EPS):
                rows.append(dict(tau=tau, l=GRID[i], h=h, h_c=h, epsilon=eps,
                                 lambda_value=LAM[i, j], b=b[i, j], guard_scale=BS[j]))
    save_csv(out / 'calibration.csv', rows)


def summarize(source, out, phase, folder):
    """Summarize a single phase. Only the main phase contributes to Figure 3."""
    src = Path(source) / folder
    meta = json.loads((src / 'params.json').read_text(encoding='utf-8'))
    R, G = meta['reps'], meta['G']
    expected = phase_params(phase, R, G)
    required = ['phase', 'n', 'K', 'seed', 'locals', 'rule', 'designs', 'h', 'hc']
    if any(meta.get(k) != expected[k] for k in required):
        raise ValueError('Inconsistent simulation parameters.')
    for k in ['true', 'p', 'C', 'tau', 'eps', 'delta', 'bound', 'fractions']:
        if k in meta and meta[k] != expected[k]:
            raise ValueError(f'Inconsistent simulation parameter {k}.')
    if R < 2 or G < 1:
        raise ValueError('At least two independent replications per setting are needed.')
    x = np.stack([np.load(src / f'{d}_{e}_{t}.npy', allow_pickle=False) for d, e, t in CELLS])
    for data in x:
        check_array(data, R)
    # The last axis stores estimation error and interval half-width.
    err = x[..., 0]
    mse = 1000. * np.sum(err**2, axis=-1)
    cp = (abs(err) <= x[..., 1]) * 100.
    al = x[..., 1] * 2.
    stats = {'MSE_x1000': mse, 'CP_pct': cp.mean(-1), 'AL': al.mean(-1),
           'CP1_six_pct': cp[SIX, ..., 0], 'AL1_six': al[SIX, ..., 0]}
    values = {k: mean_se(v) for k, v in stats.items()}
    cells = mse.mean(1)
    # Require 94–96% overall coverage and at least 90% first-coefficient coverage in Model 2.
    good = (abs(values['CP_pct'][0] - 95.).max(-1) <= 1.) & (values['CP1_six_pct'][0].min(-1) >= 90.)
    rows, paired, bycell, screening = [], [], [], []
    for a in range(len(GRID)):
        h = HS[a]
        common = dict(l=GRID[a], rule="common", h=h, h_c=h,
                    R=R, G=meta['G'])
        if phase == 30:
            screening.append(dict(**common,
                min_CP_pct=values['CP_pct'][0][a].min(), max_CP_pct=values['CP_pct'][0][a].max(),
                min_CP1_six_pct=values['CP1_six_pct'][0][a].min(), passed=int(good[a])))
        for j, m in enumerate(METHODS):
            row = dict(**common, method=m)
            for key, (mean, se) in values.items():
                row[key] = mean[a, j]
                row[key + '_mcse'] = se[a, j]
            # Compute absolute bias after averaging errors within a setting.
            row['abs_bias1_six'] = np.abs(err[SIX, :, a, j, 0].mean(axis=1)).mean()
            row['MSE_ratio'] = row['MSE_x1000'] / values['MSE_x1000'][0][BASE, j]
            rows.append(row)
            if phase == 31:
                for key, v in stats.items():
                    diff = v[:, :, a, j] - v[:, :, BASE, j]
                    md, se = mean_se(diff)
                    paired.append(dict(**common, method=m, metric=key, diff_vs_common_1_5=md,
                        mcse=se, mc_low=md - 1.96 * se, mc_high=md + 1.96 * se))
                for ic, (d, e, t) in enumerate(CELLS):
                    q = dict(**common, method=m, scale=SCALE[d], law=LAW[e], tau=TAU[t],
                           MSE_x1000=cells[ic, a, j], CP_pct=cp[ic, :, a, j].mean(), AL=al[ic, :, a, j].mean())
                    for k in range(P):
                        q[f'CP{k+1}_pct'] = cp[ic, :, a, j, k].mean()
                        q[f'AL{k+1}'] = al[ic, :, a, j, k].mean()
                        q[f'bias{k+1}'] = err[ic, :, a, j, k].mean()
                    bycell.append(q)
    save_csv(out / (folder + '.csv'), rows)
    if phase == 30:
        save_csv(out / 'pilot_screen.csv', screening)
        passed = np.flatnonzero(good)
        print('Pilot candidates meeting both coverage criteria', GRID[passed].tolist())
        if len(passed):
            mse_passed = values['MSE_x1000'][0][passed]
            print('Pilot MSE x 1000, columns in method order', METHODS)
            print(np.column_stack((GRID[passed], mse_passed)))
            print('Minimum MSE among candidates for each method',
                  GRID[passed[mse_passed.argmin(0)]].tolist())
    else:
        save_csv(out / 'paired_differences.csv', paired)
        save_csv(out / 'by_setting.csv', bycell)
        design_summary(out, mse, cp, al, err, R, meta['G'])
    save_json(out / (folder + '_params.json'), expected)


def read_data(source):
    with Path(source).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    keys = {(r['scale'], float(r['l']), r['method']): r for r in rows}
    if len(keys) != 72 or len(rows) != 72:
        raise ValueError('Expected 72 rows for two designs, nine multipliers and four methods.')
    data = {k: np.array([[[float(keys[d, l, m][k]) for m in METHODS] for l in GRID]
                       for d in SCALE]) for k in ('MSE_x1000', 'CP_pct', 'CP1_quartiles_pct')}
    if (not all(np.isfinite(v).all() for v in data.values())
            or (data['MSE_x1000'] <= 0.).any()
            or len({(r['R'], r['G']) for r in rows}) != 1):
        raise ValueError('Check the estimates, replication counts and interval draw counts.')
    return data, int(rows[0]['R']), int(rows[0]['G'])


def plot(out, source):
    """Plot relative MSE, mean coverage and first-coefficient coverage by model."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context
    from matplotlib.ticker import MaxNLocator

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data, reps, draws = read_data(source)
    quick = (reps, draws) != (R_MAIN, G_PAPER)
    mse = data['MSE_x1000']
    # Normalize each method by its own nine-setting mean MSE at multiplier 1.5.
    ratio = mse / mse[:, GRID == 1.5, :]
    metrics = [v[d] for d in range(2) for v in (ratio, data['CP_pct'], data['CP1_quartiles_pct'])]
    ytitles = ['Relative MSE', 'Mean coverage (%)', 'Coverage of θ₁* (%)']
    labels = ['CTD-SQR', 'DP (ε = 0.5)', 'DP (ε = 1)', 'DP (ε = 5)']
    colors = ['#153E71', '#BF4909', '#007C68', '#8443A5']
    symbols = ['o', '^', 's', 'D']
    styles = ['-', (0, (4.3, 2.2)), (0, (5.0, 1.7, 1.1, 1.7)), (0, (2.0, 1.55))]
    # Use a wider range for first-coefficient coverage in Model 2.
    ticks = [[.8, 1., 1.2, 1.4, 1.6], [92, 94, 96, 98], [92, 94, 96, 98]] * 2
    ticks[5] = [65, 75, 85, 95]
    limits = [(.71, 1.675), (91.2, 98.3), (91.2, 98.3)] * 2
    limits[5] = (60.8, 99.4)
    with rc_context({'pdf.fonttype': 42, 'font.family': ['STIXGeneral', 'DejaVu Serif'], 'text.usetex': False,
                     'font.size': 11.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .62, 'axes.edgecolor': '#526070', 'axes.axisbelow': True,
                     'xtick.major.size': 2.7, 'ytick.major.size': 2.7, 'xtick.major.width': .62,
                     'ytick.major.width': .62, 'xtick.color': '#1C2938', 'ytick.color': '#1C2938',
                     'text.color': '#162330', 'axes.labelcolor': '#162330', 'savefig.bbox': None}):
        for pos, y in enumerate(metrics):
            d, k = divmod(pos, 3)
            fig = Figure(figsize=(3.36, 2.54), dpi=130)
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_axes([.178, .194, .791, .563])
            ax.grid(axis='y', color='#DCE2E7', linewidth=.52)
            ax.axhline(1 if k == 0 else 95, c='#79828A', lw=.85, ls=(0, (4, 2.8)), zorder=1)
            ax.axvline(1.5, c='#515C68', lw=.88, ls=(0, (1.15, 2.05)), zorder=1)
            lines = []
            for j in range(4):
                line, = ax.plot(GRID, y[:, j], color=colors[j], lw=LINE_WIDTH, ls=styles[j],
                    marker=symbols[j], markersize=MARKER_SIZE * [1, 1.12, .91, .94][j],
                    markerfacecolor=colors[j], markeredgecolor=colors[j], markeredgewidth=.12,
                    fillstyle='full', label=labels[j], clip_on=True, zorder=3 + j)
                lines.append(line)
            ax.set_xlim(.68, 3.065)
            ax.set_xticks([.75, 1, 1.5, 2, 2.5, 3])
            ax.set_xticklabels(['0.75', '1', '1.5', '2', '2.5', '3'])
            ax.set_xlabel('Bandwidth multiplier ℓ', fontsize=12.0, labelpad=1.8)
            ax.set_ylabel(ytitles[k], fontsize=12.0, labelpad=2.8)
            ax.tick_params(labelsize=11.2, pad=2.5)
            if not quick and y.min() > limits[pos][0] and y.max() < limits[pos][1]:
                ax.set_yticks(ticks[pos])
                ax.set_ylim(limits[pos])
            else:
                lo, hi = ax.get_ylim()
                auto = MaxNLocator(nbins=4, integer=(k != 0)).tick_values(lo, hi)
                ax.set_yticks(auto[(auto >= lo) & (auto <= hi)])
                ax.set_ylim(lo, hi)
                ax.set_position([.218, .194, .750, .563])
            # Reorder the entries because Matplotlib fills legend columns first.
            perm = [0, 2, 1, 3]
            leg = fig.legend([lines[j] for j in perm], [labels[j] for j in perm],
                  loc='upper center', bbox_to_anchor=(.551, .991), ncol=2, frameon=True,
                  framealpha=1., edgecolor='#ADB7C2', facecolor='white', fancybox=False,
                  borderaxespad=0., borderpad=.35, handlelength=2.05, handletextpad=.42,
                  columnspacing=1.15, labelspacing=.18, fontsize=LEGEND_SIZE, markerscale=1.05)
            leg.get_frame().set_linewidth(.54)
            tag = f"({'abcdef'[pos]})"
            if PANEL_LETTERS:
                fig.text(.025, .912, tag, va='center', ha='left', fontsize=12.2)
            if quick:
                fig.text(.54, .797, f'R = {reps}, G = {draws}', fontsize=8, ha='center', va='center')
            canvas.draw()
            r = canvas.get_renderer()
            if leg.get_window_extent(r).y0 <= ax.get_window_extent(r).y1:
                raise ValueError('The legend overlaps the plotting area.')
            for artist in (leg, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()):
                bbox = artist.get_window_extent(r)
                if bbox.x0 < -1 or bbox.y0 < -1 or bbox.x1 > fig.bbox.width + 1 or bbox.y1 > fig.bbox.height + 1:
                    raise ValueError('A label exceeds the figure bounds.')
            fig.savefig(out / NAMES[pos], format='pdf', facecolor='white',
                        metadata={'Title': tag + ' ' + SCALE[d] + ' - ' + ytitles[k], 'CreationDate': None, 'ModDate': None})
            fig.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("run", "quick", "summarize", "plot"), default="run")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--resume", action="store_true", help="Reuse completed settings")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--source", type=Path, help="Directory of saved replications for summarize")
    parser.add_argument("--csv", type=Path, help="Read figure3_values.csv in plot mode")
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
        source = args.csv or local / "figure3_values.csv"
        if not source.is_file():
            parser.error("Run the simulation first or supply figure3_values.csv with --csv.")
    else:
        root = (args.source or local) if args.mode == "summarize" else out
        if args.mode == "summarize" and not all(
            (root / name / "params.json").is_file() for name in ("pilot", "validate")
        ):
            parser.error("Use --source to select a directory containing pilot and validate.")
        save_calibration(out)
        for phase, name, reps in [(30, "pilot", R_PILOT), (31, "validate", R_MAIN)]:
            if args.mode != "summarize":
                R, G = (2, 399) if quick else (reps, G_PAPER)
                run_phase(root / name, phase, R, G, args.workers, args.resume)
            summarize(root, out, phase, name)
        source = out / "figure3_values.csv"
    plot(out, source)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
