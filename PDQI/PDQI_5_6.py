"""Section 5.6. Central correction, penalty centers and privacy budget allocation (Table 4)."""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import scipy
from scipy import optimize, stats
from scipy.special import ndtr

RESULTS = Path(__file__).resolve().parent / "results" / "5_6"
R_A, R_B = 1500, 1000
P, K, N_LOCAL = 4, 10, 500
TRUE = np.array([1., -1., .5, 2.])
SCALE = ['Constant', 'Bounded']
LAW = ['Gaussian', 't3', 'Mixture']
TAU = [.25, .50, .75]
EPS = [.5, 1., 5.]
H = 1.5 * (P / N_LOCAL)**.4
BOUND = 10.
EYE = np.eye(P)
DELTA = min(1.e-8, N_LOCAL**-2)
CELLS = list(product(range(2), range(3), range(3)))
# A shares samples with Section 5.4, B uses an independent sample, W reduces the signal.
STREAM = {'A': (2026121965, 31), 'B': (2026121973, 17), 'W': (2026121973, 18)}
# Each tuple gives C and the fractions for J and s. The remaining share goes to g.
GRID = [(0, .33, .001), (3, .33, .001), (6, .33, .001), (9, .33, .001),
        (6, .20, .001), (6, .50, .001), (6, .33, .0001), (6, .33, .01)]
DEFAULT = (6, .33, .001)
BASE = GRID.index(DEFAULT)
CANDIDATES = {
    'A': [(eps, *DEFAULT) for eps in EPS],
    'B': [(eps, *row) for eps in EPS for row in GRID],
    'W': [(EPS[0], *row) for row in GRID[:4]]
}


def calibration(part, tau):
    """Compute C, the penalty and both noise scales for each candidate."""
    eps, C, j, s = np.asarray(CANDIDATES[part], dtype=float).T
    g = 1. - j - s
    if np.min([j, s, g]) <= 0. or np.min(C) < 0. or np.min(eps) <= 0.:
        raise ValueError('Invalid privacy budget or C.')
    lam = .75 / (N_LOCAL * H * np.expm1(j * eps))
    b = 2. * (max(tau, 1. - tau) + C * lam) / (N_LOCAL * eps * g)
    bs = 2. * DELTA / (s * eps)
    return C, lam, b, bs


QUANT = np.array([[stats.norm.ppf(t) for t in TAU],
                  [stats.t.ppf(t, 3) for t in TAU],
                  [optimize.brentq(lambda u: .7 * ndtr(u) + .3 * ndtr(u / 3.) - t, -25., 25.)
                   for t in TAU]])


def generate(part, d, e, t, r):
    """Use the Section 5.4 data and perturbation streams for Panel A."""
    seed, phase = STREAM[part]
    stream = np.random.SeedSequence([seed, phase, N_LOCAL, K, d, e, t, r])
    data, noise = [np.random.default_rng(s) for s in stream.spawn(2)]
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
    truth = TRUE
    if part == 'W':
        # Reduce the signal to one quarter and keep the error distribution fixed.
        truth = TRUE / 4.
        y = y + x @ (truth - TRUE)
    # Rescale X and Y together. Only the penalty center uses the clipped response.
    # Use local least squares only to initialize the solver.
    start = np.stack([np.linalg.lstsq(xx, yy, rcond=None)[0] for xx, yy in zip(x, y)])
    divisor = np.maximum(1., np.linalg.norm(x, axis=-1))
    return x / divisor[..., None], y / divisor, start, noise, truth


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


def aggregate(anchors, x, xx, y, h=H):
    """Evaluate the Hessians at the anchors using only the central sample."""
    z = anchors.reshape(-1, K, P)
    # Bound memory use by evaluating the central Hessians in blocks.
    weights_H = np.empty((len(z), K, P, P))
    for first in range(0, len(z), 8):
        chunk = z[first:first + 8]
        u = (chunk.reshape(-1, P) @ x.T - y) / h
        weights = np.maximum(1. - u * u, 0.)
        weights_H[first:first + 8] = ((weights @ xx) * (.75 / (N_LOCAL * h))).reshape(-1, K, P, P)
    A = weights_H.mean(1)
    rhs = np.einsum('akij,akj->ai', weights_H, z) / K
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
    return out, int(redo.sum())


def one(part, d, e, t, r, params=None):
    """Use the same observations and standardized perturbations for all candidates."""
    x, y, start, rng, truth = generate(part, d, e, t, r)
    tau = TAU[t]
    C, lam, b, bs = calibration(part, tau) if params is None else params
    eta, nu = spherical(rng)
    # Clip the response only in q_k = C * moment_k.
    moment = np.einsum('kni,kn->ki', x, np.clip(y, -1., 1.)) / N_LOCAL
    offsets = np.zeros((K, 1 + len(C), P))
    offsets[:, 1:] = (b[None, :, None] * eta[:, None, :]
                      - (lam * C)[None, :, None] * moment[:, None, :])
    # The first column contains the unpenalized local fits.
    fits, ratio, redo = solve_batch(x, y, start, tau, np.r_[0., lam], offsets, H, DELTA)
    ordinary = fits[0, 0]
    penalized = fits[:, 1:, :].transpose(1, 0, 2)
    # Reuse each external message for both corrected and uncorrected aggregation.
    messages = penalized[:, 1:] + bs[:, None, None] * nu[None, 1:]
    corrected = np.empty_like(penalized)
    corrected[:, 0] = ordinary
    corrected[:, 1:] = messages + (ordinary - penalized[:, 0])[:, None, :]

    if part == 'A':
        uncorrected = corrected.copy()
        uncorrected[:, 1:] = messages
        anchors = np.concatenate((uncorrected, corrected), axis=0)
    else:
        anchors = corrected
    if not np.all(anchors[:, 0] == ordinary):
        raise ArithmeticError('The central anchor must be the ordinary central estimate.')
    theta, qp = aggregate(anchors, x[0], gram(x[0]), y[0])
    # Axes before coefficients are (correction, budget), (budget, candidate), or (C,).
    err = (theta - truth).reshape(result_shape(part))
    return err, ratio, redo, qp


def result_shape(part):
    return {'A': (2, len(EPS), P), 'B': (len(EPS), len(GRID), P), 'W': (4, P)}[part]


def settings(part):
    return [(0, 0, 1)] if part == 'W' else CELLS


def metadata(part, R):
    seed, phase = STREAM[part]
    return dict(version=1, part=part, reps=R, seed=seed, phase=phase, K=K, n=N_LOCAL, p=P,
                h=H, bound=BOUND, tolerance=DELTA, tau=TAU, scale=SCALE, law=LAW,
                theta=(TRUE / 4. if part == 'W' else TRUE).tolist(),
                cells=[list(z) for z in settings(part)], shape=[R, *result_shape(part)],
                candidates=[list(z) for z in CANDIDATES[part]])


def dump_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def work(job):
    part, d, e, t, lo, hi = job
    params = calibration(part, TAU[t])
    records = [one(part, d, e, t, r, params) for r in range(lo, hi)]
    return (job, np.stack([z[0] for z in records]), max(z[1] for z in records),
            sum(z[2] for z in records), sum(z[3] for z in records))


def load_error(file, part, R):
    a = np.load(file, allow_pickle=False)
    if a.shape != (R, *result_shape(part)) or not np.isfinite(a).all():
        raise ValueError('Incomplete replication data.')
    return a


def run_part(root, part, R, pool, resume):
    folder = root / part
    folder.mkdir(parents=True, exist_ok=True)
    meta = metadata(part, R)
    info = folder / 'params.json'
    if info.is_file():
        if json.loads(info.read_text(encoding='utf-8')) != meta:
            raise ValueError('Parameters differ from params.json. Choose another --out directory.')
    elif any(folder.glob('*.npy')):
        raise ValueError('Missing params.json. Choose another --out directory.')
    dump_json(info, meta)
    jobs = []
    for d, e, t in settings(part):
        key = f'{d}_{e}_{t}'
        file = folder / (key + '.npy')
        if resume and file.exists() and (folder / (key + '.json')).exists():
            load_error(file, part, R)
            print('Already complete', part, key, flush=True)
            continue
        jobs.extend((part, d, e, t, lo, min(lo + 10, R)) for lo in range(0, R, 10))
    elapsed = time.monotonic()
    results = pool.map(work, jobs) if pool else map(work, jobs)
    for job, block, w, redo, qp in results:
        _, d, e, t, lo, hi = job
        if lo == 0:
            data = np.empty((R, *result_shape(part)))
            worst, retries, boxes = 0., 0, 0
        data[lo:hi] = block
        worst = max(worst, w)
        retries += redo
        boxes += qp
        if hi % 250 == 0 or hi == R:
            print(f'{part} | {SCALE[d]} {LAW[e]} tau={TAU[t]} | {hi}/{R}'
                  f' | {time.monotonic()-elapsed:.1f}s', flush=True)
        if hi == R:
            if not np.isfinite(data).all() or worst > 1.:
                raise ArithmeticError('Invalid estimates or solver tolerance.')
            key = f'{d}_{e}_{t}'
            tmp = folder / (key + '.npy.tmp')
            with tmp.open('wb') as fp:
                np.save(fp, data, allow_pickle=False)
            tmp.replace(folder / (key + '.npy'))
            dump_json(folder / (key + '.json'), dict(max_residual_ratio=worst,
                                                  solver_retries=retries, box_solves=boxes))


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_part(root, part):
    folder = root / part
    meta = json.loads((folder / 'params.json').read_text(encoding='utf-8'))
    R = meta['reps']
    if R < 2 or meta != metadata(part, R):
        raise ValueError(f'Unexpected design or replication count for part {part}.')
    return np.stack([load_error(folder / f'{d}_{e}_{t}.npy', part, R)
                     for d, e, t in settings(part)])


def cell(d, e, t):
    return dict(model=d + 1, scale=SCALE[d], law=LAW[e], tau=TAU[t])


def fractions(i):
    c, j, s = GRID[i]
    return dict(C=c, J=j, g=round(1. - j - s, 10), s=s)


def scaled_loss(err):
    return 1000. * np.sum(err**2, axis=-1)


def mean_mcse(values):
    """Average within-setting paired contrasts and return their Monte Carlo standard errors."""
    m, R = values.shape[:2]
    return values.mean(axis=(0, 1)), np.sqrt(values.var(axis=1, ddof=1).sum(axis=0) / R) / m


def panel_a(err, out):
    R = err.shape[1]
    loss = scaled_loss(err)
    change = loss[:, :, 1] - loss[:, :, 0]
    # Compute squared bias within each setting before averaging over settings.
    bias_sq = scaled_loss(err.mean(axis=1))
    cells = loss.mean(axis=1)
    delta, se = mean_mcse(change)
    raw, corrected = cells.mean(axis=0)
    details, summary = [], []
    for j, eps in enumerate(EPS):
        for i, design in enumerate(CELLS):
            details.append(dict(**cell(*design), epsilon=eps, R=R,
                uncorrected=cells[i, 0, j], corrected=cells[i, 1, j],
                change=change[i, :, j].mean(), paired_MCSE=change[i, :, j].std(ddof=1) / np.sqrt(R),
                bias_sq_uncorrected=bias_sq[i, 0, j], bias_sq_corrected=bias_sq[i, 1, j]))
        summary.append(dict(epsilon=eps, R=R, cells=len(CELLS),
            uncorrected=raw[j], corrected=corrected[j], change=delta[j], paired_MCSE=se[j],
            improved=int(np.sum(cells[:, 1, j] < cells[:, 0, j])),
            reduction_pct=-100. * delta[j] / raw[j], bias_sq_uncorrected=bias_sq[:, 0, j].mean(),
            bias_sq_corrected=bias_sq[:, 1, j].mean()))
    save_csv(out / 'panel_A_by_setting.csv', details)
    save_csv(out / 'panel_A.csv', summary)
    return summary


def panel_b(err, out):
    R = err.shape[1]
    loss = scaled_loss(err)
    diff = loss - loss[:, :, :, BASE:BASE + 1]
    mse, se = mean_mcse(loss)
    delta, se_delta = mean_mcse(diff)
    cells = loss.mean(axis=1)
    cell_se = loss.std(axis=1, ddof=1) / np.sqrt(R)
    cell_diff_se = diff.std(axis=1, ddof=1) / np.sqrt(R)
    wide, comparisons, details = [], [], []
    for i in range(len(GRID)):
        row = dict(**fractions(i), R=R, cells=len(CELLS), default=int(i == BASE))
        for j, eps in enumerate(EPS):
            row[f'MSE_eps_{eps:g}'] = mse[j, i]
            comparisons.append(dict(**fractions(i), epsilon=eps, R=R, cells=len(CELLS),
                MSE=mse[j, i], MCSE=se[j, i], change_vs_default=delta[j, i],
                paired_MCSE=se_delta[j, i], reduction_pct=-100. * delta[j, i] / mse[j, BASE]))
            for k, design in enumerate(CELLS):
                details.append(dict(**cell(*design), **fractions(i), epsilon=eps, R=R,
                    MSE=cells[k, j, i], MCSE=cell_se[k, j, i],
                    change_vs_default=cells[k, j, i] - cells[k, j, BASE],
                    paired_MCSE=cell_diff_se[k, j, i]))
        wide.append(row)
    save_csv(out / 'panel_B.csv', wide)
    save_csv(out / 'panel_B_contrasts.csv', comparisons)
    save_csv(out / 'panel_B_by_setting.csv', details)
    return wide


def weak_signal(b_err, w_err, out):
    """Compare penalty centers for Gaussian errors at tau = epsilon = 0.5 in Model 1."""
    original = b_err[CELLS.index((0, 0, 1)), :, 0, :4]
    weak = w_err[0]
    rows = []
    for strength, errors in [(1., original), (.25, weak)]:
        losses = scaled_loss(errors)
        R = len(losses)
        for i in range(4):
            x = losses[:, i]
            diff = x - losses[:, 0]
            se = diff.std(ddof=1) / np.sqrt(R)
            rows.append(dict(signal_multiplier=strength, **cell(0, 0, 1), epsilon=EPS[0],
                **fractions(i), R=R, MSE=x.mean(), MCSE=x.std(ddof=1) / np.sqrt(R),
                change_vs_C0=diff.mean(), paired_MCSE=se))
    save_csv(out / 'weak_signal.csv', rows)
    return rows


def write_calibration(out):
    rows = []
    for tau in TAU:
        C, lam, b, bs = calibration('B', tau)
        for j, (eps, _, _, _) in enumerate(CANDIDATES['B']):
            rows.append(dict(tau=tau, epsilon=eps, **fractions(j % len(GRID)), h=H,
                             lambda_value=lam[j], b_k=b[j], b_s=bs[j], residual_tolerance=lam[j] * DELTA))
    save_csv(out / 'calibration.csv', rows)


def print_summary(a, b):
    for x in a:
        print(f"A | eps={x['epsilon']:g} | {x['uncorrected']:.4f} -> {x['corrected']:.4f}"
              f" | change={x['change']:.4f} | paired MCSE={x['paired_MCSE']:.4f}"
              f" | {x['improved']}/{x['cells']}")
    print('B | C | J | g | s | MSE at eps=0.5, 1, 5')
    for x in b:
        vals = '  '.join(format(x[f'MSE_eps_{v:g}'], '.4f') for v in EPS)
        print(f"B | {x['C']} | {x['J']:.2f} | {x['g']:.4f} | {x['s']:.4f} | {vals}")


def summarize(root, out):
    raw_a, raw_b, raw_w = [load_part(root, name) for name in 'ABW']
    counts = (raw_a.shape[1], raw_b.shape[1], raw_w.shape[1])
    if counts[1] != counts[2]:
        raise ValueError('Panel B and weak-signal replication counts must agree.')
    trial = counts != (R_A, R_B, R_B)
    a = panel_a(raw_a, out)
    b = panel_b(raw_b, out)
    weak_signal(raw_b, raw_w, out)
    write_calibration(out)
    print_summary(a, b)
    dump_json(out / 'summary.json', dict(R_A=counts[0], R_B=counts[1], R_weak=counts[2],
              sample_count=18 * (counts[0] + counts[1]) + counts[2], test=trial,
              python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("run", "quick", "summarize"), default="run")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--resume", action="store_true", help="Reuse completed settings")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--source", type=Path, help="Directory of saved replications for summarize")

    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.source and args.mode != "summarize":
        parser.error("--source requires summarize mode.")
    if args.resume and args.mode not in ("run", "quick"):
        parser.error("--resume requires run or quick mode.")

    local = RESULTS / "run"
    out = args.out or RESULTS / args.mode
    out.mkdir(parents=True, exist_ok=True)
    quick = args.mode == "quick"

    if args.mode == "summarize":
        source = args.source or local
        if not all((source / part / "params.json").is_file() for part in "ABW"):
            parser.error("Use --source to select a directory containing parts A, B and W.")
    else:
        source = out
        pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
        try:
            for part, reps in [("A", R_A), ("B", R_B), ("W", R_B)]:
                run_part(out, part, 5 if quick else reps, pool, args.resume)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
    summarize(source, out)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
