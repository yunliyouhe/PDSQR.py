"""Section 6.2. 2019 ACS wage analysis with Alabama as the central site (Figure 6, Table 8)."""

import argparse
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize, root, least_squares
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "acs"
RESULTS = ROOT / "results" / "6_2"
DATA_FILES = ("psam_pusa.csv", "psam_pusb.csv")
DRAWS = 50
SEED = 2026121991

p, bound = 8, 20.0
TAUS = (0.25, 0.50, 0.75)
EPS = (0.5, 1.0, 5.0)
C = 6.0
FRAC_J, FRAC_G, FRAC_S = 0.33, 0.669, 0.001
CENTER = "AL"

COEF = ["intercept", "age", "education", "hours", "male", "hispanic",
        "white_alone", "government"]
COLUMNS = "SERIALNO SPORDER ST ADJINC AGEP ESR COW WAGP SCHL WKHP SEX HISP RAC1P".split()
STATES = dict(zip(
    [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
     27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56],
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI "
    "MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
))


def read_people(directory):
    """Read the 2019 person files in chunks and filter eligible wage earners."""
    frames, audit = [], []
    for name, expected in zip(DATA_FILES, (1658808, 1580745)):
        f = directory / name
        if not f.is_file():
            raise FileNotFoundError(f"Missing {name}. Supply both 2019 ACS person files.")
        count = complete = keep = 0
        print(f"Reading {name}", flush=True)
        with pd.read_csv(f, usecols=COLUMNS, chunksize=80000,
                         dtype={"SERIALNO": str}, encoding="utf-8-sig") as reader:
            for a in reader:
                count += len(a)
                good = a.notna().all(axis=1)
                complete += int(good.sum())
                ok = (good & a.AGEP.between(25, 64) & (a.ESR == 1) & a.COW.between(1, 5)
                      & (a.WAGP > 0) & (a.WKHP > 0) & a.SCHL.between(1, 24)
                      & (a.ADJINC > 0))
                z = a.loc[ok, COLUMNS].copy()
                keep += len(z)
                for col in COLUMNS:
                    if col != 'SERIALNO':
                        z[col] = z[col].astype('int32')
                frames.append(z)
        print(f"  Records {count:,}, eligible {keep:,}", flush=True)
        if count != expected:
            raise ValueError(f"Expected {expected:,} records in {name}, found {count:,}.")
        audit.append(dict(file=name, raw=count, complete=complete, eligible=keep))
    x = pd.concat(frames, ignore_index=True)
    del frames
    if (len(x) != 1076418 or set(x.ST) != set(STATES) or
            not x.ADJINC.eq(1010145).all() or not x.SEX.between(1, 2).all()
            or not x.RAC1P.between(1, 9).all() or not x.HISP.between(1, 24).all()):
        raise ValueError("Check the 2019 ACS release, eligible sample size and variable coding.")
    if x.duplicated(["SERIALNO", "SPORDER"]).any():
        raise ValueError("Duplicate person identifier.")
    if x.groupby("SERIALNO", sort=False).ST.nunique().max() > 1:
        raise ValueError("A SERIALNO group spans multiple jurisdictions.")
    return x, pd.DataFrame(audit)


def prepare(directory, seed):
    """Split sorted SERIALNO groups within each jurisdiction to prevent group overlap."""
    people, audit = read_people(directory)
    raw, rows = [], []
    for code, d in people.groupby("ST", sort=True):
        state = STATES[int(code)]
        # Sort group identifiers so the split is invariant to input order and chunk size.
        gid, unique = pd.factorize(d.SERIALNO, sort=True)
        G = len(unique)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, int(code)]))
        by_group = np.zeros(G, dtype=bool)
        by_group[rng.permutation(G)[:4 * G // 5]] = True
        train = by_group[gid]
        overlap = int(np.intersect1d(gid[train], gid[~train]).size)
        if train.all() or not train.any() or overlap:
            raise ArithmeticError(f"Invalid training and test split for {state}.")
        X = np.column_stack([np.ones(len(d)), (d.AGEP - 45) / 15, (d.SCHL - 16) / 5,
                             (d.WKHP - 40) / 15, d.SEX == 1, d.HISP > 1, d.RAC1P == 1,
                             d.COW.between(3, 5)]).astype(float, copy=False)
        # Use floating point for the income adjustment to avoid integer overflow.
        wage = d.WAGP.to_numpy(dtype=float) * (d.ADJINC.to_numpy(dtype=float) / 1.e6)
        y = np.log1p(wage)
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError(f"Nonfinite response or design at {state}.")
        raw.append((state, X[train], y[train], X[~train], y[~train]))
        lo, med, hi = np.quantile(y[train], [.25, .50, .75])
        rows.append(dict(ST=int(code), state=state, eligible=len(d), serials=G,
                         serials_train=int(by_group.sum()), serials_test=int((~by_group).sum()),
                         train=int(train.sum()), test=int((~train).sum()), overlap=overlap,
                         log_q25=lo, log_median=med, log_q75=hi))
    s = pd.DataFrame(rows)
    if not ((s.train + s.test == s.eligible).all() and s.eligible.sum() == len(people)
            and len(s) == 51 and s.test.min() > 0 and s.serials.sum() == people.SERIALNO.nunique()):
        raise ArithmeticError("Inconsistent group counts or sample sizes.")
    return raw, s, audit


def trans(x, y):
    d = np.maximum(1., np.linalg.norm(x, axis=1))
    X = x / d[:, None]
    if np.linalg.norm(X, axis=1).max() > 1. + 1e-12:
        raise ArithmeticError("Rescaled design rows must have norm at most one.")
    return X, y / d


def psi(u, tau):
    v = np.clip(u, -1., 1.)
    return (.5 - tau) + v * (.75 - .25 * v * v)


def gr(X, y, beta, h, tau):
    return X.T @ psi((X @ beta - y) / h, tau) / len(y)


def hs(X, y, beta, h):
    u = (X @ beta - y) / h
    weights = (.75 / h) * np.maximum(0., 1. - u * u)
    return (X.T * weights) @ X / len(y)


def score_loss(beta, X, y, h, tau):
    u = (X @ beta - y) / h
    v = np.clip(u, -1., 1.)
    a = (.5 - tau) + v * (.75 - .25 * v * v)
    return h * np.mean(u * a + (3. / 16) * (1. - v * v)**2), (X.T @ a) / len(y)


def plain(X, y, h, tau):
    """Solve box-constrained SQR. The diagonal regularization is only for initialization."""
    initial = np.linalg.solve(X.T @ X / len(X) + 1e-10 * np.eye(p), X.T @ y / len(X))
    fun = lambda t: gr(X, y, t, h, tau)
    he = lambda t: hs(X, y, t, h)
    b = root(fun, initial, jac=he, options={"xtol": 1e-10}).x
    if (not np.isfinite(b).all() or max(abs(b)) > bound
            or np.linalg.norm(fun(b)) > 1e-8):
        b = minimize(score_loss, np.clip(initial, -bound, bound), args=(X, y, h, tau),
                     jac=True, method="L-BFGS-B", bounds=[(-bound, bound)] * p,
                     options=dict(gtol=1e-11, ftol=1e-15, maxiter=1500, maxls=50)).x
    residual = np.max(np.abs(np.clip(b - fun(b), -bound, bound) - b))
    if not residual <= 1e-6:
        raise ArithmeticError(f"SQR projected gradient residual exceeds tolerance ({residual}).")
    return b


def penalty(X, y, t, h, tau, lam, offset, tol, residuals):
    """Solve the unconstrained penalized problem with offset eta_k - lambda q_k."""
    fun = lambda w: gr(X, y, w, h, tau) + lam * w + offset
    he = lambda w: hs(X, y, w, h) + lam * np.eye(p)
    b = t.copy()
    target = tol * lam
    for _ in range(10):
        g = fun(b)
        err = np.linalg.norm(g)
        if err < target:
            residuals.append(err)
            return b
        step = np.linalg.solve(he(b), g)
        b -= step
        if np.linalg.norm(step) > 2:
            break
    b = root(fun, t, jac=he, options={"xtol": 2e-12}).x
    if not np.linalg.norm(fun(b)) <= target:
        b = least_squares(fun, t, jac=he, gtol=1e-15, xtol=1e-14,
                          ftol=1e-14, max_nfev=300).x
    err = np.linalg.norm(fun(b))
    if not err <= target:
        raise ArithmeticError(f"Penalized fit residual {err} exceeds tolerance {target}.")
    residuals.append(err)
    return b


def _minimum_norm_box(m, rhs, bound):
    """Enumerate faces of the box to resolve singular quadratic objectives."""
    from itertools import product
    m = (m + m.T) / 2
    scale = np.max(np.abs(m))
    if scale == 0:
        return np.sign(rhs) * bound
    m, rhs = m / scale, rhs / scale
    if np.linalg.eigvalsh(m)[0] < -1e-10:
        raise ArithmeticError("The aggregate curvature matrix must be positive semidefinite.")
    cutoff = 16 * np.finfo(float).eps * len(rhs)

    def is_kkt(x):
        return np.max(np.abs(np.clip(x - (m @ x - rhs), -bound, bound) - x)) <= 1e-8

    best = None
    for pattern in product((0, -1, 1), repeat=len(rhs)):
        x = bound * np.asarray(pattern, dtype=float)
        free = np.flatnonzero(x == 0.)
        if best is not None and x @ x > best @ best:
            continue
        if len(free):
            a = m[np.ix_(free, free)]
            b = (rhs - m @ x)[free]
            x[free] = np.linalg.lstsq(a, b, rcond=cutoff)[0]
        if np.max(np.abs(x)) > bound + 1e-9:
            continue
        x = np.clip(x, -bound, bound)
        if is_kkt(x) and (best is None or x @ x < best @ best):
            best = x
            if len(free) == len(rhs):
                break
    if best is None:
        raise ArithmeticError("No point satisfied the box-constrained optimality conditions.")
    return best


def agg(H, anchors, w):
    m = np.einsum("k,kij->ij", w, H)
    rhs = np.einsum("k,kij,kj->i", w, H, anchors)
    if not (np.isfinite(m).all() and np.isfinite(rhs).all()):
        raise FloatingPointError("Nonfinite aggregate curvature or right-hand side.")
    if np.linalg.eigvalsh(m)[0] <= 1e-10:
        return _minimum_norm_box(m, rhs, bound)
    fit = np.linalg.solve(m, rhs)
    if max(abs(fit)) > bound:
        fit = minimize(lambda t: (.5 * t @ m @ t - t @ rhs, m @ t - rhs),
                       np.clip(fit, -bound, bound), jac=True, method="L-BFGS-B",
                       bounds=[(-bound, bound)] * p, options=dict(gtol=1e-10, ftol=1e-15)).x
    if not np.max(abs(np.clip(fit - (m @ fit - rhs), -bound, bound) - fit)) < 1e-6:
        raise ArithmeticError("The aggregated estimate failed the projected residual check.")
    return fit


def radial(rng, num, k):
    """Draw spherical Laplace vectors with uniform directions and Gamma(p, 1) radii."""
    g = rng.normal(size=(num, k, p))
    return g / np.linalg.norm(g, axis=2, keepdims=True) * rng.gamma(p, size=(num, k, 1))


def evaluate(raw, itau, num, seed):
    tau = TAUS[itau]
    ids = [a[0] for a in raw]
    ix, K = ids.index(CENTER), len(ids)
    nk = np.array([len(a[2]) for a in raw])
    n, w = int(nk.min()), nk / nk.sum()
    h = 1.5 * (p / n)**.4
    tol = min(1e-8, n**-2.)
    # Weight sites by training size and use pooled observations for the GSQR benchmark.
    data = [trans(x, y) for _, x, y, _, _ in raw]
    X, y = data[ix]
    Xt = np.vstack([a[3] for a in raw])
    yt = np.concatenate([a[4] for a in raw])
    P = np.vstack([a[0] for a in data])
    R = np.concatenate([a[1] for a in data])
    local = np.stack([plain(a, b, h, tau) for a, b in data])
    gs = plain(P, R, h, tau)
    cen = local[ix]
    eigen, U = np.linalg.eigh(hs(X, y, cen, h))
    ic = (U / np.maximum(eigen, n**-2.)) @ U.T
    # Check the weighted local gradients against the gradient on pooled records.
    pooled_grad = w @ np.stack([gr(a, b, cen, h, tau) for a, b in data])
    if not np.allclose(pooled_grad, gr(P, R, cen, h, tau), atol=1e-12, rtol=0):
        raise ArithmeticError("The weighted gradient differs from the pooled gradient.")
    csl = np.clip(cen - ic @ pooled_grad, -bound, bound)
    gs_loss, gs_grad = score_loss(gs, P, R, h, tau)
    gs_kkt = np.max(np.abs(np.clip(gs - gs_grad, -bound, bound) - gs))
    if not gs_kkt <= 1e-8:
        raise ArithmeticError("GSQR failed the convergence check.")
    audit = []
    oh = agg(np.stack([hs(a, b, u, h) for (a, b), u in zip(data, local)]), local, w)

    def transport(k, anchors):
        return agg(np.stack([hs(*data[k], b, h) for b in anchors]), anchors, w)

    rows, controls = [], []

    def assess(name, estimates):
        for r, beta in enumerate(np.atleast_2d(estimates), start=1):
            # Score each perturbed fit separately before averaging the results.
            train_loss = score_loss(beta, P, R, h, tau)[0]
            if not np.isfinite(train_loss) or train_loss < gs_loss - 1e-10:
                raise ArithmeticError(f"Invalid training objective for {name} relative to GSQR.")
            e = yt - Xt @ beta
            scores = np.maximum(tau * e, (tau - 1.) * e)
            loss = scores.mean()
            mae = np.abs(e).mean()
            if not np.isfinite(loss) or (tau == .5 and abs(2 * loss - mae) > 1.e-12):
                raise ArithmeticError("Check loss verification failed.")
            rows.append(dict(tau=tau, method=name, draw=r, loss=loss, mae=mae,
                             train_smooth=train_loss, gap_vs_gsqr=train_loss - gs_loss,
                             distance=np.linalg.norm(beta - gs),
                             below_or_equal=np.mean(e <= 0.), **dict(zip(COEF, beta))))

    for name, beta in [("GSQR", gs), ("CSL", csl), ("CEN", cen), ("AVG", w @ local),
                       ("OH", oh), ("CTD", transport(ix, local))]:
        assess(name, beta)
    q = np.stack([a.T @ (C * np.clip(b, -1., 1.)) / len(b) for a, b in data])
    # Use a separate stream for each (tau, epsilon) pair.
    for ep in EPS:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2019, 62, itau, int(10 * ep)]))
        noise, guard = radial(rng, num, K), radial(rng, num, K)
        noise[:, ix] = guard[:, ix] = 0.
        residuals = []
        lam = .75 / (n * h * np.expm1(FRAC_J * ep))
        b = 2 * (max(tau, 1 - tau) + C * lam) / (nk * FRAC_G * ep)
        bg = 2 * tol / (ep * FRAC_S)
        # Use unperturbed fits for initialization and the central fit for correction.
        nominal = np.stack([penalty(V, Z, t, h, tau, lam, -lam * qq, tol, residuals)
                            for (V, Z), t, qq in zip(data, local, q)])
        # The diagnostic keeps the penalty and correction but removes both perturbations.
        unperturbed = nominal + cen - nominal[ix]
        unperturbed[ix] = cen
        beta0 = transport(ix, unperturbed)
        err0 = yt - Xt @ beta0
        controls.append(dict(tau=tau, epsilon=ep, penalty_lambda=lam,
                             control_loss=np.maximum(tau * err0, (tau - 1) * err0).mean()))
        anchors = np.empty((num, K, p))
        anchors[:, ix] = cen
        for j, (V, Z) in enumerate(data):
            if j == ix:
                continue
            for r in range(num):
                offset = -lam * q[j] + b[j] * noise[r, j]
                u = penalty(V, Z, nominal[j], h, tau, lam, offset, tol, residuals)
                message = u + bg * guard[r, j]
                anchors[r, j] = message + cen - nominal[ix]
        assess(f"DPCTD{ep:g}", np.stack([transport(ix, a) for a in anchors]))
        if len(residuals) != K + num * (K - 1):
            raise ArithmeticError("Unexpected number of penalized fits.")
        audit.append(dict(tau=tau, epsilon=ep, h=h, n_min=n, N_train=len(R), N_test=len(yt),
                          gsqr_train=gs_loss, gsqr_max_grad=np.max(abs(gs_grad)),
                          gsqr_projected_residual=gs_kkt, lambda_value=lam, delta_n=tol,
                          residual_limit=lam * tol, max_residual=max(residuals),
                          n_penalized_solves=len(residuals), n_draws=num))
        print(f"  tau={tau:.2f}  epsilon={ep:g}  draws={num}", flush=True)
    return rows, audit, controls


def run(directory, out, draws, seed, mode, make_figures):
    start = time.perf_counter()
    raw, sizes, inputs = prepare(directory, seed)
    n = int(sizes.train.min())
    h = 1.5 * (p / n)**.4
    med = np.median(np.concatenate([item[2] for item in raw]))
    print(f"Sites {len(raw)}, training size {sizes.train.sum():,}, test size {sizes.test.sum():,}, "
          f"minimum training size {n:,}, h={h:.8f}", flush=True)
    if seed == SEED and (sizes.train.sum(), sizes.test.sum(), n, sizes.train.max(),
                         int(sizes.loc[sizes.state.eq(CENTER), "train"].iloc[0])) != (861467, 214951, 1525, 102065, 11839):
        raise ValueError("The ACS split differs from the sample in Section 6.2.")
    # Use log wages before row scaling and whiskers within 1.5 interquartile ranges.
    boxes = []
    for state, _, y, _, ytest in raw:
        q1, q2, q3 = np.quantile(y, [.25, .5, .75])
        margin = 1.5 * (q3 - q1)
        boxes.append(dict(state=state, train=len(y), test=len(ytest),
            whislo=y[y >= q1 - margin].min(), q1=q1, med=q2, q3=q3,
            whishi=y[y <= q3 + margin].max(), pooled=med))
    boxes = pd.DataFrame(boxes).sort_values(["med", "state"]).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(out / "box_stats_51.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    sizes.to_csv(out / "sizes.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    # Compute the pooled median over all 51 jurisdictions before selecting 20 states.
    shown = boxes.loc[boxes.state != "DC"].sort_values(["med", "state"]).head(20)
    if seed == SEED and set(shown.state) != set(FIGURE_STATES):
        raise ValueError("The default training split gives a different set of states for Figure 6.")
    if mode == "boxplot":
        plot_20(boxes, out)
        return
    records, diagnostics, controls = [], [], []
    for j, tau in enumerate(TAUS):
        rows, audit, check = evaluate(raw, j, draws, seed)
        records.extend(rows)
        diagnostics.extend(audit)
        controls.extend(check)
        print(f"tau={tau:.2f}, elapsed {time.perf_counter()-start:.1f} s", flush=True)
    x = pd.DataFrame(records)
    audit = pd.DataFrame(diagnostics)
    controls = pd.DataFrame(controls)
    by_tau = x[x.method.eq("CTD")].set_index('tau')
    x["distance_to_ctd"] = np.linalg.norm(
        x[COEF].to_numpy() - by_tau.loc[x.tau, COEF].to_numpy(), axis=1)
    x["distance2_to_ctd"] = x.distance_to_ctd**2
    cols = ["loss", "mae", "train_smooth", "gap_vs_gsqr", "distance", "distance_to_ctd",
            "distance2_to_ctd", "below_or_equal"] + COEF
    g = x.groupby(['tau', 'method'], sort=False)
    avg = g[cols].mean()
    avg['draws'] = g.size()
    avg['loss_mcse'] = g.loss.std(ddof=1) / np.sqrt(avg.draws)
    summary = avg.reset_index()
    private = summary.method.str.startswith('DPCTD')
    diag = summary.loc[private, ['tau', 'method', 'loss', 'loss_mcse', 'distance_to_ctd', 'distance2_to_ctd']].copy()
    diag['epsilon'] = diag.method.str[5:].astype(float)
    diag['ctd_loss'] = diag.tau.map(by_tau.loss)
    diag['abs_mean_loss_gap'] = abs(diag.loss - diag.ctd_loss)
    diag = diag.merge(controls, on=['tau', 'epsilon'], validate='one_to_one')
    if (len(summary) != 27 or len(diag) != 9 or not
            (summary.loc[private, 'draws'] == draws).all() or not
            (summary.loc[~private, 'draws'] == 1).all() or
            len(x) != 3 * (6 + 3 * draws) or not (audit.max_residual <= audit.residual_limit).all()):
        raise ArithmeticError("Incomplete fits or numerical residuals above tolerance.")
    if not np.isfinite(x[cols].to_numpy()).all() or x.gap_vs_gsqr.min() < -1e-10:
        raise ArithmeticError("Nonfinite fit or invalid objective relative to GSQR.")
    if x.duplicated(["tau", "method", "draw"]).any():
        raise ArithmeticError("Duplicate method, quantile and draw combination.")
    for name, df in [('input_counts', inputs), ('by_draw', x), ('summary', summary),
                    ('diagnostics', audit), ('dp_control', diag)]:
        df.to_csv(out / (name + '.csv'), index=False, float_format='%.17g', encoding='utf-8-sig')
    lines = [
      f'Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}',
      f'seed={seed}, draws={draws}, center={CENTER}, p={p}, bound={bound}',
      f'raw={inputs.raw.sum()}, eligible={sizes.eligible.sum()}, unique identifiers={sizes.serials.sum()}',
      'Within each jurisdiction, assign floor(4G/5) distinct SERIALNO groups to training without replacement.',
      f'Train={sizes.train.sum()}, test={sizes.test.sum()}, test jurisdictions={(sizes.test>0).sum()}, shared groups={sizes.overlap.sum()}',
      f'WAGP adjusted by ADJINC*1e-6. Pooled training median log response={med:.12g}.',
      f'n_min={n}, h={h:.15g}, C={C}, budget shares={(FRAC_J,FRAC_G,FRAC_S)}',
      'GSQR has the lowest pooled smoothed training objective at each quantile (tolerance 1e-10).',
      f'Maximum absolute GSQR gradient component={audit.gsqr_max_grad.max():.10g}',
      f'Penalized solves checked={audit.n_penalized_solves.sum()}',
      f'Largest residual to tolerance ratio={(audit.max_residual/audit.residual_limit).max():.10g}',
      f'Maximum private test-loss MCSE={summary.loss_mcse.max():.10g}',
      'The pooled median, estimation and scoring use all 51 jurisdictions.']
    (out / 'run_info.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    export_results(out, out, make_figures)
    print(f"Elapsed time {time.perf_counter()-start:.1f} s.")


FIGURE_STATES = {
    "MS": "Mississippi", "AR": "Arkansas", "AL": "Alabama", "ID": "Idaho",
    "ME": "Maine", "MT": "Montana", "NM": "New Mexico", "OK": "Oklahoma",
    "WV": "West Virginia", "FL": "Florida", "SD": "South Dakota", "NV": "Nevada",
    "SC": "South Carolina", "MO": "Missouri", "IN": "Indiana", "KY": "Kentucky",
    "NC": "North Carolina", "TN": "Tennessee", "LA": "Louisiana", "IA": "Iowa",
}


METHODS = ("GSQR", "CSL", "CEN", "AVG", "OH", "CTD", "DPCTD0.5", "DPCTD1", "DPCTD5")


def export_table(scores, out):
    a = scores.set_index(["method", "tau"])
    if len(a) != 27 or not a.index.is_unique or set(a.index) != set((m, t) for m in METHODS for t in TAUS):
        raise ValueError("Expected nine methods and three quantile levels.")
    rows = []
    for code in METHODS:
        if code.startswith("DPCTD"):
            ep = code[5:]
            name = "DP-CTD-SQR (epsilon=" + ep + ")"
        else:
            name = code if code == "GSQR" else code + "-SQR"
        row = {}
        for field, prefix, scale, digits in (("distance", "Distance", 1, 4), ("loss", "Loss", 1, 4),
                                            ("below_or_equal", "Share_pct", 100, 2)):
            for t in TAUS:
                v = a.at[(code, t), field] * scale
                if not np.isfinite(v):
                    raise ArithmeticError("Nonfinite summary statistic.")
                row[f"{prefix}_{t:.2f}"] = f"{v:.{digits}f}"
        rows.append({"Method": name, **row})
    table = pd.DataFrame(rows)
    table.to_csv(out / "paper_table.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


def plot_20(s, out):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import inspect
    # Rank by median training wage and break ties by state abbreviation.
    sub = s.loc[s.state.ne("DC")].sort_values(["med", "state"]).head(20).copy()
    sub["name"] = sub.state.map(FIGURE_STATES).fillna(sub.state)
    sub = sub.sort_values(["med", "state"])
    if len(sub) != 20 or sub.state.nunique() != 20:
        raise ValueError("Expected twenty distinct states in Figure 6.")
    sub.to_csv(out / "box_stats_20.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    pooled = s.pooled.iloc[0]
    style = {"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 11.5,
           "text.usetex": False, "pdf.fonttype": 42, "axes.linewidth": 0.7}
    with mpl.rc_context(style):
        fig = Figure(figsize=(9.1, 5.5))
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        fig.subplots_adjust(left=.167, right=.98, bottom=.113, top=.923)
        direction = ({"orientation": "horizontal"} if "orientation" in inspect.signature(ax.bxp).parameters
                   else {"vert": False})
        fields = ["whislo", "q1", "med", "q3", "whishi"]
        ax.bxp(sub[fields].to_dict("records"), widths=.57, showfliers=False, patch_artist=True,
               manage_ticks=False, **direction,
               boxprops=dict(facecolor="#76B0CE", edgecolor="#183443", linewidth=.7),
               medianprops=dict(color="white", linewidth=1.65),
               whiskerprops=dict(color="#1c2d35", linewidth=.71),
               capprops=dict(color="#1c2d35", linewidth=.71))
        ax.set_yticks(np.arange(1, 21))
        ax.set_yticklabels(sub.name.tolist(), fontsize=10.7)
        ax.set_ylim(.38, 20.62)
        ax.set_xlim(sub.whislo.min() - .14, sub.whishi.max() + .14)
        ax.axvline(pooled, color="#151515", ls="--", lw=1.1, zorder=3,
                   label=f"Pooled training median, all 51 jurisdictions (USD {np.expm1(pooled):,.0f})")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(direction="in", length=3, width=.65, pad=5)
        ax.set_xlabel("log(1 + adjusted annual wage)", fontsize=11.8, labelpad=6)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.008), frameon=False,
                  borderaxespad=0, handlelength=2.8, fontsize=11)
        fig.savefig(out / "Fig6.pdf", bbox_inches="tight", pad_inches=.052,
                    metadata={"CreationDate": None, "ModDate": None})
        fig.clear()
    print(f"Pooled median annual wage across all training records is USD {np.expm1(pooled):,.2f}.")


def export_results(src, out, plot=True):
    out.mkdir(parents=True, exist_ok=True)
    def read(name):
        return pd.read_csv(src / name, float_precision="round_trip", encoding="utf-8-sig")
    s = read("box_stats_51.csv")
    sizes = read("sizes.csv")
    j = s.merge(sizes, on="state", validate="one_to_one", suffixes=("", "_check"))
    if (len(s) != 51 or len(j) != 51 or s.pooled.nunique() != 1 or
        (s.train.sum() + s.test.sum()) != 1076418 or not (s.test > 0).all() or
        not (j.train_check == j.train).all() or not (j.test_check == j.test).all()
        or sizes.overlap.sum() != 0 or not np.allclose(j.log_median, j.med, rtol=0, atol=1.e-12)):
        raise ValueError("Inconsistent site counts, sample splits or median wages.")
    export_table(read("summary.csv"), out)
    if plot:
        plot_20(s, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR, help="2019 ACS person CSV directory")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--mode", choices=("full", "boxplot", "redraw"), default="full")
    parser.add_argument("--draws", type=int, default=DRAWS, help="Perturbations per quantile and budget")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-plot", action="store_true", help="Omit Figure 6")
    parser.add_argument("--source", type=Path, help="Saved summary directory for redraw mode")
    args = parser.parse_args(argv)
    if args.draws < 2 or args.seed < 0:
        parser.error("Require at least two draws and a nonnegative seed.")
    if args.mode == "boxplot" and args.no_plot:
        parser.error("Boxplot mode requires plotting.")
    if args.source and args.mode != "redraw":
        parser.error("--source requires redraw mode.")
    label = "run" if (args.draws, args.seed) == (DRAWS, SEED) else f"run_{args.draws}_{args.seed}"
    if args.mode == "redraw":
        src = args.source or RESULTS / label
        required = ("summary.csv", "sizes.csv", "box_stats_51.csv")
        if not all((src / name).is_file() for name in required):
            parser.error("Select a complete run with --source or run the full analysis first.")
        export_results(src, args.out or RESULTS / "redraw", not args.no_plot)
        return
    if not all((args.input / name).is_file() for name in DATA_FILES):
        parser.error("Use --input to specify the directory containing psam_pusa.csv and psam_pusb.csv.")
    out = args.out or RESULTS / ("boxplot" if args.mode == "boxplot" else label)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.input, out, args.draws, args.seed, args.mode, not args.no_plot)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
