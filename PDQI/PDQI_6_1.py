"""Section 6.1. Beijing air quality with Aotizhongxin as the central station (Table 7)."""

import argparse
import os
import sys
import time
import zipfile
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
DATA_DIR = ROOT / "data" / "beijing"
RESULTS = ROOT / "results" / "6_1"
DRAWS = 50
SEED = 2026121991

p = 8
bound = 20.0
TAUS = (0.25, 0.50, 0.75)
EPS = (0.5, 1.0, 5.0)
C = 6.0
FRAC_J, FRAC_G, FRAC_S = 0.33, 0.669, 0.001
CENTER = "Aotizhongxin"
STATIONS = ("Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
            "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan",
            "Wanliu", "Wanshouxigong")
WEATHER = ["TEMP", "DEWP", "PRES", "WSPM", "RAIN"]
COEF = ["intercept"] + WEATHER + ["sin_hour", "cos_hour"]
COLUMNS = ["station", "year", "month", "day", "hour", "PM2.5"] + WEATHER
SPLIT = pd.Timestamp("2016-03-01")
FIRST = "2013-03-01 00:00"
LAST = "2017-02-28 23:00"


def station_files(path):
    """Read the twelve station CSV files from a directory or ZIP archive."""
    def keep(name):
        name = Path(name).name.lower()
        return name.startswith("prsa_data_") and name.endswith(".csv")

    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.is_file() and keep(f))
        if not files:
            sub = path / "PRSA_Data_20130301-20170228"
            if sub.is_dir():
                files = sorted(f for f in sub.iterdir() if f.is_file() and keep(f))
        if len(files) != 12:
            raise ValueError(f"Expected 12 station files, found {len(files)}.")
        for file in files:
            yield pd.read_csv(file, usecols=COLUMNS)
    elif path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = sorted(name for name in z.namelist() if keep(name))
            if len(names) != 12:
                raise ValueError(f"Expected 12 station files in the ZIP, found {len(names)}.")
            for name in names:
                with z.open(name) as file:
                    yield pd.read_csv(file, usecols=COLUMNS)
    else:
        raise FileNotFoundError("Supply the Beijing station directory or ZIP archive.")


def read_stations(path):
    """Check the hourly grid before removing missing responses and encoding covariates."""
    expected = pd.date_range(FIRST, LAST, freq="h")
    records, report = {}, []
    for df in station_files(path):
        if df.station.isna().any() or df.station.nunique() != 1:
            raise ValueError("Each station file must identify exactly one station.")
        site = str(df.station.iloc[0])
        if site not in STATIONS or site in records:
            raise ValueError("Unknown or duplicate station.")
        times = pd.to_datetime(df[["year", "month", "day", "hour"]], errors="raise")
        df.index = pd.DatetimeIndex(times)
        df = df.sort_index()
        if not df.index.equals(expected):
            raise ValueError(f"The hourly series for {site} does not match the study period.")
        total = len(df)
        df = df.loc[df["PM2.5"].notna()]
        train = df.index < SPLIT
        if (df.index[train].to_period("M").nunique() != 36 or
                df.index[~train].to_period("M").nunique() != 12):
            raise ValueError(f"Invalid number of training or test months at {site}.")
        weather = df[WEATHER].to_numpy(dtype=float)
        u = (weather - [10., 0., 1010., 2., 0.]) / [15., 15., 15., 2., 5.]
        missing = np.isnan(u)
        u[missing] = 0.
        angle = df.hour.to_numpy() * 2 * np.pi / 24
        X = np.column_stack([np.ones(len(df)), u, np.sin(angle), np.cos(angle)])
        pm = df["PM2.5"].to_numpy(dtype=float)
        if (pm < 0).any() or not (np.isfinite(X).all() and np.isfinite(pm).all()):
            raise ValueError(f"Invalid weather or PM2.5 measurements at {site}.")
        y = np.log1p(pm)
        # Fit with rescaled records and score on the original log response scale.
        records[site] = (site, X[train], y[train], X[~train], y[~train])
        report.append(dict(site=site, raw=total, missing_pm=total - len(df),
                           missing_weather_rows=int(missing.any(axis=1).sum()),
                           train=int(train.sum()), test=int((~train).sum())))
    if set(records) != set(STATIONS):
        raise ValueError("Expected all twelve Beijing stations.")
    sizes = pd.DataFrame(report).sort_values("site").reset_index(drop=True)
    observed = (sizes.raw.sum(), sizes.missing_pm.sum(), sizes.train.sum(),
                sizes.test.sum(), sizes.train.min(), sizes.train.max())
    # Validate the public data version. Compute weights and bandwidth from observed counts.
    if observed != (420768, 8739, 309276, 102753, 25489, 26033):
        raise ValueError(f"Unexpected sample sizes for the Beijing data {observed}.")
    return [records[site] for site in STATIONS], sizes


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
    # Check uniqueness of the ordinary fit independently of privacy calibration.
    if np.linalg.eigvalsh(he(b))[0] <= 0:
        raise ArithmeticError("The ordinary SQR Hessian is singular at the solution.")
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

    def transport(anchors):
        # Use only the fixed central sample to evaluate curvature at each anchor.
        return agg(np.stack([hs(X, y, b, h) for b in anchors]), anchors, w)

    rows = []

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
                       ("OH", oh), ("CTD", transport(local))]:
        assess(name, beta)
    q = np.stack([a.T @ (C * np.clip(b, -1., 1.)) / len(b) for a, b in data])
    # Use a separate stream for each (tau, epsilon) pair.
    for ep in EPS:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 36, 12, itau, int(10 * ep)]))
        # Leave the center unperturbed while preserving the order of random draws.
        noise, guard = radial(rng, num, K), radial(rng, num, K)
        noise[:, ix] = guard[:, ix] = 0.
        residuals = []
        lam = .75 / (n * h * np.expm1(FRAC_J * ep))
        b = 2 * (max(tau, 1 - tau) + C * lam) / (nk * FRAC_G * ep)
        bg = 2 * tol / (ep * FRAC_S)
        # Use unperturbed fits for initialization and the central fit for correction.
        nominal = np.stack([penalty(V, Z, t, h, tau, lam, -lam * qq, tol, residuals)
                            for (V, Z), t, qq in zip(data, local, q)])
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
        assess(f"DPCTD{ep:g}", np.stack([transport(a) for a in anchors]))
        if len(residuals) != K + num * (K - 1):
            raise ArithmeticError("Unexpected number of penalized fits.")
        audit.append(dict(tau=tau, epsilon=ep, h=h, n_min=n, N_train=len(R), N_test=len(yt),
                          n_center=int(nk[ix]), center=CENTER,
                          guard_scale=bg, min_external_scale=b[np.arange(K) != ix].min(),
                          max_external_scale=b[np.arange(K) != ix].max(),
                          gsqr_train=gs_loss, gsqr_max_grad=np.max(abs(gs_grad)),
                          gsqr_projected_residual=gs_kkt, lambda_value=lam, delta_n=tol,
                          residual_limit=lam * tol, max_residual=max(residuals),
                          n_penalized_solves=len(residuals), n_draws=num))
        print(f"  tau={tau:.2f}  epsilon={ep:g}  draws={num}", flush=True)
    return rows, audit


ORDER = ("GSQR", "CSL", "CEN", "AVG", "OH", "CTD") + tuple(f"DPCTD{ep:g}" for ep in EPS)


def format_method(code):
    if code.startswith("DPCTD"):
        return f"DP-CTD-SQR (epsilon={code[5:]})"
    return "GSQR" if code == "GSQR" else code + "-SQR"


def paper_table(summary):
    """Round summary measures only for Table 7."""
    info = summary.set_index(["method", "tau"])
    rows = []
    for code in ORDER:
        formatted = {}
        for label, field, digits in [("Distance", "mean_l2_distance_to_gsqr", 4),
                                     ("Loss", "mean_test_check_loss", 4),
                                     ("Share_pct", "mean_test_share_percent", 2)]:
            for tau in TAUS:
                formatted[f"{label}_{tau:.2f}"] = f"{info.loc[(code,tau),field]:.{digits}f}"
        rows.append({"Method": format_method(code), **formatted})
    return pd.DataFrame(rows)


def run(path, out, draws, seed):
    start = time.perf_counter()
    raw, sizes = read_stations(path)
    print("Central station", CENTER, flush=True)
    print(sizes.to_string(index=False))
    print(f"Training size {sizes.train.sum():,}, test size {sizes.test.sum():,}, h={1.5*(p/int(sizes.train.min()))**.4:.12f}")
    rows, diagnostics = [], []
    for j, tau in enumerate(TAUS):
        batch, checks = evaluate(raw, j, draws, seed)
        rows.extend(batch)
        diagnostics.extend(checks)
        print(f"tau={tau:.2f}, elapsed {time.perf_counter()-start:.1f} s", flush=True)
    runs = pd.DataFrame(rows)
    runs["share_percent"] = 100 * runs["below_or_equal"]
    audit = pd.DataFrame(diagnostics)
    groups = runs.groupby(["method", "tau"], sort=False)
    index = pd.MultiIndex.from_product([ORDER, TAUS], names=["method", "tau"])
    summary = groups.agg(
        number_of_fits=("draw", "size"),
        mean_l2_distance_to_gsqr=("distance", "mean"),
        mean_test_check_loss=("loss", "mean"),
        mean_test_share_percent=("share_percent", "mean"),
        mean_excess_smoothed_training_loss_unscaled=("gap_vs_gsqr", "mean")
    ).reindex(index)
    # Monte Carlo errors measure variation over privacy draws for a fixed data split.
    for col in ("loss", "distance", "share_percent"):
        summary[col + "_mcse"] = groups[col].std(ddof=1) / np.sqrt(summary["number_of_fits"])
    summary = summary.reset_index()
    summary.insert(0, "dataset", "Beijing")
    summary.insert(1, "center", CENTER)
    private = summary.method.str.startswith("DPCTD")
    if (len(runs) != 3 * (6 + 3 * draws) or len(audit) != 9 or
            not (summary.loc[private, "number_of_fits"] == draws).all() or
            not (summary.loc[~private, "number_of_fits"] == 1).all()):
        raise ArithmeticError("Unexpected number of estimates for a method, quantile or budget.")
    if not (audit.max_residual <= audit.residual_limit).all():
        raise ArithmeticError("Penalized fit residual exceeds tolerance.")
    if (runs.duplicated(["method", "tau", "draw"]).any()
            or not np.isfinite(runs.select_dtypes(include=[np.number]).to_numpy()).all()):
        raise ArithmeticError("Duplicate or nonfinite replication results.")
    table = paper_table(summary)
    L = summary.pivot(index="tau", columns="method", values="mean_test_check_loss")
    vs_gs = 100 * (L.CTD / L.GSQR - 1).abs().max()
    vs_avg = (L.CTD - L.AVG).abs().max()
    vs_ctd = (L.DPCTD5 - L.CTD).abs().max()
    out.mkdir(parents=True, exist_ok=True)
    for filename, frame in [("sizes", sizes), ("by_draw", runs), ("scores", summary),
                            ("diagnostics", audit), ("paper_table", table)]:
        frame.to_csv(out / (filename + ".csv"), index=False, encoding="utf-8-sig", float_format="%.17g")
    lines = [
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}",
        f"center={CENTER}, p={p}, bound={bound}, seed={seed}, draws per (tau, epsilon)={draws}",
        f"Train 2013-03-01 through 2016-02-29: {sizes.train.sum()}",
        f"Test 2016-03-01 through 2017-02-28: {sizes.test.sum()}",
        f"n_min={sizes.train.min()}, n_max={sizes.train.max()}, h={audit.h.iloc[0]:.15g}, C={C}",
        f"Budget fractions (J, g, s)=({FRAC_J}, {FRAC_G}, {FRAC_S})",
        f"Number of scored fits={len(runs)}, including {int(private.sum()*draws)} perturbed fits",
        "GSQR has the smallest pooled smoothed training objective among scored fits (tolerance 1e-10).",
        f"Maximum absolute GSQR gradient component={audit.gsqr_max_grad.max():.10g}",
        f"Penalized solves checked={audit.n_penalized_solves.sum()}",
        f"Maximum residual divided by tolerance={(audit.max_residual/audit.residual_limit).max():.10g}",
        f"Maximum absolute relative CTD vs GSQR test loss difference (%)={vs_gs:.10g}",
        f"Maximum absolute CTD vs AVG test loss difference={vs_avg:.10g}",
        f"Maximum absolute DP (epsilon=5) vs CTD test loss difference={vs_ctd:.10g}",
        f"Maximum test-loss Monte Carlo standard error (privacy draws)={summary.loss_mcse.max():.10g}",
        "", table.to_string(index=False)]
    (out / "run_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("\n", table.to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR, help="Station CSV directory or ZIP")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--draws", type=int, default=DRAWS, help="Perturbations per quantile and budget")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if args.draws < 2 or args.seed < 0:
        parser.error("Require at least two draws and a nonnegative seed.")
    path = args.input
    if not path.exists() and path.with_suffix(".zip").is_file():
        path = path.with_suffix(".zip")
    if not path.is_dir() and not (path.is_file() and path.suffix.lower() == ".zip"):
        parser.error("Use --input to specify a directory or ZIP with the 12 Beijing station files.")
    label = "run" if (args.draws, args.seed) == (DRAWS, SEED) else f"run_{args.draws}_{args.seed}"
    with threadpool_limits(limits=1, user_api="blas"):
        run(path, args.out or RESULTS / label, args.draws, args.seed)


if __name__ == "__main__":
    main([] if "ipykernel" in sys.modules else None)
