"""Section 6.3. Sensitivity of CTD-SQR to the choice of the central node (Table 9)."""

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
from scipy.optimize import minimize, root
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BEIJING_DIR = ROOT / "data" / "beijing"
ACS_DIR = ROOT / "data" / "acs"
RESULTS = ROOT / "results" / "6_3"
SEED = 2026121991

p, bound = 8, 20.0
TAUS = (0.25, 0.50, 0.75)
DISPLAY = {
    "Beijing": ("Aotizhongxin", "Guanyuan", "Wanliu"),
    "ACS": ("AL", "CA", "NY")
}
DISPLAY_NAMES = {"AL": "Alabama", "CA": "California", "NY": "New York"}
DATA_FILES = ("psam_pusa.csv", "psam_pusb.csv")

STATIONS = ("Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
            "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan",
            "Wanliu", "Wanshouxigong")
WEATHER = ["TEMP", "DEWP", "PRES", "WSPM", "RAIN"]
BJ_COLUMNS = ["station", "year", "month", "day", "hour", "PM2.5"] + WEATHER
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
            yield pd.read_csv(file, usecols=BJ_COLUMNS)
    elif path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = sorted(name for name in z.namelist() if keep(name))
            if len(names) != 12:
                raise ValueError(f"Expected 12 station files in the ZIP, found {len(names)}.")
            for name in names:
                with z.open(name) as file:
                    yield pd.read_csv(file, usecols=BJ_COLUMNS)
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


ACS_COLUMNS = "SERIALNO SPORDER ST ADJINC AGEP ESR COW WAGP SCHL WKHP SEX HISP RAC1P".split()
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
        with pd.read_csv(f, usecols=ACS_COLUMNS, chunksize=80000,
                         dtype={"SERIALNO": str}, encoding="utf-8-sig") as reader:
            for a in reader:
                count += len(a)
                good = a.notna().all(axis=1)
                complete += int(good.sum())
                ok = (good & a.AGEP.between(25, 64) & (a.ESR == 1) & a.COW.between(1, 5)
                      & (a.WAGP > 0) & (a.WKHP > 0) & a.SCHL.between(1, 24)
                      & (a.ADJINC > 0))
                z = a.loc[ok, ACS_COLUMNS].copy()
                keep += len(z)
                for col in ACS_COLUMNS:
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


def prepare_acs(directory, seed):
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
    if np.linalg.eigvalsh(he(b))[0] <= 0:
        raise ArithmeticError("The ordinary SQR Hessian is singular at the solution.")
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


def rotate_centers(dataset, raw):
    sites = [row[0] for row in raw]
    nk = np.array([len(row[2]) for row in raw], dtype=int)
    nt = np.array([len(row[4]) for row in raw], dtype=int)
    n = int(nk.min())
    weights = nk / nk.sum()
    h = 1.5 * (p / n) ** 0.4
    if not np.isclose(weights.sum(), 1.0) or np.any(nt <= 0):
        raise ValueError("Invalid site weights or test sample sizes.")
    print(f"\n{dataset}  K={len(sites)}  N_train={nk.sum():,}  N_test={nt.sum():,}"
          f"  n_min={n:,}  h={h:.10f}", flush=True)

    # Rescale training rows only. Test covariates and log responses keep their original scale.
    train = [trans(x, y) for _, x, y, _, _ in raw]
    xt = np.vstack([row[3] for row in raw])
    yt = np.concatenate([row[4] for row in raw])
    losses, details = [], []
    for tau in TAUS:
        local = np.stack([plain(x, y, h, tau) for x, y in train])
        if local.shape != (len(sites), p) or not np.isfinite(local).all():
            raise ArithmeticError("Missing or nonfinite local estimate.")
        for j, (xc, yc) in enumerate(train):
            # Only the sample used to evaluate the Hessians changes with the central node.
            matrices = np.stack([hs(xc, yc, theta, h) for theta in local])
            theta_ctd = agg(matrices, local, weights)
            H = np.einsum("k,kij->ij", weights, matrices)
            rhs = np.einsum("k,kij,kj->i", weights, matrices, local)
            residual = np.max(abs(np.clip(theta_ctd - (H @ theta_ctd - rhs),
                                           -bound, bound) - theta_ctd))
            if not np.isfinite(residual) or residual > 1.e-6:
                raise ArithmeticError(f"Aggregation failed the optimality check for {dataset}, {sites[j]}, tau={tau}.")

            # Evaluate every center on the same pooled test sample.
            u = yt - xt @ theta_ctd
            loss = np.maximum(tau * u, (tau - 1.) * u).mean()
            equivalent = np.mean(u * (tau - (u < 0.)))
            if not np.isfinite(loss) or abs(loss - equivalent) > 1.e-12:
                raise ArithmeticError("The two forms of test check loss disagree.")
            if tau == 0.50 and abs(2 * loss - np.mean(abs(u))) > 1.e-12:
                raise ArithmeticError("Median check loss must equal half the mean absolute error.")

            c = sites[j]
            key = dict(dataset=dataset, central_node=c, n_c=int(nk[j]), tau=tau)
            losses.append(dict(**key, mean_test_check_loss=float(loss),
                               default_center=(c == DISPLAY[dataset][0]),
                               shown_in_table=(c in DISPLAY[dataset])))
            details.append(dict(**key, h=h, n_min=n, training_size=int(nk.sum()),
                                test_size=len(yt), min_eigenvalue=np.linalg.eigvalsh(H)[0],
                                projected_residual=residual,
                                **{f"theta_{i}": t for i, t in enumerate(theta_ctd)}))
        print(f"  tau={tau:.2f}  centers={len(sites)}", flush=True)
    return pd.DataFrame(losses), pd.DataFrame(details)


def check_and_summarize(losses):
    required = ["dataset", "central_node", "n_c", "tau", "mean_test_check_loss"]
    if any(c not in losses for c in required):
        raise ValueError("Missing dataset, central node, sample size, quantile or test loss.")
    if set(losses.dataset) != set(DISPLAY) or losses[required].isna().any().any():
        raise ValueError("Complete Beijing and ACS results are required.")
    if losses.duplicated(["dataset", "central_node", "tau"]).any():
        raise ValueError("Duplicate center and quantile combination.")
    if not np.isfinite(losses.mean_test_check_loss).all() or (losses.mean_test_check_loss < 0.).any():
        raise ValueError("Losses must be finite and nonnegative.")

    paper, ranges = [], []
    for dataset, selected in DISPLAY.items():
        block = losses.loc[losses.dataset.eq(dataset)]
        sites = STATIONS if dataset == "Beijing" else tuple(STATES.values())
        mat = block.pivot(index="central_node", columns="tau", values="mean_test_check_loss")
        nc = block.groupby("central_node").n_c
        if (set(mat.index) != set(sites) or set(mat.columns) != set(TAUS)
                or mat.isna().any().any() or (nc.nunique() != 1).any()
                or (block.n_c <= 0).any() or (block.n_c % 1 != 0).any()):
            raise ValueError(f"Incomplete centers, quantiles or training counts for {dataset}.")
        for c in selected:
            row = {"Data": dataset, "Central node": DISPLAY_NAMES.get(c, c),
                   "n_c": int(nc.first().loc[c])}
            row.update({f"tau_{t:.2f}": f"{mat.at[c,t]:.4f}" for t in TAUS})
            paper.append(row)
        for scope, centers in (("shown", selected), ("all", sites)):
            for t in TAUS:
                x = mat.loc[list(centers), t]
                baseline = float(mat.at[selected[0], t])
                spread = float(x.max() - x.min())
                ranges.append(dict(dataset=dataset, scope=scope, n_centers=len(x),
                                   tau=t, minimum=x.min(), maximum=x.max(),
                                   loss_range=spread, default_center_loss=baseline,
                                   range_pct_of_default=100. * spread / baseline if baseline > 0. else np.nan,
                                   minimizing_center=x.idxmin(), maximizing_center=x.idxmax()))
    return pd.DataFrame(paper), pd.DataFrame(ranges)


def save_csv(frame, file):
    frame.to_csv(file, index=False, encoding="utf-8-sig", float_format="%.17g")


def report(losses, out, refit=False):
    paper, ranges = check_and_summarize(losses)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(paper, out / "paper_table.csv")
    save_csv(ranges, out / "ranges_by_tau.csv")
    source = f"Full refit of both applications, ACS seed={SEED}" if refit else "Saved center losses"
    lines = [f"Source: {source}",
             f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}",
             f"Scored center and quantile combinations: {len(losses)}",
             "Ranges are computed before rounding. Only the central sample for Hessians varies.",
             "Each row below is the maximum across the three within-quantile ranges."]
    winners = []
    for (dataset, scope), group in ranges.groupby(["dataset", "scope"], sort=False):
        idx = group.loss_range.idxmax()
        best = group.loc[idx]
        winners.append(best)
        lines.append(f"{dataset:8}  {scope:5}  centers={int(best.n_centers):2d}"
                     f"  tau={best.tau:.2f}  largest range={best.loss_range:.10f}"
                     f"  rounded={best.loss_range:.4f}")
    save_csv(pd.DataFrame(winners), out / "maximum_ranges.csv")
    lines += ["", "Largest within-quantile range as a percentage of the original center's loss,",
              "using all sites and matching the denominator to each quantile."]
    for dataset in DISPLAY:
        group = ranges[(ranges.dataset == dataset) & (ranges.scope == "all")]
        if group.range_pct_of_default.notna().all():
            row = group.loc[group.range_pct_of_default.idxmax()]
            lines.append(f"{dataset:8}  tau={row.tau:.2f}  largest relative range={row.range_pct_of_default:.6f}%")
        else:
            lines.append(f"{dataset:8}  undefined because a reference loss was zero.")
    lines.extend(["", paper.to_string(index=False)])
    (out / "run_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beijing", type=Path, default=BEIJING_DIR, help="Station CSV directory or ZIP")
    parser.add_argument("--acs", type=Path, default=ACS_DIR, help="2019 ACS person CSV directory")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--from-csv", type=Path, help="Summarize a saved center_losses.csv")
    args = parser.parse_args(argv)
    if args.from_csv:
        if not args.from_csv.is_file():
            parser.error("Supply an existing center_losses.csv using --from-csv.")
        old = pd.read_csv(args.from_csv, encoding="utf-8-sig", float_precision="round_trip")
        report(old, args.out or RESULTS / "summarize")
        return

    start = time.perf_counter()
    bj_path = args.beijing
    if not bj_path.exists() and bj_path.with_suffix(".zip").is_file():
        bj_path = bj_path.with_suffix(".zip")
    if not bj_path.is_dir() and not (bj_path.is_file() and bj_path.suffix.lower() == ".zip"):
        parser.error("Use --beijing to specify a directory or ZIP with the 12 Beijing station files.")
    if not all((args.acs / name).is_file() for name in DATA_FILES):
        parser.error("Use --acs to specify the directory containing psam_pusa.csv and psam_pusb.csv.")
    out = args.out or RESULTS / "run"
    out.mkdir(parents=True, exist_ok=True)
    raw, bj_sizes = read_stations(bj_path)
    bj, bj_diag = rotate_centers("Beijing", raw)
    del raw
    raw, acs_sizes, audit = prepare_acs(args.acs, SEED)
    if SEED == 2026121991:
        sizes = (acs_sizes.train.sum(), acs_sizes.test.sum(), acs_sizes.train.min(),
                 acs_sizes.train.max(), acs_sizes.loc[acs_sizes.state.eq("AL"), "train"].iloc[0])
        if sizes != (861467, 214951, 1525, 102065, 11839):
            raise ValueError("The ACS split differs from Section 6.2.")
    ac, ac_diag = rotate_centers("ACS", raw)
    del raw
    losses = pd.concat([bj, ac], ignore_index=True)
    checks = pd.concat([bj_diag, ac_diag], ignore_index=True)
    check_and_summarize(losses)
    for stem, frame in [("center_losses", losses), ("fit_checks", checks),
                       ("beijing_sizes", bj_sizes), ("acs_sizes", acs_sizes), ("acs_input_counts", audit)]:
        save_csv(frame, out / (stem + ".csv"))
    report(losses, out, refit=True)
    print(f"Elapsed time {time.perf_counter()-start:.1f} s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main([] if "ipykernel" in sys.modules else None)
