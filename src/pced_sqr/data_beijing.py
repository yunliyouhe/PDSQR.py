import glob
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import BeijingConfig


def load_beijing_data(cfg: BeijingConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all station CSV files, clean missing values, add response and Fourier terms,
    and split the data into training and test sets.
    """
    pattern = os.path.join(cfg.data_dir, "*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {cfg.data_dir}. "
            "Please download the Beijing Multi-Site Air-Quality dataset and "
            "set data_dir in configs/beijing_realdata.json."
        )

    frames = [pd.read_csv(f) for f in files]
    raw = pd.concat(frames, ignore_index=True)

    if "PM2.5" not in raw.columns:
        raise ValueError("Column 'PM2.5' was not found in the input CSV files.")

    df = raw.dropna(subset=["PM2.5"]).copy()

    for col in ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        df[col] = df.groupby("station")[col].transform(lambda x: x.ffill().bfill())

    df["Y"] = np.log1p(df["PM2.5"])
    df["sin_h"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_h"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["date"] = pd.to_datetime(df[["year", "month", "day", "hour"]])

    train_end = pd.Timestamp(cfg.train_end)
    train = df[df["date"] < train_end].copy()
    test = df[df["date"] >= train_end].copy()

    return train, test


def build_design_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cfg: BeijingConfig,
):
    """
    Standardize each covariate within each station using training-set mean and
    standard deviation. Return station-level and pooled design matrices.
    """
    stations = sorted(train["station"].unique())

    std_params = {}
    for station in stations:
        sub = train[train["station"] == station]
        std_params[station] = {
            c: (sub[c].mean(), max(sub[c].std(), 1e-8))
            for c in cfg.covariates
        }

    def make_xy(df: pd.DataFrame, station: str):
        sub = df[df["station"] == station]
        standardized_cols = []
        for c in cfg.covariates:
            mu, sd = std_params[station][c]
            standardized_cols.append((sub[c].values - mu) / sd)

        X = np.column_stack(
            [np.ones(len(sub)), np.column_stack(standardized_cols)]
        )
        y = sub["Y"].values
        return X, y

    Xs_train: Dict[str, np.ndarray] = {}
    Ys_train: Dict[str, np.ndarray] = {}

    for station in stations:
        Xs_train[station], Ys_train[station] = make_xy(train, station)

    X_train_parts, Y_train_parts = [], []
    X_test_parts, Y_test_parts = [], []

    for station in stations:
        X_tr, Y_tr = make_xy(train, station)
        X_te, Y_te = make_xy(test, station)

        X_train_parts.append(X_tr)
        Y_train_parts.append(Y_tr)
        X_test_parts.append(X_te)
        Y_test_parts.append(Y_te)

    X_all_train = np.vstack(X_train_parts)
    Y_all_train = np.concatenate(Y_train_parts)
    X_all_test = np.vstack(X_test_parts)
    Y_all_test = np.concatenate(Y_test_parts)

    ns = np.array([len(Ys_train[s]) for s in stations], dtype=float)
    N_train = int(ns.sum())
    C_X = float(np.max(np.abs(X_all_train)))

    return {
        "stations": stations,
        "Xs_train": Xs_train,
        "Ys_train": Ys_train,
        "X_all_train": X_all_train,
        "Y_all_train": Y_all_train,
        "X_all_test": X_all_test,
        "Y_all_test": Y_all_test,
        "ns": ns,
        "N_train": N_train,
        "C_X": C_X,
    }


def station_summary(train: pd.DataFrame, stations: List[str], ns: np.ndarray) -> pd.DataFrame:
    """Create a compact station summary table."""
    rows = []
    for station, n in zip(stations, ns):
        sub = train[train["station"] == station]
        rows.append({
            "station": station,
            "n_train": int(n),
            "mean_log_pm25": float(sub["Y"].mean()),
            "sd_log_pm25": float(sub["Y"].std()),
            "median_log_pm25": float(sub["Y"].median()),
        })
    return pd.DataFrame(rows)
