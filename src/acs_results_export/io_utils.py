import pickle
from pathlib import Path

import pandas as pd


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_results_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path}. Please update the config file or place "
            "acs_results.pkl in the data folder."
        )

    with open(path, "rb") as f:
        obj = pickle.load(f)

    if "results" not in obj:
        raise KeyError("The pickle file must contain a top-level key named 'results'.")

    return obj["results"]


def save_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved: {path}")
