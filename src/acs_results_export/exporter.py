from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import ACSExportConfig, resolve_path
from .io_utils import ensure_dir, load_results_pickle, save_csv


def get_tau_result(results: Dict, tau: float):
    if tau in results:
        return results[tau]
    key = str(tau)
    if key in results:
        return results[key]
    key = str(float(tau))
    if key in results:
        return results[key]
    raise KeyError(f"tau={tau} was not found in the result file.")


def mae_value(mae: Dict[str, Dict[str, float]], method: str, tau: float) -> float:
    candidates = [str(tau), str(float(tau))]
    for key in candidates:
        if key in mae[method]:
            return float(mae[method][key])
    raise KeyError(f"MAE for method={method}, tau={tau} was not found in the config.")


def build_coefficient_table(
    results: Dict,
    taus: List[float],
    method_order: List[str],
    covariate_names: List[str],
) -> pd.DataFrame:
    rows = []

    for tau in taus:
        res_tau = get_tau_result(results, tau)
        for method in method_order:
            theta = np.asarray(res_tau[method]["theta"], dtype=float)
            se = np.asarray(res_tau[method]["se"], dtype=float)

            for j in range(len(theta)):
                covariate = covariate_names[j] if j < len(covariate_names) else f"x{j}"
                rows.append({
                    "tau": tau,
                    "method": method,
                    "covariate": covariate,
                    "estimate": float(theta[j]),
                    "se": float(se[j]),
                    "ci_lower": float(theta[j] - 1.96 * se[j]),
                    "ci_upper": float(theta[j] + 1.96 * se[j]),
                })

    return pd.DataFrame(rows)


def build_mae_table(
    mae: Dict[str, Dict[str, float]],
    taus: List[float],
    method_order: List[str],
) -> pd.DataFrame:
    rows = []

    for tau in taus:
        gsqr_mae = mae_value(mae, "gsqr", tau)

        for method in method_order:
            value = mae_value(mae, method, tau)
            rows.append({
                "tau": tau,
                "method": method,
                "mae": value,
                "pct_vs_gsqr": 100.0 * (value - gsqr_mae) / gsqr_mae,
            })

    return pd.DataFrame(rows)


def export_results(cfg: ACSExportConfig, repo_root: Path):
    results_path = resolve_path(cfg.results_pkl, repo_root)
    output_dir = ensure_dir(resolve_path(cfg.output_dir, repo_root))

    results = load_results_pickle(results_path)

    coef_df = build_coefficient_table(
        results=results,
        taus=cfg.taus,
        method_order=cfg.method_order,
        covariate_names=cfg.covariate_names,
    )

    mae_df = build_mae_table(
        mae=cfg.mae,
        taus=cfg.taus,
        method_order=cfg.method_order,
    )

    save_csv(coef_df, output_dir / "acs_coefficients.csv")
    save_csv(mae_df, output_dir / "acs_mae.csv")

    return coef_df, mae_df
