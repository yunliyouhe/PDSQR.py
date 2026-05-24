import numpy as np


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def coefficient_rows(
    nested_results,
    taus,
    covariate_names,
    z_crit: float = 1.96,
):
    """Convert coefficient estimates and SEs to a long-format table."""
    rows = []
    for tau in taus:
        for method, res in nested_results[tau].items():
            theta = res["theta"]
            se = res.get("se", None)
            for j, name in enumerate(covariate_names):
                if se is None:
                    se_j = np.nan
                    lower = np.nan
                    upper = np.nan
                else:
                    se_j = float(se[j])
                    lower = float(theta[j] - z_crit * se[j])
                    upper = float(theta[j] + z_crit * se[j])
                rows.append({
                    "tau": tau,
                    "method": method,
                    "covariate": name,
                    "estimate": float(theta[j]),
                    "se": se_j,
                    "ci_lower": lower,
                    "ci_upper": upper,
                })
    return rows


def mae_rows(nested_results, taus, X_test, Y_test):
    """Convert test-set MAE values to a long-format table."""
    rows = []
    for tau in taus:
        gsqr_mae = None
        for method, res in nested_results[tau].items():
            mae = mean_absolute_error(Y_test, X_test @ res["theta"])
            if method == "gsqr":
                gsqr_mae = mae
            rows.append({
                "tau": tau,
                "method": method,
                "mae": mae,
                "pct_vs_gsqr": np.nan,
            })

        for row in rows:
            if row["tau"] == tau and gsqr_mae is not None:
                row["pct_vs_gsqr"] = 100.0 * (row["mae"] - gsqr_mae) / gsqr_mae

    return rows
