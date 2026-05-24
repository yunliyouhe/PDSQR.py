import pandas as pd

from .config import BeijingConfig, ensure_output_dir
from .data_beijing import load_beijing_data, build_design_matrices, station_summary
from .estimators import fit_all_methods_for_tau, bootstrap_se_pced
from .metrics import coefficient_rows, mae_rows
from .io_utils import save_dataframe


def run_beijing_experiment(cfg: BeijingConfig):
    """
    Run the Beijing real-data analysis and save numerical results as CSV files.

    This runner intentionally does not generate figures or LaTeX tables.
    """
    output_dir = ensure_output_dir(cfg.output_dir)

    print("Loading Beijing data...")
    train, test = load_beijing_data(cfg)

    print("Building design matrices...")
    matrices = build_design_matrices(train, test, cfg)

    stations = matrices["stations"]
    Xs_train = matrices["Xs_train"]
    Ys_train = matrices["Ys_train"]
    X_all_train = matrices["X_all_train"]
    Y_all_train = matrices["Y_all_train"]
    X_all_test = matrices["X_all_test"]
    Y_all_test = matrices["Y_all_test"]
    ns = matrices["ns"]
    N_train = matrices["N_train"]
    C_X = matrices["C_X"]

    print(
        f"K={len(stations)}, p={cfg.p}, "
        f"N_train={N_train:,}, N_test={len(Y_all_test):,}, C_X={C_X:.4f}"
    )

    nested_results = {}

    for tau in cfg.taus:
        print(f"Fitting methods at tau={tau}...")
        results_tau, _, h1 = fit_all_methods_for_tau(
            tau=tau,
            stations=stations,
            Xs_train=Xs_train,
            Ys_train=Ys_train,
            X_all_train=X_all_train,
            Y_all_train=Y_all_train,
            X_all_test=X_all_test,
            Y_all_test=Y_all_test,
            ns=ns,
            C_X=C_X,
            epsilons=cfg.epsilons,
            random_seed=cfg.random_seed,
            mu=cfg.mu,
        )

        # Bootstrap SEs for PCED-SQR
        X1 = Xs_train[stations[0]]
        Y1 = Ys_train[stations[0]]
        for epsilon in cfg.epsilons:
            key = f"pced_{epsilon}"
            results_tau[key]["se"] = bootstrap_se_pced(
                theta_pv=results_tau[key]["theta"],
                noisy_thetas=results_tau[key]["noisy_thetas"],
                X1=X1,
                Y1=Y1,
                h1=h1,
                ns=ns,
                tau=tau,
                B=cfg.bootstrap_resamples,
                random_seed=cfg.random_seed,
            )
            # Remove large intermediate object before saving tabular results.
            results_tau[key].pop("noisy_thetas", None)

        nested_results[tau] = results_tau

    station_df = station_summary(train, stations, ns)
    coef_df = pd.DataFrame(
        coefficient_rows(
            nested_results=nested_results,
            taus=cfg.taus,
            covariate_names=cfg.covariate_names,
        )
    )
    mae_df = pd.DataFrame(
        mae_rows(
            nested_results=nested_results,
            taus=cfg.taus,
            X_test=X_all_test,
            Y_test=Y_all_test,
        )
    )

    save_dataframe(station_df, output_dir / "beijing_station_summary.csv")
    save_dataframe(coef_df, output_dir / "beijing_coefficients.csv")
    save_dataframe(mae_df, output_dir / "beijing_mae.csv")

    return {
        "station_summary": station_df,
        "coefficients": coef_df,
        "mae": mae_df,
    }
