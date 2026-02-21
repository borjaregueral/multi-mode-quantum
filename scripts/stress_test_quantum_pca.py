#!/usr/bin/env python3
"""
Parameter sweep harness for the finance quantum PCA workflow.

This script stress-tests the hedging and VaR diagnostics across multiple synthetic
market realisations and kernel hyperparameters. Results are tabulated so that
robust configurations can be identified quickly.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finance_quantum_pca import (  # type: ignore  # pylint: disable=import-error
    compute_log_returns,
    expected_shortfall,
    explained_variance_cutoff,
    generate_synthetic_prices,
    load_price_data,
    performance_summary,
    reconstruct_linear,
    reconstruction_error,
    rolling_var_backtest,
    run_linear_pca,
    run_quantum_kernel_pca,
    run_rbf_kernel_pca,
    split_train_test,
    value_at_risk,
)


@dataclass
class ScenarioConfig:
    seed: int
    rbf_gamma: float
    feature_map_reps: int


def parse_float_grid(values: Sequence[float] | None, default: Sequence[float]) -> list[float]:
    data = list(values) if values else list(default)
    if not data:
        raise ValueError("At least one numeric value is required.")
    return data


def parse_int_grid(values: Sequence[int] | None, default: Sequence[int]) -> list[int]:
    data = list(values) if values else list(default)
    if not data:
        raise ValueError("At least one integer value is required.")
    return data


def load_returns_from_source(
    args: argparse.Namespace,
    seed: int,
) -> tuple[np.ndarray, list[str]]:
    if args.prices:
        prices = load_price_data(Path(args.prices), args.assets, args.start, args.end)
    else:
        prices = generate_synthetic_prices(
            periods=args.synthetic_periods,
            assets=args.synthetic_assets,
            seed=seed,
        )
    returns = compute_log_returns(prices, args.frequency)
    return returns.to_numpy(), list(returns.columns)


def hedge_weights_from_pc1(eigenvectors: np.ndarray, exposure: float) -> np.ndarray:
    direction = eigenvectors[:, 0]
    norm = np.sum(np.abs(direction))
    if norm == 0:
        return np.zeros_like(direction)
    return (-np.sign(exposure) * direction) / norm


def summarise_explained_variance(ratios: np.ndarray) -> str:
    return ";".join(f"{value:.4f}" for value in ratios)


def run_scenario(
    data_matrix: np.ndarray,
    asset_names: Iterable[str],
    args: argparse.Namespace,
    config: ScenarioConfig,
) -> dict[str, float | int | str]:
    n_obs, n_assets = data_matrix.shape
    weights = np.full(n_assets, 1.0 / n_assets)

    linear, linear_scaler = run_linear_pca(data_matrix, n_components=args.components)
    rbf, _ = run_rbf_kernel_pca(data_matrix, n_components=args.components, gamma=config.rbf_gamma)
    quantum, _ = run_quantum_kernel_pca(
        data_matrix,
        n_components=args.components,
        reps=config.feature_map_reps,
        entanglement=args.entanglement,
    )

    recon_components = min(args.reconstruction_components, args.components)
    reconstructed = reconstruct_linear(linear, linear_scaler, recon_components)
    lin_error = reconstruction_error(data_matrix, reconstructed)

    portfolio_returns = data_matrix @ weights
    approx_returns = reconstructed @ weights

    exposure_pc1 = float(weights @ linear.eigenvectors[:, 0])
    hedge_weights = hedge_weights_from_pc1(linear.eigenvectors, exposure_pc1)
    hedge_component = data_matrix @ hedge_weights
    hedged_returns = portfolio_returns + args.hedge_scale * hedge_component

    var_level = args.var_confidence
    portfolio_var = value_at_risk(portfolio_returns, var_level)
    portfolio_cvar = expected_shortfall(portfolio_returns, var_level)
    proxy_var = value_at_risk(approx_returns, var_level)
    hedged_var = value_at_risk(hedged_returns, var_level)
    hedged_cvar = expected_shortfall(hedged_returns, var_level)

    train_matrix, test_matrix = split_train_test(
        data_matrix,
        ratio=args.train_ratio,
        min_train=max(args.backtest_window, 60),
    )

    portfolio_train = train_matrix @ weights
    portfolio_test = test_matrix @ weights

    approx_train = approx_returns[: portfolio_train.shape[0]]
    approx_test = approx_returns[portfolio_train.shape[0] :]

    hedge_train = hedge_component[: portfolio_train.shape[0]]
    hedge_test = hedge_component[portfolio_train.shape[0] :]

    hedged_train = portfolio_train + args.hedge_scale * hedge_train
    hedged_test = portfolio_test + args.hedge_scale * hedge_test

    if portfolio_test.size:
        bt_actual = rolling_var_backtest(
            portfolio_train,
            portfolio_test,
            confidence=var_level,
            window=args.backtest_window,
        )
        bt_proxy = rolling_var_backtest(
            approx_train,
            approx_test,
            confidence=var_level,
            window=args.backtest_window,
        )
        bt_hedged = rolling_var_backtest(
            hedged_train,
            hedged_test,
            confidence=var_level,
            window=args.backtest_window,
        )

        base_stats = performance_summary(portfolio_test, args.frequency)
        hedge_stats = performance_summary(hedged_test, args.frequency)
    else:
        bt_actual = bt_proxy = bt_hedged = {
            "hit_rate": np.nan,
            "avg_excess": np.nan,
            "kupiec_lr": np.nan,
            "expected_rate": 1.0 - var_level,
            "observations": 0,
        }
        base_stats = hedge_stats = {
            "mean": np.nan,
            "std": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
        }

    result: dict[str, float | int | str] = {
        "seed": config.seed,
        "rbf_gamma": config.rbf_gamma,
        "feature_map_reps": config.feature_map_reps,
        "observations": n_obs,
        "assets": n_assets,
        "linear_ev": summarise_explained_variance(linear.explained_variance_ratio),
        "rbf_ev": summarise_explained_variance(rbf.explained_variance_ratio),
        "quantum_ev": summarise_explained_variance(quantum.explained_variance_ratio),
        "linear_cutoff_90": explained_variance_cutoff(linear, 0.9),
        "quantum_cutoff_90": explained_variance_cutoff(quantum, 0.9),
        "reconstruction_error": lin_error,
        "pc1_exposure": exposure_pc1,
        "portfolio_var": portfolio_var,
        "portfolio_cvar": portfolio_cvar,
        "proxy_var": proxy_var,
        "hedged_var": hedged_var,
        "hedged_cvar": hedged_cvar,
        "bt_actual_hit_rate": bt_actual["hit_rate"],
        "bt_actual_avg_excess": bt_actual["avg_excess"],
        "bt_actual_kupiec": bt_actual["kupiec_lr"],
        "bt_proxy_hit_rate": bt_proxy["hit_rate"],
        "bt_hedged_hit_rate": bt_hedged["hit_rate"],
        "bt_hedged_kupiec": bt_hedged["kupiec_lr"],
        "bt_observations": bt_actual["observations"],
        "base_mean": base_stats["mean"],
        "base_vol": base_stats["std"],
        "base_sharpe": base_stats["sharpe"],
        "base_max_dd": base_stats["max_drawdown"],
        "hedged_mean": hedge_stats["mean"],
        "hedged_vol": hedge_stats["std"],
        "hedged_sharpe": hedge_stats["sharpe"],
        "hedged_max_dd": hedge_stats["max_drawdown"],
        "frequency": args.frequency,
        "hedge_scale": args.hedge_scale,
        "var_confidence": var_level,
        "asset_names": ",".join(asset_names),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prices",
        type=str,
        default=None,
        help="Optional price CSV; otherwise synthetic markets are generated.",
    )
    parser.add_argument(
        "--assets",
        type=lambda x: [item.strip() for item in x.split(",") if item.strip()],
        default=None,
        help="Comma-separated assets to load if using a CSV.",
    )
    parser.add_argument("--start", type=str, default=None, help="Start date filter for the CSV.")
    parser.add_argument("--end", type=str, default=None, help="End date filter for the CSV.")
    parser.add_argument(
        "--frequency",
        type=str,
        default="D",
        help="Return frequency (D/W/M).",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=3,
        help="Number of principal components to compute in each PCA stage.",
    )
    parser.add_argument(
        "--reconstruction-components",
        type=int,
        default=3,
        help="How many linear components to retain when reconstructing the factor proxy.",
    )
    parser.add_argument(
        "--synthetic-periods",
        type=int,
        default=2000,
        help="Length of synthetic series when no CSV is supplied.",
    )
    parser.add_argument(
        "--synthetic-assets",
        type=int,
        default=10,
        help="Number of assets in synthetic data when no CSV is supplied.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 202, 303],
        help="Random seeds for synthetic simulations.",
    )
    parser.add_argument(
        "--rbf-gamma-grid",
        type=float,
        nargs="+",
        default=[0.8, 1.2, 1.6],
        help="Gamma values to sweep for the RBF kernel PCA.",
    )
    parser.add_argument(
        "--feature-map-reps-grid",
        type=int,
        nargs="+",
        default=[2, 4, 6],
        help="Depth values to sweep for the ZZ feature map in the quantum kernel.",
    )
    parser.add_argument(
        "--entanglement",
        type=str,
        default="linear",
        help="Entanglement configuration for the ZZ feature map.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of observations used for calibration before the VaR backtest.",
    )
    parser.add_argument(
        "--backtest-window",
        type=int,
        default=60,
        help="Rolling window length for the historical VaR backtest.",
    )
    parser.add_argument(
        "--var-confidence",
        type=float,
        default=0.97,
        help="Confidence level for VaR and CVaR calculations.",
    )
    parser.add_argument(
        "--hedge-scale",
        type=float,
        default=1.0,
        help="Scaling applied to the hedge overlay derived from the first principal component.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/quantum_pca_stress.csv",
        help="Destination CSV for the aggregated sweep results.",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=10,
        help="Number of table rows to print after the sweep completes.",
    )
    args = parser.parse_args()

    if args.prices and args.seeds:
        print("CSV input detected; stochastic seeds will be ignored.")

    gamma_grid = parse_float_grid(args.rbf_gamma_grid, [1.2])
    reps_grid = parse_int_grid(args.feature_map_reps_grid, [4])
    seeds = args.seeds if not args.prices else [0]

    results: list[dict[str, float | int | str]] = []

    for seed, gamma, reps in product(seeds, gamma_grid, reps_grid):
        data_matrix, names = load_returns_from_source(args, seed)
        scenario = ScenarioConfig(seed=seed, rbf_gamma=gamma, feature_map_reps=reps)
        metrics = run_scenario(data_matrix, names, args, scenario)
        results.append(metrics)
        print(
            f"Completed seed={scenario.seed}, gamma={scenario.rbf_gamma:.3f}, "
            f"reps={scenario.feature_map_reps} | "
            f"hedged_hit_rate={metrics['bt_hedged_hit_rate']:.4f}, "
            f"hedged_sharpe={metrics['hedged_sharpe']:.4f}"
        )

    if not results:
        print("No scenarios evaluated; please check your configuration.")
        return

    df = pd.DataFrame(results)
    preview_rows = max(args.preview, 1)
    print("\nTop scenarios sorted by hedged hit rate (ascending breach frequency):")
    print(
        df.sort_values(by=["bt_hedged_hit_rate", "hedged_sharpe"], ascending=[True, False])
        .head(preview_rows)
        .to_string(index=False)
    )

    output_path = REPO_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nStored detailed sweep results at {output_path}")


if __name__ == "__main__":
    main()
