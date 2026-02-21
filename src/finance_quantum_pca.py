"""
Quantum PCA for financial factor analysis.

This module demonstrates how to extract latent risk factors from multi-asset return
series using three approaches: linear PCA, classical RBF-kernel PCA, and a quantum
kernel PCA based on a ZZ feature map evaluated with statevector simulation.

The workflow aligns with:
    - S. Lloyd, M. Mohseni, P. Rebentrost, "Quantum principal component analysis",
      Nature Physics 10, 631–633 (2014).
    - P. Rebentrost, B. Gupt, T. R. Bromley, "Quantum computing for finance: state of
      the art and future prospects", IEEE Trans. Quantum Engineering 2, 1–24 (2021).

Usage example (historical data):
    python src/finance_quantum_pca.py \\
        --prices data/sector_prices.csv \\
        --assets XLF,XLE,XLK,XLI,XLB,XLP \\
        --start 2018-01-01 --end 2024-01-01 \\
        --components 3 --feature-map-reps 3 --rbf-gamma 2.0

If no CSV is supplied, a synthetic factor-driven market is generated to keep the
script self-contained for experimentation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector


# ---------------------------------------------------------------------------
# Data handling
# ---------------------------------------------------------------------------


def load_price_data(
    csv_path: Path,
    assets: Iterable[str] | None,
    start: str | None,
    end: str | None,
) -> pd.DataFrame:
    """Load price levels from CSV with a Date column."""
    frame = pd.read_csv(csv_path, parse_dates=["Date"])
    frame = frame.sort_values("Date").set_index("Date")

    if assets is not None:
        missing = [col for col in assets if col not in frame.columns]
        if missing:
            raise ValueError(f"Missing assets in CSV: {missing}")
        frame = frame.loc[:, list(assets)]

    if start:
        frame = frame[frame.index >= pd.to_datetime(start)]
    if end:
        frame = frame[frame.index <= pd.to_datetime(end)]

    if frame.isnull().any().any():
        frame = frame.fillna(method="ffill").dropna()

    return frame


def generate_synthetic_prices(
    periods: int,
    assets: int,
    seed: int,
    annual_vol: float = 0.2,
    dt: float = 1 / 252,
) -> pd.DataFrame:
    """Create a factor-driven geometric Brownian motion market."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=periods, freq="B")

    # Two latent macro factors with sector loadings
    loadings = rng.normal(0.8, 0.15, size=(assets, 2))
    specific_vol = rng.uniform(0.05, 0.12, size=assets)

    factor_cov = np.array([[0.04, 0.018], [0.018, 0.035]])
    cholesky = np.linalg.cholesky(factor_cov)

    prices = np.zeros((periods, assets))
    prices[0] = 100.0  # start all assets at par

    for t in range(1, periods):
        z_factors = rng.normal(size=2)
        factors = cholesky @ z_factors
        specific = rng.normal(scale=specific_vol)
        drift = 0.05 * dt
        shock = loadings @ factors * np.sqrt(dt) + specific * np.sqrt(dt)
        prices[t] = prices[t - 1] * np.exp(drift - 0.5 * annual_vol**2 * dt + shock)

    columns = [f"Asset_{i+1}" for i in range(assets)]
    return pd.DataFrame(prices, index=dates, columns=columns)


def compute_log_returns(
    prices: pd.DataFrame,
    frequency: str,
) -> pd.DataFrame:
    """Resample prices and compute log returns."""
    if frequency.upper() != "D":
        prices = prices.resample(frequency.upper()).last().dropna()

    log_prices = np.log(prices)
    returns = log_prices.diff().dropna()
    returns.name = "log_returns"
    return returns


def fetch_yfinance_prices(
    tickers: List[str],
    start: Optional[str],
    end: Optional[str],
    interval: str,
    auto_adjust: bool,
) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required for live data retrieval. Install it via `pip install yfinance`."
        ) from exc

    if not tickers:
        raise ValueError("At least one ticker is required when using yfinance.")

    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
    )
    if data.empty:
        raise RuntimeError("yfinance returned an empty dataset. Check tickers and date range.")

    if isinstance(data.columns, pd.MultiIndex):
        if "Adj Close" in data.columns.levels[0]:
            data = data["Adj Close"]
        elif "Close" in data.columns.levels[0]:
            data = data["Close"]
        else:
            first_level = data.columns.levels[0][0]
            data = data[first_level]

    data = data.dropna(how="all")
    data = data.ffill().dropna()

    if data.empty:
        raise RuntimeError("yfinance produced an empty price frame after cleaning; adjust filters.")

    data.columns = [str(col) for col in data.columns]
    return data

@dataclass
class Standardizer:
    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray) -> "Standardizer":
        mean = data.mean(axis=0)
        scale = data.std(axis=0, ddof=0)
        scale[scale == 0.0] = 1.0
        return cls(mean, scale)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean_) / self.scale_

    def inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        return scaled * self.scale_ + self.mean_


@dataclass
class PCAResult:
    scores: np.ndarray
    explained_variance_ratio: np.ndarray
    eigenvectors: np.ndarray | None = None
    eigenvalues: np.ndarray | None = None


@dataclass
class WorkflowConfig:
    prices: Optional[Path]
    assets: Optional[List[str]]
    start: Optional[str]
    end: Optional[str]
    frequency: str
    components: int
    rbf_gamma: float
    feature_map_reps: int
    synthetic_periods: int
    synthetic_assets: int
    seed: int
    train_ratio: float
    backtest_window: int
    var_confidence: float
    hedge_scale: float
    ibm_backend: Optional[str]
    ibm_shots: int
    ibm_batch_size: int
    ibm_channel: Optional[str]
    ibm_instance: Optional[str]
    ibm_token: Optional[str]
    yfinance_tickers: Optional[List[str]]
    yfinance_interval: str
    yfinance_auto_adjust: bool = True
    quantum_max_samples: Optional[int] = None


@dataclass
class WorkflowOutputs:
    config: WorkflowConfig
    asset_names: List[str]
    explained_variance: Dict[str, np.ndarray]
    variance_cutoff: Dict[str, int]
    reconstruction_error: float
    risk_metrics: Dict[str, float]
    hedge_weights: Dict[str, float]
    backtests: Dict[str, Dict[str, float]]
    performance: Dict[str, Dict[str, float]]
    regime_stats: Dict[str, Dict[str, Dict[str, float]]]
    portfolio_returns: np.ndarray
    hedged_returns: np.ndarray
    factor_proxy_returns: np.ndarray
    linear_result: PCAResult
    rbf_result: PCAResult
    quantum_result: PCAResult
    quantum_sample_indices: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        config_dict = data["config"]
        if config_dict["prices"] is not None:
            config_dict["prices"] = str(config_dict["prices"])
        data["portfolio_returns"] = self.portfolio_returns.tolist()
        data["hedged_returns"] = self.hedged_returns.tolist()
        data["factor_proxy_returns"] = self.factor_proxy_returns.tolist()
        data["explained_variance"] = {
            key: value.tolist() for key, value in self.explained_variance.items()
        }
        data["linear_result"] = {
            "scores": self.linear_result.scores.tolist(),
            "explained_variance_ratio": self.linear_result.explained_variance_ratio.tolist(),
        }
        data["rbf_result"] = {
            "scores": self.rbf_result.scores.tolist(),
            "explained_variance_ratio": self.rbf_result.explained_variance_ratio.tolist(),
        }
        data["quantum_result"] = {
            "scores": self.quantum_result.scores.tolist(),
            "explained_variance_ratio": self.quantum_result.explained_variance_ratio.tolist(),
        }
        if self.quantum_sample_indices is not None:
            data["quantum_sample_indices"] = list(self.quantum_sample_indices)

        def _jsonify(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, (np.floating, np.integer)):
                return value.item()
            if isinstance(value, dict):
                return {key: _jsonify(val) for key, val in value.items()}
            if isinstance(value, (list, tuple)):
                return [_jsonify(item) for item in value]
            return value

        data["backtests"] = {
            name: {
                key: _jsonify(val) for key, val in metrics.items()
            }
            for name, metrics in data["backtests"].items()
        }

        return _jsonify(data)


def run_linear_pca(data: np.ndarray, n_components: int) -> Tuple[PCAResult, Standardizer]:
    scaler = Standardizer.fit(data)
    scaled = scaler.transform(data)

    cov = np.cov(scaled, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    total_var = np.sum(eigvals)
    if total_var <= 0:
        raise RuntimeError("Covariance matrix variance collapsed to zero.")

    comps = eigvecs[:, :n_components]
    scores = scaled @ comps
    explained = eigvals[:n_components] / total_var

    return PCAResult(scores, explained, eigenvectors=comps, eigenvalues=eigvals[:n_components]), scaler


def _center_kernel(kernel: np.ndarray) -> np.ndarray:
    n = kernel.shape[0]
    ones = np.ones((n, n)) / n
    return kernel - ones @ kernel - kernel @ ones + ones @ kernel @ ones


def run_kernel_pca_from_matrix(kernel: np.ndarray, n_components: int) -> PCAResult:
    centered = _center_kernel(kernel)
    eigvals, eigvecs = np.linalg.eigh(centered)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    total = np.sum(eigvals)
    if total <= 0:
        raise RuntimeError("Kernel matrix variance collapsed to zero.")

    top_vals = eigvals[:n_components]
    top_vecs = eigvecs[:, :n_components]
    scores = top_vecs * np.sqrt(np.maximum(top_vals, 1e-12))
    explained = top_vals / total
    return PCAResult(scores, explained)


def rbf_kernel(data: np.ndarray, gamma: float) -> np.ndarray:
    diff = data[:, None, :] - data[None, :, :]
    sq_dist = np.sum(diff**2, axis=-1)
    return np.exp(-gamma * sq_dist)


def run_rbf_kernel_pca(
    data: np.ndarray,
    n_components: int,
    gamma: float,
) -> Tuple[PCAResult, Standardizer]:
    scaler = Standardizer.fit(data)
    scaled = scaler.transform(data)
    kernel = rbf_kernel(scaled, gamma=gamma)
    kpca = run_kernel_pca_from_matrix(kernel, n_components)
    return kpca, scaler


def evaluate_quantum_kernel(feature_map, data: np.ndarray) -> np.ndarray:
    """Compute fidelity kernel matrix via statevector simulation."""

    def state_for(sample: np.ndarray) -> Statevector:
        assignment = dict(zip(feature_map.parameters, sample))
        bound = feature_map.assign_parameters(assignment)
        return Statevector.from_instruction(bound)

    states = [state_for(row) for row in data]
    size = len(states)
    kernel = np.zeros((size, size), dtype=float)
    for i in range(size):
        kernel[i, i] = 1.0
        for j in range(i + 1, size):
            fidelity = abs(states[i].inner(states[j])) ** 2
            kernel[i, j] = kernel[j, i] = fidelity
    return kernel


def _bind_feature_map(feature_map: QuantumCircuit, sample: np.ndarray) -> QuantumCircuit:
    assignment = dict(zip(feature_map.parameters, sample))
    return feature_map.assign_parameters(assignment, inplace=False)


def _swap_test_circuit(phi: QuantumCircuit, psi: QuantumCircuit) -> QuantumCircuit:
    n_qubits = phi.num_qubits
    circuit = QuantumCircuit(1 + 2 * n_qubits, 1)
    ancilla = 0
    first = list(range(1, 1 + n_qubits))
    second = list(range(1 + n_qubits, 1 + 2 * n_qubits))

    circuit.h(ancilla)
    circuit.compose(phi, qubits=first, inplace=True)
    circuit.compose(psi, qubits=second, inplace=True)

    for idx in range(n_qubits):
        circuit.cswap(ancilla, first[idx], second[idx])

    circuit.h(ancilla)
    circuit.measure(ancilla, 0)
    return circuit


def evaluate_quantum_kernel_ibm(
    feature_map: QuantumCircuit,
    data: np.ndarray,
    backend_name: str,
    shots: int,
    batch_size: int,
    channel: Optional[str],
    instance: Optional[str],
    token: Optional[str],
) -> np.ndarray:
    """Estimate the quantum kernel on an IBM Quantum backend via SWAP tests."""
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, Sampler, Session
        from qiskit_ibm_runtime.api.exceptions import RequestsApiError
    except ImportError as exc:
        raise RuntimeError(
            "qiskit-ibm-runtime is required for hardware execution. Install it via "
            "`pip install qiskit-ibm-runtime`."
        ) from exc

    if shots is None or shots <= 0:
        raise ValueError("A positive number of shots is required when using an IBM backend.")

    size = data.shape[0]
    kernel = np.eye(size, dtype=float)
    if size <= 1:
        return kernel

    bound_maps = [_bind_feature_map(feature_map, row) for row in data]
    circuits: List[QuantumCircuit] = []
    pairs: List[Tuple[int, int]] = []
    for i in range(size):
        for j in range(i + 1, size):
            circuits.append(_swap_test_circuit(bound_maps[i], bound_maps[j]))
            pairs.append((i, j))

    if not circuits:
        return kernel

    service_kwargs = {}
    if channel:
        service_kwargs["channel"] = channel
    if instance:
        service_kwargs["instance"] = instance
    if token:
        service_kwargs["token"] = token

    service = QiskitRuntimeService(**service_kwargs) if service_kwargs else QiskitRuntimeService()
    backend = service.backend(backend_name)

    circuits = transpile(
        circuits,
        backend=backend,
        optimization_level=1,
    )

    # Execute SWAP-test circuits in batches using the Sampler primitive.
    chunk = max(1, batch_size or len(circuits))
    def _execute_with_sampler(sampler_obj: Sampler) -> None:
        for start in range(0, len(circuits), chunk):
            subset = circuits[start : start + chunk]
            job = sampler_obj.run(subset, shots=shots)
            result = job.result()
            if hasattr(result, "quasi_dists"):
                quasi_dists = result.quasi_dists
                for quasi, (i, j) in zip(quasi_dists, pairs[start : start + chunk]):
                    prob_zero = float(quasi.get("0", 0.0))
                    fidelity = max(0.0, min(1.0, 2.0 * prob_zero - 1.0))
                    kernel[i, j] = kernel[j, i] = fidelity
            else:
                pub_results = list(result)
                for pub, (i, j) in zip(pub_results, pairs[start : start + chunk]):
                    data_bin = pub.data
                    prob_zero = 0.5
                    if len(data_bin):
                        first_key = next(iter(data_bin.keys()))
                        bit_array = data_bin[first_key]
                        counts = {}
                        if hasattr(bit_array, "get_counts"):
                            counts = bit_array.get_counts()
                        total = sum(counts.values())
                        if total > 0:
                            prob_zero = counts.get("0", 0) / total
                    fidelity = max(0.0, min(1.0, 2.0 * prob_zero - 1.0))
                    kernel[i, j] = kernel[j, i] = fidelity

    try:
        with Session(backend=backend) as session:
            sampler = Sampler(mode=session)
            _execute_with_sampler(sampler)
    except RequestsApiError as exc:
        if exc.status_code == 400 and "code\":1352" in str(exc):
            fallback_sampler = Sampler(mode=backend)
            _execute_with_sampler(fallback_sampler)
        else:
            raise
    return kernel


def run_quantum_kernel_pca(
    data: np.ndarray,
    n_components: int,
    reps: int,
    entanglement: str,
    backend_name: Optional[str] = None,
    shots: int = 4096,
    batch_size: int = 12,
    channel: Optional[str] = None,
    instance: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[PCAResult, Standardizer]:
    scaler = Standardizer.fit(data)
    scaled = scaler.transform(data)

    feature_map = zz_feature_map(
        feature_dimension=scaled.shape[1],
        reps=reps,
        entanglement=entanglement,
    )
    if backend_name:
        kernel_matrix = evaluate_quantum_kernel_ibm(
            feature_map,
            scaled,
            backend_name=backend_name,
            shots=shots,
            batch_size=batch_size,
            channel=channel,
            instance=instance,
            token=token,
        )
    else:
        kernel_matrix = evaluate_quantum_kernel(feature_map, scaled)
    kpca = run_kernel_pca_from_matrix(kernel_matrix, n_components)
    return kpca, scaler


def run_finance_quantum_pca_workflow(
    config: WorkflowConfig,
    plot: bool = True,
    save_plot: Optional[str] = None,
    verbose: bool = True,
) -> WorkflowOutputs:
    if config.yfinance_tickers:
        prices = fetch_yfinance_prices(
            tickers=config.yfinance_tickers,
            start=config.start,
            end=config.end,
            interval=config.yfinance_interval,
            auto_adjust=config.yfinance_auto_adjust,
        )
        source_msg = f"Fetched {prices.shape[0]} rows x {prices.shape[1]} assets from yfinance."
    elif config.prices:
        prices = load_price_data(
            config.prices,
            config.assets,
            config.start,
            config.end,
        )
        source_msg = f"Loaded price frame with shape {prices.shape} from {config.prices}"
    else:
        prices = generate_synthetic_prices(
            periods=config.synthetic_periods,
            assets=config.synthetic_assets,
            seed=config.seed,
        )
        source_msg = f"Generated synthetic market with shape {prices.shape}"

    if verbose:
        print(source_msg)
        if config.ibm_backend:
            print(
                f"Using IBM Quantum backend '{config.ibm_backend}' for kernel evaluation "
                f"(shots={config.ibm_shots}, batch_size={config.ibm_batch_size})."
            )

    returns = compute_log_returns(prices, config.frequency)
    data_matrix = returns.to_numpy()
    asset_names = list(returns.columns)

    linear, linear_scaler = run_linear_pca(data_matrix, n_components=config.components)
    rbf, _ = run_rbf_kernel_pca(data_matrix, n_components=config.components, gamma=config.rbf_gamma)
    quantum_sample_indices: Optional[np.ndarray] = None
    quantum_input = data_matrix
    if config.quantum_max_samples is not None and data_matrix.shape[0] > config.quantum_max_samples:
        rng = np.random.default_rng(config.seed)
        quantum_sample_indices = np.sort(
            rng.choice(data_matrix.shape[0], size=config.quantum_max_samples, replace=False)
        )
        quantum_input = data_matrix[quantum_sample_indices]
        if verbose:
            print(
                f"Sampling {quantum_input.shape[0]} of {data_matrix.shape[0]} observations "
                "for quantum kernel evaluation."
            )
    quantum, _ = run_quantum_kernel_pca(
        quantum_input,
        n_components=config.components,
        reps=config.feature_map_reps,
        entanglement="linear",
        backend_name=config.ibm_backend,
        shots=config.ibm_shots,
        batch_size=config.ibm_batch_size,
        channel=config.ibm_channel,
        instance=config.ibm_instance,
        token=config.ibm_token,
    )

    cov_cutoff = explained_variance_cutoff(linear, 0.9)
    q_cutoff = explained_variance_cutoff(quantum, 0.9)

    reconstruction_components = min(3, config.components)
    reconstructed = reconstruct_linear(linear, linear_scaler, reconstruction_components)
    lin_error = reconstruction_error(data_matrix, reconstructed)

    weights = np.full(len(asset_names), 1.0 / len(asset_names))
    portfolio_returns = data_matrix @ weights
    approx_returns = reconstructed @ weights

    var95 = value_at_risk(portfolio_returns, 0.95)
    var99 = value_at_risk(portfolio_returns, 0.99)
    cvar95 = expected_shortfall(portfolio_returns, 0.95)
    approx_var95 = value_at_risk(approx_returns, 0.95)

    exposure_pc1 = float(weights @ linear.eigenvectors[:, 0])
    hedge_direction = linear.eigenvectors[:, 0]
    norm = np.sum(np.abs(hedge_direction))
    hedge_weights = np.zeros_like(hedge_direction)
    if norm > 0:
        hedge_weights = (-np.sign(exposure_pc1) * hedge_direction) / norm

    train_returns, test_returns = split_train_test(
        data_matrix,
        ratio=config.train_ratio,
        min_train=max(config.backtest_window, 60),
    )

    portfolio_train = train_returns @ weights
    portfolio_test = test_returns @ weights

    approx_portfolio = reconstructed @ weights
    approx_train = approx_portfolio[: portfolio_train.shape[0]]
    approx_test = approx_portfolio[portfolio_train.shape[0] :]

    hedge_component = data_matrix @ hedge_weights
    hedge_train = hedge_component[: portfolio_train.shape[0]]
    hedge_test = hedge_component[portfolio_train.shape[0] :]

    hedged_train = portfolio_train + config.hedge_scale * hedge_train
    hedged_test = portfolio_test + config.hedge_scale * hedge_test
    hedged_returns = portfolio_returns + config.hedge_scale * hedge_component

    backtests: Dict[str, Dict[str, float]] = {}
    performance: Dict[str, Dict[str, float]] = {}
    hedged_var = hedged_cvar = float("nan")

    if test_returns.size == 0:
        if verbose:
            print("Insufficient hold-out window for VaR backtest / hedging evaluation.")
    else:
        bt_actual = rolling_var_backtest(
            portfolio_train,
            portfolio_test,
            confidence=config.var_confidence,
            window=config.backtest_window,
        )
        bt_factor = rolling_var_backtest(
            approx_train,
            approx_test,
            confidence=config.var_confidence,
            window=config.backtest_window,
        )
        bt_hedged = rolling_var_backtest(
            hedged_train,
            hedged_test,
            confidence=config.var_confidence,
            window=config.backtest_window,
        )
        backtests = {
            "actual": bt_actual,
            "factor_proxy": bt_factor,
            "hedged": bt_hedged,
        }

        base_stats = performance_summary(portfolio_test, config.frequency)
        hedged_stats = performance_summary(hedged_test, config.frequency)
        hedged_var = value_at_risk(hedged_test, config.var_confidence)
        hedged_cvar = expected_shortfall(hedged_test, config.var_confidence)
        performance = {"base": base_stats, "hedged": hedged_stats}

    risk_metrics = {
        "var_95": var95,
        "var_99": var99,
        "cvar_95": cvar95,
        "factor_var_95": approx_var95,
        "exposure_pc1": exposure_pc1,
        "hedged_var": hedged_var,
        "hedged_cvar": hedged_cvar,
    }

    market_returns = data_matrix.mean(axis=1)
    regimes = assign_regimes(market_returns)
    quantum_regimes = regimes if quantum_sample_indices is None else regimes[quantum_sample_indices]

    regime_stats = {
        "linear": regime_statistics(linear.scores, regimes),
        "rbf": regime_statistics(rbf.scores, regimes),
        "quantum": regime_statistics(quantum.scores, quantum_regimes),
    }

    if plot or save_plot:
        plot_embeddings(
            {
                "Linear PCA": linear,
                "RBF kernel PCA": rbf,
                "Quantum kernel PCA": quantum,
            },
            regimes={
                "Linear PCA": regimes,
                "RBF kernel PCA": regimes,
                "Quantum kernel PCA": quantum_regimes,
            },
            save_path=save_plot,
        )

    if verbose:
        print()
        print(f"Linear PCA explained variance: {np.round(linear.explained_variance_ratio, 4)}")
        print(f"RBF kernel PCA explained variance: {np.round(rbf.explained_variance_ratio, 4)}")
        print(f"Quantum kernel PCA explained variance: {np.round(quantum.explained_variance_ratio, 4)}")
        print(f"Components to reach 90% variance -> Linear: {cov_cutoff}, Quantum: {q_cutoff}")
        print()
        print(f"Linear PCA {reconstruction_components}-factor reconstruction error (Frobenius): {lin_error:.4f}")
        print()
        print("Equal-weight portfolio risk diagnostics:")
        print(f"  95% historical VaR           : {var95:.4f}")
        print(f"  99% historical VaR           : {var99:.4f}")
        print(f"  95% expected shortfall (CVaR): {cvar95:.4f}")
        print(f"  95% VaR from factor proxy    : {approx_var95:.4f}")
        print(f"  Exposure to first linear PC  : {exposure_pc1:+.4f}")
        if norm > 0:
            print("  Hedge weights to neutralise PC1 exposure (sign indicates long/short):")
            for name, weight in zip(asset_names, hedge_weights):
                if abs(weight) < 1e-4:
                    continue
                print(f"    {name:<15s}: {weight:+.4f}")
        print()

        if backtests:
            bt_actual = backtests["actual"]
            bt_factor = backtests["factor_proxy"]
            bt_hedged = backtests["hedged"]
            print(
                f"VaR backtest (rolling window {config.backtest_window}, confidence {config.var_confidence:.2f}):"
            )
            print(
                f"  Actual portfolio breach rate : {bt_actual['hit_rate']:.4f} "
                f"(expected {bt_actual['expected_rate']:.4f}), Kupiec LR: {bt_actual['kupiec_lr']:.4f}"
            )
            print(
                f"  Factor proxy breach rate     : {bt_factor['hit_rate']:.4f} "
                f"(expected {bt_factor['expected_rate']:.4f}), Kupiec LR: {bt_factor['kupiec_lr']:.4f}"
            )
            print(
                f"  Hedged portfolio breach rate : {bt_hedged['hit_rate']:.4f} "
                f"(expected {bt_hedged['expected_rate']:.4f}), Kupiec LR: {bt_hedged['kupiec_lr']:.4f}"
            )
            print(f"  Avg loss beyond VaR (actual) : {bt_actual['avg_excess']:.4f}")
            print()

            base_stats = performance["base"]
            hedged_stats = performance["hedged"]
            print("Hold-out performance summary (equal-weight portfolio):")
            print(
                f"  Base -> mean: {base_stats['mean']:.4f}, vol: {base_stats['std']:.4f}, "
                f"Sharpe: {base_stats['sharpe']:.3f}, max drawdown: {base_stats['max_drawdown']:.2%}"
            )
            print(
                f"  Hedged -> mean: {hedged_stats['mean']:.4f}, vol: {hedged_stats['std']:.4f}, "
                f"Sharpe: {hedged_stats['sharpe']:.3f}, max drawdown: {hedged_stats['max_drawdown']:.2%}"
            )
            print(
                f"  Hedged VaR@{config.var_confidence:.2f}: {risk_metrics['hedged_var']:.4f}, "
                f"CVaR@{config.var_confidence:.2f}: {risk_metrics['hedged_cvar']:.4f}"
            )
            print()

        print_regime_stats("Linear PCA", regime_stats["linear"])
        print_regime_stats("RBF kernel PCA", regime_stats["rbf"])
        print_regime_stats("Quantum kernel PCA", regime_stats["quantum"])

        print(
            "Workflow complete. Hedging and VaR summaries above leverage the extracted factors for downstream risk work."
        )

    quantum_sample_indices_list = (
        None if quantum_sample_indices is None else quantum_sample_indices.tolist()
    )

    outputs = WorkflowOutputs(
        config=config,
        asset_names=asset_names,
        explained_variance={
            "linear": linear.explained_variance_ratio,
            "rbf": rbf.explained_variance_ratio,
            "quantum": quantum.explained_variance_ratio,
        },
        variance_cutoff={"linear": cov_cutoff, "quantum": q_cutoff},
        reconstruction_error=lin_error,
        risk_metrics=risk_metrics,
        hedge_weights={name: float(weight) for name, weight in zip(asset_names, hedge_weights)},
        backtests=backtests,
        performance=performance,
        regime_stats=regime_stats,
        portfolio_returns=portfolio_returns,
        hedged_returns=hedged_returns,
        factor_proxy_returns=approx_returns,
        linear_result=linear,
        rbf_result=rbf,
        quantum_result=quantum,
        quantum_sample_indices=quantum_sample_indices_list,
    )
    return outputs

def explained_variance_cutoff(result: PCAResult, threshold: float) -> int:
    cumulative = np.cumsum(result.explained_variance_ratio)
    idx = np.searchsorted(cumulative, threshold)
    return int(idx + 1)


def reconstruct_linear(result: PCAResult, scaler: Standardizer, n_components: int) -> np.ndarray:
    if result.eigenvectors is None:
        raise ValueError("Eigenvectors required for reconstruction are missing.")
    basis = result.eigenvectors[:, :n_components]
    scores = result.scores[:, :n_components]
    reconstructed = scores @ basis.T
    return scaler.inverse_transform(reconstructed)


def reconstruction_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    diff = original - reconstructed
    return float(np.linalg.norm(diff, ord="fro") / np.linalg.norm(original, ord="fro"))


def value_at_risk(returns: np.ndarray, confidence: float) -> float:
    """Historical VaR expressed as a positive loss number."""
    losses = -returns
    return float(np.quantile(losses, confidence))


def expected_shortfall(returns: np.ndarray, confidence: float) -> float:
    """Conditional VaR (Expected Shortfall) based on empirical tail losses."""
    losses = -returns
    var = np.quantile(losses, confidence)
    tail_losses = losses[losses >= var]
    if tail_losses.size == 0:
        return float(var)
    return float(tail_losses.mean())


def split_train_test(data: np.ndarray, ratio: float, min_train: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    n_samples = data.shape[0]
    if n_samples <= min_train:
        return data, np.empty((0, data.shape[1]))
    split_idx = int(n_samples * ratio)
    split_idx = max(min_train, split_idx)
    split_idx = min(split_idx, n_samples - 1)
    return data[:split_idx], data[split_idx:]


def rolling_var_backtest(
    train_returns: np.ndarray,
    test_returns: np.ndarray,
    confidence: float,
    window: int,
) -> Dict[str, float | np.ndarray]:
    history = list(train_returns)
    predicted = []
    breaches = []
    losses = []

    for r in test_returns:
        lookback = history[-max(window, 1):]
        losses_hist = -np.array(lookback)
        var = float(np.quantile(losses_hist, confidence))
        predicted.append(var)
        loss = -r
        losses.append(loss)
        breaches.append(loss > var)
        history.append(r)

    breaches_array = np.asarray(breaches, dtype=bool)
    predicted_array = np.asarray(predicted, dtype=float)
    losses_array = np.asarray(losses, dtype=float)

    hit_rate = float(breaches_array.mean()) if breaches_array.size else 0.0
    excess_losses = losses_array[breaches_array] - predicted_array[breaches_array]
    avg_excess = float(excess_losses.mean()) if excess_losses.size else 0.0

    expected_rate = 1.0 - confidence
    n_obs = breaches_array.size
    if n_obs > 0 and 0 < hit_rate < 1:
        ll0 = (n_obs - breaches_array.sum()) * math.log(1 - expected_rate) + breaches_array.sum() * math.log(
            expected_rate
        )
        ll1 = (n_obs - breaches_array.sum()) * math.log(1 - hit_rate) + breaches_array.sum() * math.log(hit_rate)
        kupiec_lr = float(-2.0 * (ll0 - ll1))
    else:
        kupiec_lr = float("nan")

    return {
        "predicted_var": predicted_array,
        "breaches": breaches_array,
        "hit_rate": hit_rate,
        "avg_excess": avg_excess,
        "kupiec_lr": kupiec_lr,
        "expected_rate": expected_rate,
        "observations": n_obs,
    }


def annualization_factor(freq: str) -> float:
    freq = freq.upper()
    mapping = {
        "D": 252.0,
        "W": 52.0,
        "M": 12.0,
        "Q": 4.0,
        "A": 1.0,
    }
    return mapping.get(freq, 252.0)


def performance_summary(returns: np.ndarray, freq: str) -> Dict[str, float]:
    ann = annualization_factor(freq)
    if returns.size == 0:
        return {"mean": 0.0, "std": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=0))
    sharpe = float((mean / std) * np.sqrt(ann)) if std > 1e-12 else 0.0
    cumulative = np.cumprod(1.0 + returns)
    max_drawdown = 0.0
    peak = cumulative[0] if cumulative.size else 1.0
    for value in cumulative:
        peak = max(peak, value)
        drawdown = (value - peak) / peak
        max_drawdown = min(max_drawdown, drawdown)
    return {
        "mean": mean,
        "std": std,
        "sharpe": sharpe,
        "max_drawdown": float(max_drawdown),
    }


def assign_regimes(market_returns: np.ndarray, low_q: float = 0.25, high_q: float = 0.75) -> np.ndarray:
    low = np.quantile(market_returns, low_q)
    high = np.quantile(market_returns, high_q)
    regimes = np.zeros_like(market_returns, dtype=int)
    regimes[market_returns <= low] = -1  # bear
    regimes[market_returns >= high] = 1  # bull
    return regimes


def regime_statistics(scores: np.ndarray, regimes: np.ndarray) -> Dict[str, Dict[str, float]]:
    labels = { -1: "bear", 0: "neutral", 1: "bull" }
    stats: Dict[str, Dict[str, float]] = {}
    for key, name in labels.items():
        mask = regimes == key
        if np.any(mask):
            subset = scores[mask]
            stats[name] = {
                "pc1_mean": float(np.mean(subset[:, 0])),
                "pc1_std": float(np.std(subset[:, 0])),
                "pc1_skew": float(np.mean(((subset[:, 0] - np.mean(subset[:, 0])) / (np.std(subset[:, 0]) + 1e-12))**3)),
            }
    return stats


def plot_embeddings(
    embeddings: Dict[str, PCAResult],
    regimes: Dict[str, np.ndarray] | np.ndarray | None,
    save_path: str | None,
) -> None:
    if not embeddings:
        return

    num_views = len(embeddings)
    fig, axes = plt.subplots(1, num_views, figsize=(5 * num_views, 4), squeeze=False)
    axes = axes.ravel()

    for ax, (name, result) in zip(axes, embeddings.items()):
        if result.scores.shape[1] == 0:
            continue
        xs = result.scores[:, 0]
        ys = result.scores[:, 1] if result.scores.shape[1] > 1 else np.zeros_like(xs)
        reg_array: np.ndarray | None = None
        if regimes is not None:
            if isinstance(regimes, dict):
                reg_array = regimes.get(name)
            else:
                reg_array = regimes
        if reg_array is not None and len(reg_array) == len(xs):
            color_map = { -1: "#d62728", 0: "#7f7f7f", 1: "#2ca02c" }
            colors = [color_map.get(int(reg), "#7f7f7f") for reg in reg_array]
        else:
            colors = "tab:blue"
        ax.scatter(xs, ys, c=colors, alpha=0.75, edgecolor="none")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_title(name)

    fig.suptitle("Latent factor embeddings by regime", fontsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    else:
        plt.show()

    plt.close(fig)


def print_regime_stats(name: str, stats: Dict[str, Dict[str, float]]) -> None:
    print(f"{name} regime diagnostics:")
    for regime, metric in stats.items():
        print(
            f"  {regime:<7s} -> mean: {metric['pc1_mean']:+.4f}, "
            f"std: {metric['pc1_std']:.4f}, skew: {metric['pc1_skew']:+.4f}"
        )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=str, help="CSV with Date column and asset price levels.")
    parser.add_argument(
        "--assets",
        type=lambda x: [item.strip() for item in x.split(",") if item.strip()],
        default=None,
        help="Comma-separated list of asset tickers/columns to use.",
    )
    parser.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--frequency",
        type=str,
        default="D",
        help="Resampling frequency (e.g. D, W, M).",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=3,
        help="Number of principal components to compute.",
    )
    parser.add_argument(
        "--rbf-gamma",
        type=float,
        default=1.5,
        help="Gamma parameter for classical RBF kernel PCA.",
    )
    parser.add_argument(
        "--feature-map-reps",
        type=int,
        default=3,
        help="Repetitions for the ZZ feature map in the quantum kernel.",
    )
    parser.add_argument(
        "--quantum-max-samples",
        type=int,
        default=None,
        help="Maximum number of observations to feed into the quantum kernel (down-samples when larger).",
    )
    parser.add_argument(
        "--yfinance-tickers",
        type=lambda x: [item.strip() for item in x.split(",") if item.strip()],
        default=None,
        help="Comma-separated tickers to download via yfinance instead of using --prices or synthetic data.",
    )
    parser.add_argument(
        "--yfinance-interval",
        type=str,
        default="1d",
        help="Sampling interval for yfinance data (e.g. 1d, 1wk, 1mo).",
    )
    parser.add_argument(
        "--yfinance-no-auto-adjust",
        action="store_true",
        help="Disable yfinance auto-adjusted close prices.",
    )
    parser.add_argument(
        "--ibm-backend",
        type=str,
        default=None,
        help="IBM Quantum backend name for evaluating the quantum kernel via SWAP tests.",
    )
    parser.add_argument(
        "--ibm-shots",
        type=int,
        default=4096,
        help="Number of shots per SWAP-test circuit when using an IBM backend.",
    )
    parser.add_argument(
        "--ibm-batch-size",
        type=int,
        default=12,
        help="How many SWAP-test circuits to submit per hardware job.",
    )
    parser.add_argument(
        "--ibm-channel",
        type=str,
        choices=["ibm_cloud", "ibm_quantum"],
        default=None,
        help="Optional IBM Quantum channel override for QiskitRuntimeService.",
    )
    parser.add_argument(
        "--ibm-instance",
        type=str,
        default=None,
        help="Optional hub/group/project instance for IBM Quantum access.",
    )
    parser.add_argument(
        "--ibm-token",
        type=str,
        default=None,
        help="Optional IBM Quantum API token (otherwise environment configuration is used).",
    )
    parser.add_argument(
        "--synthetic-periods",
        type=int,
        default=600,
        help="Length of synthetic series if no CSV is provided.",
    )
    parser.add_argument(
        "--synthetic-assets",
        type=int,
        default=6,
        help="Number of assets in synthetic data if no CSV is provided.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=23,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of observations used for model calibration before backtesting.",
    )
    parser.add_argument(
        "--backtest-window",
        type=int,
        default=60,
        help="Rolling historical window (in observations) for VaR backtest.",
    )
    parser.add_argument(
        "--var-confidence",
        type=float,
        default=0.95,
        help="Confidence level for VaR calculations and backtests.",
    )
    parser.add_argument(
        "--hedge-scale",
        type=float,
        default=1.0,
        help="Notional multiple applied to the long/short hedge overlay derived from PC1.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable interactive plotting.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional path to save the embedding scatter comparison.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to persist structured workflow outputs as JSON.",
    )
    args = parser.parse_args()

    if args.prices and args.yfinance_tickers:
        parser.error("Specify either --prices or --yfinance-tickers, not both.")

    config = WorkflowConfig(
        prices=Path(args.prices) if args.prices else None,
        assets=args.assets,
        start=args.start,
        end=args.end,
        frequency=args.frequency,
        components=args.components,
        rbf_gamma=args.rbf_gamma,
        feature_map_reps=args.feature_map_reps,
        synthetic_periods=args.synthetic_periods,
        synthetic_assets=args.synthetic_assets,
        seed=args.seed,
        train_ratio=args.train_ratio,
        backtest_window=args.backtest_window,
        var_confidence=args.var_confidence,
        hedge_scale=args.hedge_scale,
        ibm_backend=args.ibm_backend,
        ibm_shots=args.ibm_shots,
        ibm_batch_size=args.ibm_batch_size,
        ibm_channel=args.ibm_channel,
        ibm_instance=args.ibm_instance,
        ibm_token=args.ibm_token,
        yfinance_tickers=args.yfinance_tickers,
        yfinance_interval=args.yfinance_interval,
        yfinance_auto_adjust=not args.yfinance_no_auto_adjust,
        quantum_max_samples=args.quantum_max_samples,
    )

    outputs = run_finance_quantum_pca_workflow(
        config,
        plot=not args.no_plot,
        save_plot=args.save_plot,
        verbose=True,
    )

    if args.save_json:
        output_path = Path(args.save_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(outputs.to_dict(), handle, indent=2)
        print(f"Saved workflow outputs to {output_path}")


if __name__ == "__main__":
    main()
