# Quantum PCA For Financial Factors

This script (`src/finance_quantum_pca.py`) compares three latent-factor extractors for multi-asset return series:

1. **Linear PCA** – classic covariance eigen-decomposition.
2. **Classical RBF kernel PCA** – captures non-linear structure with an RBF kernel.
3. **Quantum kernel PCA** – embeds returns with a ZZ feature map and evaluates the kernel using Qiskit's statevector simulator.

The pipeline follows the research ideas of Lloyd et al. (2014) and Rebentrost et al. (2021) on quantum PCA and quantum finance.

## Data Inputs

- CSV with columns: `Date` plus one column per asset (price levels).
- Use `--assets` to select tickers; otherwise every numeric column is used.
- `--start` / `--end` allow slicing the sample window.
- Frequencies (`--frequency`) use pandas resampling strings (`D`, `W`, `M`, …).
- If no CSV is provided, a synthetic factor-driven market is generated (geometric Brownian motion with hidden macro factors) so the workflow stays runnable offline.

## Example Commands

```bash
# Historical data (CSV must exist locally)
python src/finance_quantum_pca.py \
  --prices data/sector_prices.csv \
  --assets XLF,XLE,XLK,XLI,XLB,XLP \
  --start 2018-01-01 --end 2024-01-01 \
  --components 4 --feature-map-reps 3 --rbf-gamma 2.0

# Synthetic sandbox with more aggressive quantum feature map
python src/finance_quantum_pca.py \
  --components 3 \
  --feature-map-reps 5 \
  --rbf-gamma 1.2 \
  --synthetic-periods 750 \
  --synthetic-assets 8 \
  --train-ratio 0.7 \
  --backtest-window 60 \
  --save-plot results/finance_qpca.png

# Hyperparameter sweep & larger synthetic market
python scripts/stress_test_quantum_pca.py \
  --synthetic-periods 2400 \
  --synthetic-assets 12 \
  --seeds 101 202 303 \
  --rbf-gamma-grid 0.7 1.1 1.5 \
  --feature-map-reps-grid 2 4 6 \
  --var-confidence 0.97 \
  --output results/qpca_stress_2400.csv

# Pull live prices with yfinance (daily data with auto-adjusted closes)
python src/finance_quantum_pca.py \
  --yfinance-tickers XLF,XLE,XLK,XLI,XLB,XLP \
  --start 2018-01-01 --end 2024-01-01 \
  --components 4 \
  --feature-map-reps 3 \
  --rbf-gamma 1.5 \
  --var-confidence 0.97 \
  --save-json results/qpca_live.json

# Run the quantum kernel on IBM Quantum hardware (requires configured account)
python src/finance_quantum_pca.py \
  --components 3 \
  --feature-map-reps 4 \
  --synthetic-periods 360 \
  --synthetic-assets 6 \
  --ibm-backend ibm_toronto \
  --ibm-shots 8192 \
  --ibm-batch-size 8 \
  --quantum-max-samples 128
```

## Outputs & Diagnostics

The script prints:

- Explained variance ratios for each method and the number of components needed to hit 90% variance.
- Linear PCA reconstruction error (3-factor approximation by default).
- Regime statistics: mean, volatility, and skew of the first component across bear / neutral / bull market buckets.
- Equal-weight portfolio risk metrics: 95%/99% VaR, expected shortfall, and a factor-based VaR using the linear 3-factor proxy.
- First-principal-component hedge weights that indicate how to neutralise dominant factor exposure with long/short positions across the input assets.
- Rolling VaR backtests (historical window configurable via `--backtest-window`) for the actual portfolio, the factor proxy, and the hedged overlay, including Kupiec LR statistics and breach severities.
- Hold-out performance summaries (mean, volatility, Sharpe, drawdown) comparing the base portfolio with a PC1-neutralised hedge overlay scaled by `--hedge-scale`.
- Optional scatter plots (one subplot per method) coloured by regime labels.
- JSON exports (`--save-json`) include the raw metrics plus `quantum_sample_indices` when a down-sampled quantum kernel is used, so you can trace which observations fed the hardware job.

Use these diagnostics to judge whether the quantum embedding concentrates risk in fewer factors or highlights regimes differently from classical baselines. Downstream applications include factor-aware hedging, stress testing, or Value-at-Risk estimation.

### Key Flags

- `--train-ratio`: fraction of samples reserved for calibration before the rolling backtest begins.
- `--backtest-window`: size of the historical window (in observations) used to compute the rolling VaR prediction.
- `--var-confidence`: confidence level shared by VaR and CVaR metrics.
- `--hedge-scale`: notional multiplier applied to the long/short hedge overlay derived from the first principal component.
- `--feature-map-reps`, `--rbf-gamma`: control the expressiveness of the quantum and classical non-linear embeddings.
- `--ibm-backend`, `--ibm-shots`, `--ibm-batch-size`: route quantum-kernel evaluation to IBM Quantum hardware and control sampling granularity (requires `qiskit-ibm-runtime` and account setup).
- `--yfinance-tickers`, `--yfinance-interval`, `--yfinance-no-auto-adjust`: download real price history from Yahoo Finance instead of loading a CSV or using synthetic data.
- `--quantum-max-samples`: limit the number of observations fed to the quantum kernel (useful to avoid massive SWAP-test batches on large datasets).

## Stress Testing & Larger Synthetic Samples

Use `scripts/stress_test_quantum_pca.py` to automate out-of-sample checks across seeds, RBF gammas, and quantum feature-map depths. By default it spins up a larger synthetic market (2,000 business days × 10 assets) so you can probe hedge stability and VaR calibration on deeper samples. The script logs each scenario's breach rate and Sharpe ratio, prints a ranked preview, and writes the full DataFrame to `results/quantum_pca_stress.csv` (override with `--output`).

Notable flags:

- `--seeds`: enumerate independent market realisations to pressure-test robustness.
- `--rbf-gamma-grid`, `--feature-map-reps-grid`: sweep hyperparameters without editing code.
- `--output`: point to a dedicated CSV if you want to archive multiple sweeps.

## Python API

The CLI now wraps an `run_finance_quantum_pca_workflow` helper, so you can plug the pipeline directly into notebooks or orchestrators:

```python
from pathlib import Path
from finance_quantum_pca import WorkflowConfig, run_finance_quantum_pca_workflow

config = WorkflowConfig(
    prices=Path("data/sector_prices.csv"),
    assets=["XLF", "XLE", "XLK", "XLI", "XLB", "XLP"],
    start="2018-01-01",
    end="2024-01-01",
    frequency="D",
    components=4,
    rbf_gamma=1.5,
    feature_map_reps=3,
    synthetic_periods=600,
    synthetic_assets=6,
    seed=23,
    train_ratio=0.7,
    backtest_window=60,
    var_confidence=0.97,
    hedge_scale=1.0,
    ibm_backend=None,
    ibm_shots=4096,
    ibm_batch_size=12,
    ibm_channel=None,
    ibm_instance=None,
    ibm_token=None,
    yfinance_tickers=None,
    yfinance_interval="1d",
)

results = run_finance_quantum_pca_workflow(config, plot=False, verbose=False)
print(results.risk_metrics)
```

## IBM Quantum Hardware Workflow

- Install and authenticate: `pip install qiskit-ibm-runtime` (already listed in `requirements.txt`), then either export `QISKIT_IBM_TOKEN` or run `qiskit-ibm-runtime login` to persist credentials. Specify `--ibm-channel` (`ibm_cloud` or `ibm_quantum`) and `--ibm-instance` when your account requires a hub/group/project path.
- Launch the script with `--ibm-backend <backend_name>` to evaluate the quantum kernel via SWAP tests on the selected device. The code batches circuits (`--ibm-batch-size`) and uses the provided shot budget (`--ibm-shots`) to estimate fidelities; diagonal kernel entries are still set analytically to 1. If the dataset is large, add `--quantum-max-samples 128` (or similar) so the hardware job stays tractable.
- Expect queue time: hardware jobs are subject to backend availability, so factor the queue latency and device noise into downstream interpretation of variance capture, hedging performance, and VaR diagnostics.

## Dependencies

Install requirements with:

```bash
UV_CACHE_DIR=.uv-cache uv pip install -r requirements.txt
```

Key packages: `numpy`, `pandas`, `matplotlib`, `qiskit>=2.2`, `qiskit-ibm-runtime>=0.23` for hardware access, and `yfinance` for live price downloads.
