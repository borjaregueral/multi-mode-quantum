import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def business_days(start: datetime, count: int) -> list[datetime]:
    days: list[datetime] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def main() -> None:
    np.random.seed(23)
    periods = 800
    asset_names = ["ETF1", "ETF2", "ETF3", "ETF4", "ETF5"]
    loadings = {
        "ETF1": (0.9, 0.2, 0.07),
        "ETF2": (0.7, 0.3, 0.09),
        "ETF3": (0.5, 0.6, 0.08),
        "ETF4": (1.2, 0.4, 0.10),
        "ETF5": (0.4, 1.1, 0.11),
    }
    mu = np.array([0.04, 0.03])
    cov = np.array([[0.05, 0.025], [0.025, 0.04]])
    chol = np.linalg.cholesky(cov)

    dates = business_days(datetime(2015, 1, 1), periods)
    prices = {name: [100.0] for name in asset_names}

    dt = 1 / 252
    for _ in range(1, periods):
        shock_vec = mu * dt + chol @ np.random.normal(size=2) * np.sqrt(dt)
        for name in asset_names:
            beta1, beta2, vol = loadings[name]
            specific = np.random.normal(scale=vol * np.sqrt(dt))
            prev = prices[name][-1]
            drift = 0.02 * dt
            total_shock = beta1 * shock_vec[0] + beta2 * shock_vec[1] + specific
            prices[name].append(prev * np.exp(drift - 0.5 * vol**2 * dt + total_shock))

    Path("data").mkdir(exist_ok=True)
    output_path = Path("data") / "sample_sector_prices.csv"

    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date"] + asset_names)
        for idx, date in enumerate(dates):
            row = [date.strftime("%Y-%m-%d")]
            row += [f"{prices[name][idx]:.4f}" for name in asset_names]
            writer.writerow(row)

    print(f"Wrote {output_path} with {len(dates)} rows and {len(asset_names)} assets.")


if __name__ == "__main__":
    main()
