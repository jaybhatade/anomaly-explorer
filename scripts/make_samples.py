"""Regenerate the example datasets in data/samples/ (seeded, reproducible)."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"
rng = np.random.default_rng(7)


def blobs_outliers() -> pd.DataFrame:
    a = rng.normal([-3, -2], 0.9, size=(250, 2))
    b = rng.normal([3, 3], 1.1, size=(250, 2))
    outliers = rng.uniform(-10, 10, size=(25, 2))
    return pd.DataFrame(np.vstack([a, b, outliers]), columns=["x", "y"]).round(3)


def card_transactions() -> pd.DataFrame:
    n, fraud = 600, 24
    normal = pd.DataFrame({
        "amount_usd": rng.lognormal(3.4, 0.6, n),
        "hour_of_day": np.clip(rng.normal(14, 4, n), 0, 23).round(),
        "distance_from_home_km": rng.exponential(6, n),
    })
    odd = pd.DataFrame({
        "amount_usd": rng.uniform(900, 3500, fraud),
        "hour_of_day": rng.choice([1, 2, 3, 4], fraud),
        "distance_from_home_km": rng.uniform(150, 900, fraud),
    })
    df = pd.concat([normal, odd], ignore_index=True).sample(frac=1, random_state=1)
    df.insert(0, "txn_id", [f"T{i:05d}" for i in range(1, len(df) + 1)])
    return df.round(2).reset_index(drop=True)


def sensor_readings() -> pd.DataFrame:
    n = 700
    t = np.arange(n)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="15min").strftime("%Y-%m-%d %H:%M"),
        "temperature_c": 70 + 3 * np.sin(t / 40) + rng.normal(0, 0.8, n),
        "vibration_mm_s": rng.normal(2.2, 0.25, n),
        "pressure_kpa": rng.normal(310, 4, n),
    })
    faults = rng.choice(n, 18, replace=False)
    df.loc[faults, "temperature_c"] += rng.uniform(8, 18, 18)
    df.loc[faults, "vibration_mm_s"] += rng.uniform(1.5, 3.5, 18)
    df.loc[faults[:6], "pressure_kpa"] -= rng.uniform(25, 45, 6)
    return df.round(2)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("blobs_outliers", blobs_outliers),
                     ("card_transactions", card_transactions),
                     ("sensor_readings", sensor_readings)]:
        fn().to_csv(OUT / f"{name}.csv", index=False)
        print("wrote", name)
