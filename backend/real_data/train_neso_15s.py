"""Train a separate LightGBM model using 15-second sample spacing."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from backend.real_data.neso import build_frequency_samples, load_neso_csv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "neso_frequency_2021_04.csv"
OUT = ROOT / "models" / "neso"


def score(actual, predicted):
    return {
        "mae_hz": float(mean_absolute_error(actual, predicted)),
        "rmse_hz": float(np.sqrt(mean_squared_error(actual, predicted))),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    raw = load_neso_csv(DATA)

    x, y, timestamps = build_frequency_samples(
        raw,
        sample_step=15,
        horizon=15,
    )

    n = len(x)
    train_end = int(n * 0.70)
    cal_end = int(n * 0.85)

    x_train, y_train = x.iloc[:train_end], y.iloc[:train_end]
    x_cal, y_cal = x.iloc[train_end:cal_end], y.iloc[train_end:cal_end]
    x_test, y_test = x.iloc[cal_end:], y.iloc[cal_end:]

    print("Training a dedicated 15-second sampling model...")
    print(f"Train: {len(x_train):,}")
    print(f"Calibration: {len(x_cal):,}")
    print(f"Test: {len(x_test):,}")

    model = LGBMRegressor(
        objective="regression",
        n_estimators=250,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.04,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=2,
        verbosity=-1,
    )

    model.fit(x_train, y_train)

    cal_predictions = model.predict(x_cal)
    residuals = np.abs(y_cal.to_numpy() - cal_predictions)

    alpha = 0.05
    rank = min(
        len(residuals),
        int(np.ceil((len(residuals) + 1) * (1 - alpha))),
    )
    q_hat = float(np.sort(residuals)[rank - 1])

    predictions = model.predict(x_test)
    actual = y_test.to_numpy()
    baseline = x_test["frequency_hz"].to_numpy()

    lower = predictions - q_hat
    upper = predictions + q_hat

    covered = (actual >= lower) & (actual <= upper)

    results = {
        "experiment": "Dedicated 15-second sampled training",
        "dataset": "NESO Great Britain historical frequency",
        "forecast_horizon_seconds": 15,
        "sample_step_seconds": 15,
        "split": {
            "training": len(x_train),
            "calibration": len(x_cal),
            "test": len(x_test),
            "method": "chronological 70/15/15",
        },
        "test_period": {
            "start": str(timestamps.iloc[cal_end]),
            "end": str(timestamps.iloc[-1]),
        },
        "lightgbm": score(actual, predictions),
        "persistence_baseline": score(actual, baseline),
        "conformal": {
            "alpha": alpha,
            "nominal_confidence": 1 - alpha,
            "q_hat_hz": q_hat,
            "test_coverage": float(covered.mean()),
            "mean_interval_width_hz": float(2 * q_hat),
        },
        "caveats": [
            "Historical Great Britain frequency observations.",
            "15-second spaced samples and 15-second forecast horizon.",
            "Conformal guarantee requires exchangeability assumptions.",
            "This is not a certified grid protection model.",
        ],
    }

    joblib.dump(model, OUT / "frequency_forecaster_15s.joblib")

    (OUT / "conformal_15s.json").write_text(
        json.dumps({
            "alpha": alpha,
            "confidence": 1 - alpha,
            "q_hat": q_hat,
            "calibration_samples": len(residuals),
            "horizon_seconds": 15,
            "sampling_interval_seconds": 15,
        }, indent=2),
        encoding="utf-8",
    )

    (OUT / "evaluation_15s.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n========== 15-SECOND MODEL ==========")
    print("LightGBM:", results["lightgbm"])
    print("Persistence:", results["persistence_baseline"])
    print("Conformal:", results["conformal"])
    print("\nSaved model and evaluation artifacts in:", OUT)


if __name__ == "__main__":
    main()
