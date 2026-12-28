
"""Run chronological diagnostics on non-overlapping NESO forecasts.

Uses:
- The primary model trained with five-second sampled observations.
- Fifteen-second spaced evaluation samples.
- Purged chronological calibration and test partitions.
- Split-conformal interval calibration.
- Persistence baseline comparison.
- Daily coverage and MAE.
- Test residual autocorrelation.

This is a historical diagnostic, not a grid safety assessment.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.real_data.neso import (
    HORIZON_SECONDS,
    build_frequency_samples,
    load_neso_csv,
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "raw" / "neso_frequency_2021_04.csv"

MODEL = ROOT / "models" / "neso" / "frequency_forecaster.joblib"

OUTPUT = ROOT / "models" / "neso" / "diagnostics.json"

ALPHA = 0.05
DIAGNOSTIC_STEP_SECONDS = 15
TRAIN_RATIO = 0.70
CALIBRATION_RATIO = 0.15


def calculate_metrics(actual, predicted):
    """Calculate MAE and RMSE."""

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have equal non-zero length.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Non-finite values detected.")

    return {
        "mae_hz": float(np.mean(np.abs(actual - predicted))),
        "rmse_hz": float(np.sqrt(np.mean((actual - predicted) ** 2))),
    }


def calculate_conformal_quantile(residuals, alpha=ALPHA):
    """Calculate the finite-sample split-conformal quantile."""

    residuals = np.asarray(residuals, dtype=np.float64)

    if residuals.ndim != 1 or len(residuals) == 0:
        raise ValueError("Calibration residuals must be non-empty.")

    if not np.isfinite(residuals).all():
        raise ValueError("Calibration residuals contain non-finite values.")

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between zero and one.")

    rank = int(np.ceil((len(residuals) + 1) * (1 - alpha)))

    if rank > len(residuals):
        raise ValueError("Insufficient calibration samples.")

    return float(np.sort(residuals)[rank - 1])


def create_purged_splits(x, y, timestamps):
    """Create purged chronological diagnostic partitions."""

    n = len(x)

    if n != len(y) or n != len(timestamps):
        raise ValueError("Features, targets, and timestamps must have equal lengths.")

    train_end = int(n * TRAIN_RATIO)

    calibration_end = int(
        n * (TRAIN_RATIO + CALIBRATION_RATIO)
    )

    purge_rows = int(
        np.ceil(HORIZON_SECONDS / DIAGNOSTIC_STEP_SECONDS)
    )

    train_stop = train_end - purge_rows
    calibration_stop = calibration_end - purge_rows

    if train_stop <= 0 or calibration_stop <= train_end:
        raise ValueError("Insufficient samples for chronological partitions.")

    if calibration_end >= n:
        raise ValueError("Insufficient test samples.")

    return {
        "x_cal": x.iloc[train_end:calibration_stop],
        "y_cal": y.iloc[train_end:calibration_stop],
        "x_test": x.iloc[calibration_end:],
        "y_test": y.iloc[calibration_end:],
        "test_timestamps": timestamps.iloc[calibration_end:],
        "purge_rows": purge_rows,
    }


def calculate_daily_metrics(timestamps, actual, predicted, covered):
    """Calculate per-day forecasting and interval metrics."""

    daily = pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps).to_numpy(),
        "actual": actual,
        "predicted": predicted,
        "covered": covered,
        "absolute_error": np.abs(actual - predicted),
    })

    daily["date"] = daily["timestamp"].dt.strftime("%Y-%m-%d")

    results = {}

    for date, group in daily.groupby("date"):
        results[date] = {
            "samples": int(len(group)),
            "coverage": float(group["covered"].mean()),
            "mae_hz": float(group["absolute_error"].mean()),
            "rmse_hz": float(
                np.sqrt(
                    np.mean(
                        (group["actual"] - group["predicted"]) ** 2
                    )
                )
            ),
        }

    return results


def calculate_autocorrelation(residuals):
    """Calculate lag-one residual autocorrelation."""

    residuals = np.asarray(residuals, dtype=np.float64)

    if len(residuals) < 2:
        return None

    if np.std(residuals[:-1]) == 0 or np.std(residuals[1:]) == 0:
        return None

    return float(
        np.corrcoef(
            residuals[:-1],
            residuals[1:],
        )[0, 1]
    )


def main():
    print("\n========== GRIDPULSE NESO DIAGNOSTICS ==========")

    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    if not MODEL.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL}")

    # -----------------------------------------------------
    # 1. Load dataset and trained model
    # -----------------------------------------------------

    print("\n[1/6] Loading dataset and trained model...")

    raw = load_neso_csv(DATA)

    model = joblib.load(MODEL)

    # -----------------------------------------------------
    # 2. Build non-overlapping diagnostic samples
    # -----------------------------------------------------

    print("\n[2/6] Building 15-second diagnostic samples...")

    x, y, timestamps = build_frequency_samples(
        raw,
        sample_step=DIAGNOSTIC_STEP_SECONDS,
        horizon=HORIZON_SECONDS,
    )

    print(f"Total samples: {len(x):,}")

    # -----------------------------------------------------
    # 3. Chronological split with purge
    # -----------------------------------------------------

    print("\n[3/6] Creating purged chronological partitions...")

    splits = create_purged_splits(
        x,
        y,
        timestamps,
    )

    x_cal = splits["x_cal"]
    y_cal = splits["y_cal"].to_numpy(dtype=np.float64)

    x_test = splits["x_test"]
    y_test = splits["y_test"].to_numpy(dtype=np.float64)

    test_timestamps = splits["test_timestamps"]

    print(f"Calibration samples: {len(x_cal):,}")
    print(f"Test samples: {len(x_test):,}")
    print(f"Purged rows per boundary: {splits['purge_rows']}")

    # -----------------------------------------------------
    # 4. Conformal calibration
    # -----------------------------------------------------

    print("\n[4/6] Calibrating conformal prediction interval...")

    calibration_predictions = model.predict(x_cal)

    calibration_residuals = np.abs(
        y_cal - calibration_predictions
    )

    q_hat = calculate_conformal_quantile(
        calibration_residuals,
        ALPHA,
    )

    print(f"Conformal q_hat: {q_hat:.6f} Hz")

    # -----------------------------------------------------
    # 5. Test evaluation
    # -----------------------------------------------------

    print("\n[5/6] Evaluating the untouched test partition...")

    predictions = model.predict(x_test)

    baseline = x_test["frequency_hz"].to_numpy(
        dtype=np.float64
    )

    lower = predictions - q_hat
    upper = predictions + q_hat

    covered = (
        (y_test >= lower)
        & (y_test <= upper)
    )

    model_metrics = calculate_metrics(
        y_test,
        predictions,
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline,
    )

    coverage = float(covered.mean())

    mean_interval_width = float(2 * q_hat)

    residuals = y_test - predictions

    residual_autocorrelation = calculate_autocorrelation(
        residuals
    )

    daily_results = calculate_daily_metrics(
        test_timestamps,
        y_test,
        predictions,
        covered,
    )

    mae_improvement = float(
        (
            baseline_metrics["mae_hz"] - model_metrics["mae_hz"]
        )
        / baseline_metrics["mae_hz"]
        * 100
    )

    # -----------------------------------------------------
    # 6. Save diagnostic report
    # -----------------------------------------------------

    print("\n[6/6] Saving diagnostic report...")

    results = {
        "evaluation": "Purged 15-second non-overlapping forecast targets",

        "dataset": "NESO Great Britain historical system frequency",

        "model_training_sampling_interval_seconds": 5,

        "diagnostic_sampling_interval_seconds": DIAGNOSTIC_STEP_SECONDS,

        "forecast_horizon_seconds": HORIZON_SECONDS,

        "samples": {
            "total": int(len(x)),
            "calibration": int(len(x_cal)),
            "test": int(len(x_test)),
        },

        "split": {
            "method": "purged chronological 70/15/15",
            "purged_rows_per_boundary": splits["purge_rows"],
            "purge_horizon_seconds": HORIZON_SECONDS,
        },

        "test_period": {
            "start": str(test_timestamps.iloc[0]),
            "end": str(test_timestamps.iloc[-1]),
        },

        "lightgbm": model_metrics,

        "persistence_baseline": baseline_metrics,

        "improvement_over_persistence": {
            "mae_percent": mae_improvement,
        },

        "conformal": {
            "alpha": ALPHA,
            "nominal_confidence": 1 - ALPHA,
            "q_hat_hz": q_hat,
            "test_coverage": coverage,
            "mean_interval_width_hz": mean_interval_width,
            "method": "absolute-residual split conformal",
        },

        "test_residual_autocorrelation_lag_1": residual_autocorrelation,

        "daily_results": daily_results,

        "caveats": [
            "The forecasting model was trained using five-second sampled examples.",
            "This diagnostic uses fifteen-second spaced forecast targets.",
            "The diagnostic uses the same historical April 2021 dataset.",
            "The test period is not an independent external dataset.",
            "Non-overlapping targets do not guarantee independent residuals.",
            "Temporal purging reduces direct boundary overlap.",
            "Conformal coverage is empirical and not a safety guarantee.",
            "Historical performance does not establish live-grid safety.",
            "This is not a certified physical grid protection model.",
        ],
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n========== DIAGNOSTIC RESULTS ==========")

    print("LightGBM:", model_metrics)
    print("Persistence:", baseline_metrics)

    print(f"MAE improvement: {mae_improvement:.2f}%")

    print(f"Conformal q_hat: {q_hat:.6f} Hz")
    print(f"Test coverage: {coverage:.2%}")
    print(f"Mean interval width: {mean_interval_width:.6f} Hz")

    print(
        "Residual autocorrelation:",
        residual_autocorrelation,
    )

    print("\n========== DAILY COVERAGE ==========")

    for date, values in daily_results.items():
        print(
            f"{date}: "
            f"coverage={values['coverage']:.2%}, "
            f"MAE={values['mae_hz']:.6f} Hz, "
            f"samples={values['samples']:,}"
        )

    print(f"\nDiagnostic report saved: {OUTPUT}")

    print("\n========== DIAGNOSTICS COMPLETED ==========")


if __name__ == "__main__":
    main()
