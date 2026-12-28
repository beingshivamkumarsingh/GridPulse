
"""Train and evaluate a historical NESO frequency forecasting model.

Pipeline:
1. Load and validate historical one-second NESO observations.
2. Build causal frequency-only features.
3. Create chronological train/calibration/test partitions.
4. Purge boundary samples to prevent future-target overlap.
5. Train a CPU-based LightGBM regressor.
6. Calibrate split-conformal prediction intervals.
7. Evaluate against a persistence baseline.
8. Save the model, calibration configuration, and evaluation report.

Important:
This is a historical forecasting experiment, not a certified grid
protection or operational control system.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from backend.real_data.neso import (
    FEATURES,
    HORIZON_SECONDS,
    SAMPLE_STEP_SECONDS,
    build_frequency_samples,
    load_neso_csv,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data"
    / "raw"
    / "neso_frequency_2021_04.csv"
)

MODEL_DIR = ROOT / "models" / "neso"

MODEL_PATH = MODEL_DIR / "frequency_forecaster.joblib"
CALIBRATION_PATH = MODEL_DIR / "conformal.json"
EVALUATION_PATH = MODEL_DIR / "evaluation.json"

ALPHA = 0.05

TRAIN_RATIO = 0.70
CALIBRATION_RATIO = 0.15

RANDOM_STATE = 42


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """Calculate forecasting error metrics."""

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have equal non-zero length.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Non-finite values found during metric calculation.")

    return {
        "mae_hz": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse_hz": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
    }


def calculate_conformal_quantile(
    residuals: np.ndarray,
    alpha: float = ALPHA,
) -> float:
    """Calculate the finite-sample split-conformal residual quantile."""

    residuals = np.asarray(residuals, dtype=np.float64)

    if residuals.ndim != 1 or len(residuals) == 0:
        raise ValueError("Calibration residuals must be a non-empty one-dimensional array.")

    if not np.isfinite(residuals).all():
        raise ValueError("Calibration residuals contain non-finite values.")

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between zero and one.")

    rank = int(
        np.ceil((len(residuals) + 1) * (1 - alpha))
    )

    if rank > len(residuals):
        raise ValueError(
            "Not enough calibration samples for the requested conformal level."
        )

    return float(
        np.sort(residuals)[rank - 1]
    )


def create_chronological_splits(
    x,
    y,
    timestamps,
    horizon_seconds: int,
    sample_step_seconds: int,
):
    """Create chronological partitions with a purged boundary gap.

    The purge prevents a training or calibration target from extending
    into the feature period of the following partition.

    Features in later partitions may still use historical observations
    from earlier periods. This is valid because those observations
    would be available in a real forecasting workflow.
    """

    n = len(x)

    if n != len(y) or n != len(timestamps):
        raise ValueError("Features, targets, and timestamps must have equal lengths.")

    if sample_step_seconds <= 0 or horizon_seconds <= 0:
        raise ValueError("Horizon and sampling interval must be positive.")

    train_end = int(n * TRAIN_RATIO)

    calibration_end = int(
        n * (TRAIN_RATIO + CALIBRATION_RATIO)
    )

    # Example:
    # 15-second horizon / 5-second sampling = 3 rows.
    # Purging these rows prevents their future targets from crossing
    # into the next partition's feature timestamps.
    purge_rows = int(
        np.ceil(horizon_seconds / sample_step_seconds)
    )

    train_stop = train_end - purge_rows
    calibration_stop = calibration_end - purge_rows

    if train_stop <= 0:
        raise ValueError("Insufficient samples for the training partition.")

    if calibration_stop <= train_end:
        raise ValueError("Insufficient samples for the calibration partition.")

    if calibration_end >= n:
        raise ValueError("Insufficient samples for the test partition.")

    x_train = x.iloc[:train_stop]
    y_train = y.iloc[:train_stop]

    x_cal = x.iloc[train_end:calibration_stop]
    y_cal = y.iloc[train_end:calibration_stop]

    x_test = x.iloc[calibration_end:]
    y_test = y.iloc[calibration_end:]

    train_timestamps = timestamps.iloc[:train_stop]
    calibration_timestamps = timestamps.iloc[train_end:calibration_stop]
    test_timestamps = timestamps.iloc[calibration_end:]

    if min(len(x_train), len(x_cal), len(x_test)) == 0:
        raise ValueError("One or more chronological partitions are empty.")

    # Explicit temporal boundary validation.
    # A training target must occur before the first calibration feature.
    # A calibration target must occur before the first test feature.
    target_offset = np.timedelta64(horizon_seconds, "s")

    train_last_target = (
        np.datetime64(train_timestamps.iloc[-1])
    )

    calibration_first_feature = (
        np.datetime64(timestamps.iloc[train_end])
    )

    calibration_last_target = (
        np.datetime64(calibration_timestamps.iloc[-1])
    )

    test_first_feature = (
        np.datetime64(timestamps.iloc[calibration_end])
    )

    # timestamps contain target timestamps, not feature timestamps.
    # The feature timestamp is therefore target timestamp - horizon.
    train_last_feature = train_last_target - target_offset
    calibration_first_feature = calibration_first_feature - target_offset

    calibration_last_feature = calibration_last_target - target_offset
    test_first_feature = test_first_feature - target_offset

    if train_last_feature + target_offset >= (
        calibration_first_feature + target_offset
    ):
        raise ValueError("Training/calibration temporal boundary check failed.")

    if calibration_last_feature + target_offset >= (
        test_first_feature + target_offset
    ):
        raise ValueError("Calibration/test temporal boundary check failed.")

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_cal": x_cal,
        "y_cal": y_cal,
        "x_test": x_test,
        "y_test": y_test,
        "train_timestamps": train_timestamps,
        "calibration_timestamps": calibration_timestamps,
        "test_timestamps": test_timestamps,
        "purge_rows": purge_rows,
        "original_train_boundary": train_end,
        "original_calibration_boundary": calibration_end,
    }


def create_model() -> LGBMRegressor:
    """Create a reproducible CPU-based LightGBM model."""

    return LGBMRegressor(
        objective="regression",
        n_estimators=250,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.04,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbosity=-1,
    )


def main():
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== GRIDPULSE NESO TRAINING ==========")

    # ---------------------------------------------------------
    # 1. Load historical data
    # ---------------------------------------------------------

    print("\n[1/7] Loading NESO historical frequency data...")

    raw = load_neso_csv(DATA_PATH)

    print(f"Raw observations: {len(raw):,}")
    print(f"Start: {raw['dtm'].iloc[0]}")
    print(f"End:   {raw['dtm'].iloc[-1]}")

    print(
        f"Frequency mean: {raw['f'].mean():.5f} Hz"
    )

    print(
        f"Frequency standard deviation: {raw['f'].std():.5f} Hz"
    )

    # ---------------------------------------------------------
    # 2. Build causal features
    # ---------------------------------------------------------

    print("\n[2/7] Building causal forecasting features...")

    x, y, timestamps = build_frequency_samples(
        raw,
        sample_step=SAMPLE_STEP_SECONDS,
        horizon=HORIZON_SECONDS,
    )

    print(f"Total samples: {len(x):,}")
    print(f"Feature count: {len(FEATURES)}")
    print(f"Sampling interval: {SAMPLE_STEP_SECONDS} seconds")
    print(f"Forecast horizon: {HORIZON_SECONDS} seconds")

    # ---------------------------------------------------------
    # 3. Chronological split with purging
    # ---------------------------------------------------------

    print("\n[3/7] Creating purged chronological partitions...")

    splits = create_chronological_splits(
        x=x,
        y=y,
        timestamps=timestamps,
        horizon_seconds=HORIZON_SECONDS,
        sample_step_seconds=SAMPLE_STEP_SECONDS,
    )

    x_train = splits["x_train"]
    y_train = splits["y_train"]

    x_cal = splits["x_cal"]
    y_cal = splits["y_cal"]

    x_test = splits["x_test"]
    y_test = splits["y_test"]

    print(f"Training samples:   {len(x_train):,}")
    print(f"Calibration samples:{len(x_cal):,}")
    print(f"Test samples:       {len(x_test):,}")
    print(f"Purged rows per boundary: {splits['purge_rows']}")

    print(
        "Test target period: "
        f"{splits['test_timestamps'].iloc[0]} "
        f"to {splits['test_timestamps'].iloc[-1]}"
    )

    # ---------------------------------------------------------
    # 4. Train LightGBM
    # ---------------------------------------------------------

    print("\n[4/7] Training LightGBM on CPU...")

    model = create_model()

    model.fit(
        x_train,
        y_train,
    )

    print("Model training completed.")

    # ---------------------------------------------------------
    # 5. Split-conformal calibration
    # ---------------------------------------------------------

    print("\n[5/7] Calibrating prediction intervals...")

    calibration_predictions = model.predict(x_cal)

    calibration_residuals = np.abs(
        y_cal.to_numpy(dtype=np.float64)
        - calibration_predictions
    )

    q_hat = calculate_conformal_quantile(
        calibration_residuals,
        alpha=ALPHA,
    )

    print(f"Alpha: {ALPHA}")
    print(f"Nominal confidence: {1 - ALPHA:.2%}")
    print(f"Calibration samples: {len(calibration_residuals):,}")
    print(f"Conformal q_hat: {q_hat:.6f} Hz")

    # ---------------------------------------------------------
    # 6. Evaluate on untouched test partition
    # ---------------------------------------------------------

    print("\n[6/7] Evaluating on chronological test data...")

    predictions = model.predict(x_test)

    actual = y_test.to_numpy(
        dtype=np.float64
    )

    # Persistence baseline:
    # Predict that the frequency 15 seconds ahead equals
    # the frequency observed at the current feature timestamp.
    baseline_predictions = (
        x_test["frequency_hz"].to_numpy(dtype=np.float64)
    )

    model_metrics = calculate_metrics(
        actual,
        predictions,
    )

    baseline_metrics = calculate_metrics(
        actual,
        baseline_predictions,
    )

    lower = predictions - q_hat
    upper = predictions + q_hat

    covered = (
        (actual >= lower)
        & (actual <= upper)
    )

    empirical_coverage = float(
        np.mean(covered)
    )

    mean_interval_width = float(
        2 * q_hat
    )

    mae_improvement_percent = float(
        (
            baseline_metrics["mae_hz"]
            - model_metrics["mae_hz"]
        )
        / baseline_metrics["mae_hz"]
        * 100
    )

    rmse_improvement_percent = float(
        (
            baseline_metrics["rmse_hz"]
            - model_metrics["rmse_hz"]
        )
        / baseline_metrics["rmse_hz"]
        * 100
    )

    print("\n========== TEST RESULTS ==========")

    print(
        f"LightGBM MAE:       "
        f"{model_metrics['mae_hz']:.6f} Hz"
    )

    print(
        f"Persistence MAE:    "
        f"{baseline_metrics['mae_hz']:.6f} Hz"
    )

    print(
        f"LightGBM RMSE:      "
        f"{model_metrics['rmse_hz']:.6f} Hz"
    )

    print(
        f"Persistence RMSE:   "
        f"{baseline_metrics['rmse_hz']:.6f} Hz"
    )

    print(
        f"MAE improvement:    "
        f"{mae_improvement_percent:.2f}%"
    )

    print(
        f"RMSE improvement:   "
        f"{rmse_improvement_percent:.2f}%"
    )

    print(
        f"Empirical coverage: "
        f"{empirical_coverage:.2%}"
    )

    print(
        f"Mean interval width:"
        f" {mean_interval_width:.6f} Hz"
    )

    # ---------------------------------------------------------
    # 7. Save reproducible artifacts
    # ---------------------------------------------------------

    print("\n[7/7] Saving model and evaluation artifacts...")

    joblib.dump(
        model,
        MODEL_PATH,
    )

    calibration = {
        "alpha": ALPHA,
        "confidence": 1 - ALPHA,
        "q_hat": q_hat,
        "calibration_samples": int(len(calibration_residuals)),
        "horizon_seconds": HORIZON_SECONDS,
        "sampling_interval_seconds": SAMPLE_STEP_SECONDS,
        "method": "absolute-residual split conformal",
        "boundary_purge_rows": splits["purge_rows"],
    }

    with CALIBRATION_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            calibration,
            file,
            indent=2,
        )

    results = {
        "dataset": "NESO Great Britain historical system frequency",
        "source_file": DATA_PATH.name,

        "data_period": {
            "start": str(raw["dtm"].iloc[0]),
            "end": str(raw["dtm"].iloc[-1]),
        },

        "raw_observations": int(len(raw)),
        "sample_count": int(len(x)),

        "sample_step_seconds": SAMPLE_STEP_SECONDS,
        "forecast_horizon_seconds": HORIZON_SECONDS,

        "feature_count": len(FEATURES),
        "features": FEATURES,

        "split": {
            "training": int(len(x_train)),
            "calibration": int(len(x_cal)),
            "test": int(len(x_test)),
            "method": "purged chronological 70/15/15",
            "purged_rows_per_boundary": splits["purge_rows"],
            "purge_horizon_seconds": HORIZON_SECONDS,
        },

        "lightgbm": model_metrics,

        "persistence_baseline": baseline_metrics,

        "improvement_over_persistence": {
            "mae_percent": mae_improvement_percent,
            "rmse_percent": rmse_improvement_percent,
        },

        "conformal": {
            "alpha": ALPHA,
            "nominal_confidence": 1 - ALPHA,
            "q_hat_hz": q_hat,
            "empirical_test_coverage": empirical_coverage,
            "mean_interval_width_hz": mean_interval_width,
            "method": "absolute-residual split conformal",
        },

        "test_period": {
            "start": str(splits["test_timestamps"].iloc[0]),
            "end": str(splits["test_timestamps"].iloc[-1]),
        },

        "model_configuration": {
            "algorithm": "LightGBM Regressor",
            "n_estimators": 250,
            "max_depth": 6,
            "num_leaves": 31,
            "learning_rate": 0.04,
            "random_state": RANDOM_STATE,
            "n_jobs": 2,
        },

        "caveats": [
            "Historical Great Britain frequency data, not Indian grid data.",
            "Frequency-only model; no voltage, load, solar, or THD inputs.",
            "The test set belongs to the same historical month as training.",
            "Temporal purging prevents direct target overlap across split boundaries.",
            "Non-overlapping targets do not guarantee independent residuals.",
            "Conformal coverage is empirical and not a safety guarantee.",
            "Historical test performance does not establish live-grid safety.",
            "This model is not certified for physical grid protection.",
        ],
    }

    with EVALUATION_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    print("\n========== ARTIFACTS SAVED ==========")
    print(f"Model:       {MODEL_PATH}")
    print(f"Calibration: {CALIBRATION_PATH}")
    print(f"Evaluation:  {EVALUATION_PATH}")

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
