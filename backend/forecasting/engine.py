
"""Customer-specific statistical forecasting engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.forecasting.eligibility import (
    validate_forecasting_eligibility,
)


def _forecast_values(
    history: np.ndarray,
    horizon_steps: int,
    method: str,
    trend_window: int,
) -> np.ndarray:
    """Generate future values using a transparent statistical baseline."""

    if len(history) == 0:
        raise ValueError("Forecast history cannot be empty.")

    latest = float(history[-1])

    if method == "persistence":
        return np.full(horizon_steps, latest, dtype=float)

    if method == "trend_adjusted":
        recent = history[-trend_window:]
        x = np.arange(len(recent), dtype=float)

        slope = float(np.polyfit(x, recent, 1)[0])
        steps = np.arange(1, horizon_steps + 1, dtype=float)

        return latest + slope * steps

    raise ValueError(f"Unsupported forecasting method: {method}")


def _calculate_metrics(
    actual: list[float],
    predicted: list[float],
) -> dict[str, float]:
    """Calculate validation error metrics."""

    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)

    if len(actual_array) == 0:
        raise ValueError("Validation observations cannot be empty.")

    errors = actual_array - predicted_array

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }


def _prepare_series(
    dataframe: pd.DataFrame,
    column_name: str,
) -> np.ndarray:
    """Convert a complete customer measurement into a numeric series.

    Missing or non-finite observations are rejected. Interpolation is
    deliberately avoided to prevent future-data leakage.
    """

    values = pd.to_numeric(
        dataframe[column_name],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    if values.isna().any():
        raise ValueError(
            "Missing or non-finite measurements are not supported "
            "for forecasting. Provide a complete measurement series."
        )

    result = values.to_numpy(dtype=float)

    if not np.isfinite(result).all():
        raise ValueError("Measurements contain non-finite values.")

    return result


def _evaluate_methods(
    values: np.ndarray,
    split_index: int,
    horizon_steps: int,
    trend_window: int,
) -> dict[str, Any]:
    """Evaluate forecasting methods using rolling chronological origins."""

    methods = ("persistence", "trend_adjusted")

    actual_by_lead = {
        method: [[] for _ in range(horizon_steps)]
        for method in methods
    }

    predicted_by_lead = {
        method: [[] for _ in range(horizon_steps)]
        for method in methods
    }

    validation_origins = 0

    for origin in range(split_index, len(values) - horizon_steps + 1):
        history = values[:origin]

        if len(history) < trend_window:
            continue

        validation_origins += 1

        for method in methods:
            predictions = _forecast_values(
                history,
                horizon_steps,
                method,
                trend_window,
            )

            for lead_index, prediction in enumerate(predictions):
                actual = float(values[origin + lead_index])

                actual_by_lead[method][lead_index].append(actual)
                predicted_by_lead[method][lead_index].append(
                    float(prediction)
                )

    if validation_origins < 3:
        raise ValueError(
            "Insufficient chronological validation origins. "
            "More historical observations are required."
        )

    results = {}

    for method in methods:
        all_actual = []
        all_predicted = []

        for lead_index in range(horizon_steps):
            all_actual.extend(actual_by_lead[method][lead_index])
            all_predicted.extend(predicted_by_lead[method][lead_index])

        residuals_by_lead = [
            (
                np.asarray(actual_by_lead[method][lead_index])
                - np.asarray(predicted_by_lead[method][lead_index])
            ).tolist()
            for lead_index in range(horizon_steps)
        ]

        lead_metrics = []

        for lead_index, residuals in enumerate(residuals_by_lead):
            errors = np.asarray(residuals, dtype=float)

            lead_metrics.append({
                "step": lead_index + 1,
                "mae": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "validation_samples": int(len(errors)),
            })

        results[method] = {
            "metrics": _calculate_metrics(
                all_actual,
                all_predicted,
            ),
            "residuals_by_lead": residuals_by_lead,
            "lead_metrics": lead_metrics,
        }

    return {
        "validation_origins": validation_origins,
        "methods": results,
    }


def _forecast_field(
    dataframe: pd.DataFrame,
    timestamps: pd.Series,
    column_name: str,
    sampling_interval_seconds: float,
    horizon_steps: int,
    trend_window: int,
    validation_fraction: float,
) -> dict[str, Any]:
    """Evaluate and forecast one customer measurement independently."""

    values = _prepare_series(dataframe, column_name)

    split_index = int(
        len(values) * (1 - validation_fraction)
    )

    evaluation = _evaluate_methods(
        values=values,
        split_index=split_index,
        horizon_steps=horizon_steps,
        trend_window=trend_window,
    )

    method_results = evaluation["methods"]

    selected_method = min(
        method_results,
        key=lambda name: method_results[name]["metrics"]["mae"],
    )

    selected_results = method_results[selected_method]

    predictions = _forecast_values(
        values,
        horizon_steps,
        selected_method,
        trend_window,
    )

    residuals_by_lead = selected_results["residuals_by_lead"]

    forecasts = []
    latest_timestamp = timestamps.iloc[-1]

    for lead_index, prediction in enumerate(predictions):
        residuals = np.asarray(
            residuals_by_lead[lead_index],
            dtype=float,
        )

        error_bound = (
            float(np.quantile(np.abs(residuals), 0.90))
            if len(residuals)
            else None
        )

        future_timestamp = (
            latest_timestamp
            + pd.Timedelta(
                seconds=sampling_interval_seconds * (lead_index + 1)
            )
        )

        forecasts.append({
            "step": lead_index + 1,
            "timestamp": future_timestamp.isoformat(),
            "predicted_value": float(prediction),
            "lower_bound": (
                float(prediction - error_bound)
                if error_bound is not None else None
            ),
            "upper_bound": (
                float(prediction + error_bound)
                if error_bound is not None else None
            ),
            "empirical_error_bound": error_bound,
        })

    return {
        "status": "completed",
        "column": column_name,
        "method": selected_method,
        "forecast_steps": horizon_steps,
        "validation_origins": evaluation["validation_origins"],
        "validation_metrics": {
            name: result["metrics"]
            for name, result in method_results.items()
        },
        "validation_lead_metrics": {
            name: result["lead_metrics"]
            for name, result in method_results.items()
        },
        "forecasts": forecasts,
    }


def forecast_customer_dataset(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    horizon_steps: int = 5,
    min_observations: int = 60,
    validation_fraction: float = 0.20,
    trend_window: int = 20,
) -> dict[str, Any]:
    """
    Forecast eligible customer measurement fields independently.

    No simulator or NESO models are loaded, modified, or reused.
    Incomplete measurement series are rejected instead of interpolated.
    """

    if horizon_steps < 1:
        raise ValueError("horizon_steps must be at least 1.")

    if min_observations < 30:
        raise ValueError("min_observations must be at least 30.")

    if not 0.10 <= validation_fraction <= 0.40:
        raise ValueError(
            "validation_fraction must be between 0.10 and 0.40."
        )

    if trend_window < 3 or trend_window >= min_observations:
        raise ValueError(
            "trend_window must be at least 3 and smaller "
            "than min_observations."
        )

    eligibility = validate_forecasting_eligibility(
        dataframe=dataframe,
        detected_fields=detected_fields,
        min_observations=min_observations,
        max_missing_fraction=0.0,
    )

    if not eligibility["eligible"]:
        return {
            "status": eligibility["status"],
            "reason": eligibility["reason"],
            "eligibility": eligibility,
            "forecasts": {},
            "models_modified": False,
            "automatic_retraining": False,
        }

    timestamp_column = eligibility["timestamp_column"]

    timestamps = pd.to_datetime(
        dataframe[timestamp_column],
        errors="coerce",
        utc=True,
    )

    interval = eligibility["sampling_interval_seconds"]

    forecasts = {}

    for canonical_name in eligibility["eligible_fields"]:
        column_name = detected_fields[canonical_name]

        try:
            forecasts[canonical_name] = _forecast_field(
                dataframe=dataframe,
                timestamps=timestamps,
                column_name=column_name,
                sampling_interval_seconds=interval,
                horizon_steps=horizon_steps,
                trend_window=trend_window,
                validation_fraction=validation_fraction,
            )

        except (ValueError, np.linalg.LinAlgError) as exc:
            forecasts[canonical_name] = {
                "status": "insufficient_data",
                "column": column_name,
                "reason": str(exc),
            }

    completed_fields = [
        name
        for name, result in forecasts.items()
        if result["status"] == "completed"
    ]

    return {
        "status": (
            "completed" if completed_fields else "insufficient_data"
        ),
        "sampling_interval_seconds": interval,
        "horizon_steps": horizon_steps,
        "completed_fields": completed_fields,
        "forecasts": forecasts,
        "eligibility": eligibility,
        "models_modified": False,
        "automatic_retraining": False,
        "interpretation": (
            "Forecasts are statistical estimates based on customer "
            "history. Incomplete measurement series are rejected. "
            "Empirical error ranges are not guaranteed confidence "
            "intervals or electrical safety limits."
        ),
    }
