
"""Dedicated customer-specific electrical load forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.forecasting.engine import forecast_customer_dataset


HORIZON_PROFILES = {
    "short": {
        "description": "Short-term operational outlook",
        "steps": 5,
    },
    "medium": {
        "description": "Medium-term operational outlook",
        "steps": 15,
    },
    "long": {
        "description": "Longer-term operational outlook",
        "steps": 30,
    },
}


def _validate_load_series(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    min_observations: int,
) -> dict[str, Any]:
    """Validate the load measurement independently."""

    column = detected_fields.get("load_kw")

    if not column or column not in dataframe.columns:
        return {
            "eligible": False,
            "status": "missing_load_field",
            "reason": "A recognized load_kw measurement is required.",
        }

    values = pd.to_numeric(
        dataframe[column],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    valid_count = int(values.notna().sum())
    missing_count = int(values.isna().sum())

    if valid_count < min_observations:
        return {
            "eligible": False,
            "status": "insufficient_data",
            "reason": (
                f"At least {min_observations} valid load observations "
                "are required."
            ),
            "valid_observations": valid_count,
            "missing_observations": missing_count,
        }

    if missing_count:
        return {
            "eligible": False,
            "status": "incomplete_load_series",
            "reason": (
                "Load forecasting requires a complete measurement "
                "series. Missing values are not interpolated."
            ),
            "valid_observations": valid_count,
            "missing_observations": missing_count,
        }

    if (values < 0).any():
        return {
            "eligible": False,
            "status": "invalid_load_values",
            "reason": (
                "Negative load values require explicit customer "
                "measurement semantics and are not supported."
            ),
            "valid_observations": valid_count,
            "missing_observations": 0,
        }

    return {
        "eligible": True,
        "status": "eligible",
        "column": column,
        "valid_observations": valid_count,
        "missing_observations": 0,
    }


def _peak_summary(
    forecasts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize the maximum predicted load within the horizon."""

    if not forecasts:
        return {
            "available": False,
            "reason": "No completed load forecasts are available.",
        }

    peak = max(
        forecasts,
        key=lambda item: item["predicted_value"],
    )

    return {
        "available": True,
        "predicted_peak_load_kw": peak["predicted_value"],
        "timestamp": peak["timestamp"],
        "forecast_step": peak["step"],
        "interpretation": (
            "Estimated maximum load among the generated forecast "
            "steps. This is not a guaranteed future demand peak."
        ),
    }


def forecast_customer_load(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    horizon_profile: str = "short",
    min_observations: int = 60,
    validation_fraction: float = 0.20,
    trend_window: int = 20,
) -> dict[str, Any]:
    """
    Generate a dedicated customer load forecast.

    Reuses the existing statistical forecasting engine.
    Does not modify models, retrain models, or access NESO data.
    """

    if horizon_profile not in HORIZON_PROFILES:
        raise ValueError(
            "horizon_profile must be short, medium, or long."
        )

    profile = HORIZON_PROFILES[horizon_profile]
    horizon_steps = profile["steps"]

    eligibility = _validate_load_series(
        dataframe=dataframe,
        detected_fields=detected_fields,
        min_observations=min_observations,
    )

    if not eligibility["eligible"]:
        return {
            "status": eligibility["status"],
            "reason": eligibility["reason"],
            "load_eligibility": eligibility,
            "forecast": None,
            "models_modified": False,
            "automatic_retraining": False,
        }

    result = forecast_customer_dataset(
        dataframe=dataframe,
        detected_fields=detected_fields,
        horizon_steps=horizon_steps,
        min_observations=min_observations,
        validation_fraction=validation_fraction,
        trend_window=trend_window,
    )

    if result["status"] != "completed":
        return {
            "status": result["status"],
            "reason": result.get("reason"),
            "load_eligibility": eligibility,
            "forecast": None,
            "models_modified": False,
            "automatic_retraining": False,
        }

    load_result = result["forecasts"].get("load_kw")

    if not load_result or load_result["status"] != "completed":
        return {
            "status": "insufficient_data",
            "reason": (
                "The existing forecasting engine could not generate "
                "a completed load forecast."
            ),
            "load_eligibility": eligibility,
            "forecast": None,
            "models_modified": False,
            "automatic_retraining": False,
        }

    metrics = load_result["validation_metrics"]

    # Lead-wise MAE/RMSE are calculated by the generic engine
    # using chronological validation residuals.
    lead_evaluation = load_result["validation_lead_metrics"]

    forecasts = load_result["forecasts"]

    return {
        "status": "completed",
        "target": "load_kw",
        "column": eligibility["column"],
        "horizon": {
            "profile": horizon_profile,
            "description": profile["description"],
            "steps": horizon_steps,
            "sampling_interval_seconds": (
                result["sampling_interval_seconds"]
            ),
            "duration_seconds": (
                horizon_steps
                * result["sampling_interval_seconds"]
            ),
        },
        "selected_method": load_result["method"],
        "validation_metrics": metrics,
        "lead_metrics": lead_evaluation,
        "validation_origins": load_result["validation_origins"],
        "forecasts": forecasts,
        "peak_load": _peak_summary(forecasts),
        "interpretation": (
            "This is a statistical estimate based on customer-provided "
            "load history. Forecast horizon duration depends on the "
            "dataset sampling interval. Peak load is the maximum "
            "predicted value within the requested horizon. Empirical "
            "error ranges are not guaranteed confidence intervals."
        ),
        "models_modified": False,
        "automatic_retraining": False,
    }
