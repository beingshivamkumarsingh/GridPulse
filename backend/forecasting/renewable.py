
"""Dedicated customer-specific renewable energy forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.forecasting.engine import forecast_customer_dataset


HORIZON_PROFILES = {
    "short": {
        "description": "Short-term renewable generation outlook",
        "steps": 5,
    },
    "medium": {
        "description": "Medium-term renewable generation outlook",
        "steps": 15,
    },
    "long": {
        "description": "Longer-term renewable generation outlook",
        "steps": 30,
    },
}

RENEWABLE_FIELDS = ("solar_kw", "wind_kw")


def _validate_renewable_series(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    canonical_field: str,
    min_observations: int,
) -> dict[str, Any]:
    """Validate one renewable generation series independently."""

    column = detected_fields.get(canonical_field)

    if not column or column not in dataframe.columns:
        return {
            "eligible": False,
            "status": f"missing_{canonical_field}_field",
            "reason": (
                f"A recognized {canonical_field} measurement "
                "is required."
            ),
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
                f"At least {min_observations} valid "
                f"{canonical_field} observations are required."
            ),
            "valid_observations": valid_count,
            "missing_observations": missing_count,
        }

    if missing_count:
        return {
            "eligible": False,
            "status": "incomplete_series",
            "reason": (
                f"{canonical_field} forecasting requires a complete "
                "measurement series. Missing values are not interpolated."
            ),
            "valid_observations": valid_count,
            "missing_observations": missing_count,
        }

    if (values < 0).any():
        return {
            "eligible": False,
            "status": "invalid_generation_values",
            "reason": (
                f"Negative {canonical_field} values are not supported. "
                "Confirm the customer's measurement sign convention "
                "before treating negative values as generation."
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
    canonical_field: str,
) -> dict[str, Any]:
    """Find the maximum predicted generation within the horizon."""

    if not forecasts:
        return {
            "available": False,
            "reason": "No completed forecasts are available.",
        }

    peak = max(
        forecasts,
        key=lambda item: item["predicted_value"],
    )

    return {
        "available": True,
        "predicted_peak_kw": peak["predicted_value"],
        "timestamp": peak["timestamp"],
        "forecast_step": peak["step"],
        "target": canonical_field,
        "interpretation": (
            "Estimated maximum generation among the forecast steps. "
            "This is not a guaranteed future generation peak."
        ),
    }


def _forecast_one_renewable(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    canonical_field: str,
    horizon_steps: int,
    min_observations: int,
    validation_fraction: float,
    trend_window: int,
) -> dict[str, Any]:
    """Forecast one renewable field without depending on another."""

    eligibility = _validate_renewable_series(
        dataframe=dataframe,
        detected_fields=detected_fields,
        canonical_field=canonical_field,
        min_observations=min_observations,
    )

    if not eligibility["eligible"]:
        return {
            "status": eligibility["status"],
            "reason": eligibility["reason"],
            "eligibility": eligibility,
            "forecasts": None,
        }

    # Only pass the timestamp and current renewable field to the engine.
    # Solar and wind therefore cannot block each other's forecasts.
    isolated_fields = {
        "timestamp": detected_fields["timestamp"],
        canonical_field: eligibility["column"],
    }

    result = forecast_customer_dataset(
        dataframe=dataframe,
        detected_fields=isolated_fields,
        horizon_steps=horizon_steps,
        min_observations=min_observations,
        validation_fraction=validation_fraction,
        trend_window=trend_window,
    )

    if result["status"] != "completed":
        return {
            "status": result["status"],
            "reason": result.get("reason"),
            "eligibility": eligibility,
            "forecasts": None,
        }

    field_result = result["forecasts"].get(canonical_field)

    if not field_result or field_result["status"] != "completed":
        return {
            "status": "insufficient_data",
            "reason": (
                "The statistical forecasting engine could not "
                f"complete the {canonical_field} forecast."
            ),
            "eligibility": eligibility,
            "forecasts": None,
        }

    forecasts = field_result["forecasts"]

    return {
        "status": "completed",
        "target": canonical_field,
        "column": eligibility["column"],
        "eligibility": eligibility,
        "selected_method": field_result["method"],
        "validation_metrics": field_result["validation_metrics"],
        "lead_metrics": field_result["validation_lead_metrics"],
        "validation_origins": field_result["validation_origins"],
        "forecasts": forecasts,
        "peak_generation": _peak_summary(
            forecasts,
            canonical_field,
        ),
        "horizon": {
            "steps": horizon_steps,
            "sampling_interval_seconds": (
                result["sampling_interval_seconds"]
            ),
            "duration_seconds": (
                horizon_steps * result["sampling_interval_seconds"]
            ),
        },
    }


def forecast_customer_renewables(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    horizon_profile: str = "short",
    min_observations: int = 60,
    validation_fraction: float = 0.20,
    trend_window: int = 20,
) -> dict[str, Any]:
    """
    Forecast customer solar and wind generation independently.

    Either renewable field can be forecast without the other.
    No existing model is modified or retrained.
    No simulator or NESO data is accessed.
    """

    if horizon_profile not in HORIZON_PROFILES:
        raise ValueError(
            "horizon_profile must be short, medium, or long."
        )

    if min_observations < 30:
        raise ValueError("min_observations must be at least 30.")

    if "timestamp" not in detected_fields:
        return {
            "status": "invalid_data",
            "reason": "A recognized timestamp column is required.",
            "forecasts": {},
            "models_modified": False,
            "automatic_retraining": False,
        }

    if detected_fields["timestamp"] not in dataframe.columns:
        return {
            "status": "invalid_data",
            "reason": "The detected timestamp column is missing.",
            "forecasts": {},
            "models_modified": False,
            "automatic_retraining": False,
        }

    profile = HORIZON_PROFILES[horizon_profile]
    horizon_steps = profile["steps"]

    results = {}

    for canonical_field in RENEWABLE_FIELDS:
        results[canonical_field] = _forecast_one_renewable(
            dataframe=dataframe,
            detected_fields=detected_fields,
            canonical_field=canonical_field,
            horizon_steps=horizon_steps,
            min_observations=min_observations,
            validation_fraction=validation_fraction,
            trend_window=trend_window,
        )

    completed_fields = [
        field
        for field, result in results.items()
        if result["status"] == "completed"
    ]

    if completed_fields:
        overall_status = "completed"
    elif all(
        result["status"].startswith("missing_")
        for result in results.values()
    ):
        overall_status = "no_renewable_fields"
    else:
        overall_status = "insufficient_data"

    return {
        "status": overall_status,
        "horizon": {
            "profile": horizon_profile,
            "description": profile["description"],
            "steps": horizon_steps,
        },
        "completed_fields": completed_fields,
        "forecasts": results,
        "models_modified": False,
        "automatic_retraining": False,
        "interpretation": (
            "Solar and wind forecasts are statistical estimates "
            "evaluated independently using customer-provided "
            "historical measurements. Forecast duration depends "
            "on the dataset sampling interval. Peak generation is "
            "the maximum predicted value within the requested "
            "horizon. Empirical error ranges are not guaranteed "
            "confidence intervals. These estimates do not establish "
            "renewable plant availability or guaranteed future "
            "energy production."
        ),
    }
