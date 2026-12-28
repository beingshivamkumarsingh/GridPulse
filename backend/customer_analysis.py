"""Unified orchestration for customer-specific GridPulse analysis."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from backend.diagnostics.quality import assess_data_quality
from backend.diagnostics.anomaly import detect_customer_anomalies
from backend.diagnostics.transformer import (
    analyze_transformer_health,
    TRANSFORMER_MEASUREMENT_FIELDS,
)
from backend.forecasting.eligibility import (
    validate_forecasting_eligibility,
)
from backend.forecasting.load import forecast_customer_load
from backend.forecasting.renewable import (
    forecast_customer_renewables,
)


def _has_field(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    field: str,
) -> bool:
    """Check whether a canonical field maps to an existing column."""

    column = detected_fields.get(field)

    return bool(
        column
        and column in dataframe.columns
    )


def _execute(
    function: Callable[..., dict[str, Any]],
    *args: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute one analysis without preventing other analyses."""

    try:
        result = function(*args, **kwargs)

        return {
            "status": result.get("status", "completed"),
            "result": result,
            "error": None,
        }

    except Exception as exc:
        return {
            "status": "error",
            "result": None,
            "error": (
                f"{type(exc).__name__}: {str(exc)}"
            ),
        }


def analyze_customer_dataset(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    horizon_profile: str = "short",
    min_observations: int = 60,
) -> dict[str, Any]:
    """
    Coordinate all compatible customer-specific GridPulse analyses.

    Analyses run independently. An unavailable or unsuccessful
    module does not prevent other compatible modules from running.

    The input DataFrame is not modified. No existing models,
    simulator data, or NESO datasets are accessed or modified.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise ValueError("dataframe must be a pandas DataFrame.")

    if not isinstance(detected_fields, dict):
        raise ValueError("detected_fields must be a dictionary.")

    if dataframe.empty:
        raise ValueError("The customer dataset is empty.")

    if min_observations < 2:
        raise ValueError("min_observations must be at least 2.")

    fields = dict(detected_fields)

    modules: dict[str, dict[str, Any]] = {}

    # -----------------------------------------------------
    # 1. DATA QUALITY
    # -----------------------------------------------------

    modules["data_quality"] = _execute(
        assess_data_quality,
        dataframe,
        detected_fields=fields,
    )

    # -----------------------------------------------------
    # 2. ELECTRICAL ANOMALY DETECTION
    # -----------------------------------------------------

    modules["anomaly_detection"] = _execute(
        detect_customer_anomalies,
        dataframe,
        detected_fields=fields,
    )

    # -----------------------------------------------------
    # 3. GENERAL FORECASTING ELIGIBILITY
    # -----------------------------------------------------

    modules["forecasting_eligibility"] = _execute(
        validate_forecasting_eligibility,
        dataframe,
        detected_fields=fields,
        min_observations=min_observations,
    )

    # -----------------------------------------------------
    # 4. CUSTOMER LOAD FORECASTING
    # -----------------------------------------------------

    if _has_field(dataframe, fields, "load_kw"):
        modules["load_forecasting"] = _execute(
            forecast_customer_load,
            dataframe,
            detected_fields=fields,
            horizon_profile=horizon_profile,
            min_observations=min_observations,
        )
    else:
        modules["load_forecasting"] = {
            "status": "skipped",
            "result": None,
            "error": None,
            "reason": (
                "No recognized load_kw measurement "
                "was found in the dataset."
            ),
        }

    # -----------------------------------------------------
    # 5. SOLAR AND WIND FORECASTING
    # -----------------------------------------------------

    has_solar = _has_field(
        dataframe,
        fields,
        "solar_kw",
    )

    has_wind = _has_field(
        dataframe,
        fields,
        "wind_kw",
    )

    if has_solar or has_wind:
        modules["renewable_forecasting"] = _execute(
            forecast_customer_renewables,
            dataframe,
            detected_fields=fields,
            horizon_profile=horizon_profile,
            min_observations=min_observations,
        )
    else:
        modules["renewable_forecasting"] = {
            "status": "skipped",
            "result": None,
            "error": None,
            "reason": (
                "Neither solar_kw nor wind_kw "
                "was detected."
            ),
        }

    # -----------------------------------------------------
    # 6. TRANSFORMER TELEMETRY ANALYSIS
    # -----------------------------------------------------

    has_transformer_id = _has_field(
        dataframe,
        fields,
        "transformer_id",
    )

    has_transformer_measurement = any(
        _has_field(dataframe, fields, field)
        for field in TRANSFORMER_MEASUREMENT_FIELDS
    )

    if has_transformer_id and has_transformer_measurement:
        modules["transformer_analysis"] = _execute(
            analyze_transformer_health,
            dataframe,
            detected_fields=fields,
        )
    else:
        if not has_transformer_id:
            reason = (
                "A recognized transformer identifier "
                "is required."
            )
        else:
            reason = (
                "No transformer-specific measurements "
                "were detected. Generic temperature "
                "measurements are not treated as "
                "oil or winding temperatures."
            )

        modules["transformer_analysis"] = {
            "status": "skipped",
            "result": None,
            "error": None,
            "reason": reason,
        }

    # -----------------------------------------------------
    # 7. EXECUTION SUMMARY
    # -----------------------------------------------------

    status_counts = {
        "completed": 0,
        "skipped": 0,
        "insufficient_data": 0,
        "invalid_data": 0,
        "error": 0,
    }

    for module in modules.values():
        status = module["status"]

        if status == "eligible":
            status_counts["completed"] += 1
        elif status in status_counts:
            status_counts[status] += 1
        elif status in (
            "invalid_timestamps",
            "duplicate_timestamps",
            "unordered_timestamps",
            "invalid_sampling_interval",
            "irregular_sampling",
        ):
            status_counts["invalid_data"] += 1
        elif status == "no_forecastable_fields":
            status_counts["insufficient_data"] += 1
        else:
            status_counts["error"] += 1

    return {
        "status": "completed",
        "message": (
            "Customer dataset analysis workflow completed. "
            "Individual module statuses indicate which "
            "analyses produced usable results."
        ),
        "dataset": {
            "row_count": int(len(dataframe)),
            "column_count": int(len(dataframe.columns)),
            "detected_fields": fields,
        },
        "execution_summary": status_counts,
        "modules": modules,
        "processing": {
            "storage": "in_memory",
            "permanently_saved": False,
            "neso_data_modified": False,
            "simulator_data_modified": False,
            "models_modified": False,
            "automatic_retraining": False,
        },
        "limitations": [
            "Statistical anomalies are not confirmed electrical faults.",
            "Forecasts are estimates, not guaranteed future measurements.",
            "Transformer analytics are preliminary telemetry indicators.",
            "No certified transformer health index is calculated.",
            "Analyses run only when their required data is available.",
        ],
    }
