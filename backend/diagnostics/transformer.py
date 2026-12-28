
"""Customer-specific transformer health analytics.

Provides preliminary, measurement-based transformer monitoring.
It does not calculate a certified transformer health index,
confirm equipment faults, or modify existing ML models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


TEMPERATURE_FIELDS = (
    "oil_temperature_c",
    "winding_temperature_c",
    "ambient_temperature_c",
)

TRANSFORMER_MEASUREMENT_FIELDS = (
    *TEMPERATURE_FIELDS,
    "rated_capacity_kva",
    "tap_position",
)

DEFAULT_SCREENING_LIMITS: dict[str, dict[str, float]] = {}


def _validate_screening_limits(
    limits: dict[str, dict[str, float]],
) -> None:
    """Validate explicitly configured temperature screening limits."""

    for field, bounds in limits.items():
        if field not in TEMPERATURE_FIELDS:
            raise ValueError(
                f"Unsupported transformer screening field: {field}"
            )

        if not isinstance(bounds, dict):
            raise ValueError(
                f"Limits for {field} must be a dictionary."
            )

        if "min" not in bounds or "max" not in bounds:
            raise ValueError(
                f"Limits for {field} must contain min and max."
            )

        try:
            minimum = float(bounds["min"])
            maximum = float(bounds["max"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Limits for {field} must be numeric."
            ) from exc

        if not np.isfinite(minimum) or not np.isfinite(maximum):
            raise ValueError(
                f"Limits for {field} must be finite."
            )

        if minimum > maximum:
            raise ValueError(
                f"Minimum limit exceeds maximum for {field}."
            )


def _numeric_values(
    dataframe: pd.DataFrame,
    column: str | None,
) -> pd.Series | None:
    """Return finite numeric values without modifying the source."""

    if not column or column not in dataframe.columns:
        return None

    values = pd.to_numeric(
        dataframe[column],
        errors="coerce",
    )

    return values.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def _temperature_summary(
    dataframe: pd.DataFrame,
    column: str | None,
) -> dict[str, Any]:
    """Summarize a transformer temperature measurement."""

    values = _numeric_values(dataframe, column)

    if values is None:
        return {
            "available": False,
            "column": column,
            "observation_count": 0,
            "missing_count": len(dataframe),
            "minimum": None,
            "maximum": None,
            "mean": None,
            "latest": None,
        }

    valid = values.dropna()

    if valid.empty:
        return {
            "available": True,
            "column": column,
            "observation_count": 0,
            "missing_count": len(dataframe),
            "minimum": None,
            "maximum": None,
            "mean": None,
            "latest": None,
        }

    return {
        "available": True,
        "column": column,
        "observation_count": int(len(valid)),
        "missing_count": int(values.isna().sum()),
        "minimum": round(float(valid.min()), 4),
        "maximum": round(float(valid.max()), 4),
        "mean": round(float(valid.mean()), 4),
        "latest": round(float(valid.iloc[-1]), 4),
    }


def _temperature_rise(
    dataframe: pd.DataFrame,
    measured_column: str | None,
    ambient_column: str | None,
) -> dict[str, Any]:
    """Calculate paired measurement differences within one transformer."""

    measured = _numeric_values(
        dataframe,
        measured_column,
    )

    ambient = _numeric_values(
        dataframe,
        ambient_column,
    )

    if measured is None or ambient is None:
        return {
            "available": False,
            "paired_observation_count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "latest": None,
        }

    paired = pd.concat(
        [measured, ambient],
        axis=1,
    ).dropna()

    if paired.empty:
        return {
            "available": True,
            "paired_observation_count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "latest": None,
        }

    rise = paired.iloc[:, 0] - paired.iloc[:, 1]

    return {
        "available": True,
        "paired_observation_count": int(len(rise)),
        "minimum": round(float(rise.min()), 4),
        "maximum": round(float(rise.max()), 4),
        "mean": round(float(rise.mean()), 4),
        "latest": round(float(rise.iloc[-1]), 4),
    }


def _tap_position_summary(
    dataframe: pd.DataFrame,
    column: str | None,
) -> dict[str, Any]:
    """Summarize tap-position observations without interpreting faults."""

    if not column or column not in dataframe.columns:
        return {
            "available": False,
            "observation_count": 0,
            "change_count": 0,
            "distinct_positions": [],
            "latest": None,
        }

    values = dataframe[column]
    valid = values.dropna()

    if valid.empty:
        return {
            "available": True,
            "observation_count": 0,
            "change_count": 0,
            "distinct_positions": [],
            "latest": None,
        }

    changes = int(
        (valid != valid.shift()).iloc[1:].sum()
    )

    distinct = valid.astype(str).unique().tolist()

    return {
        "available": True,
        "observation_count": int(len(valid)),
        "change_count": changes,
        "distinct_positions": distinct[:50],
        "latest": str(valid.iloc[-1]),
    }


def _analyze_one_transformer(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    screening_limits: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Analyze measurements for one transformer."""

    measurements = {
        field: _temperature_summary(
            dataframe,
            detected_fields.get(field),
        )
        for field in TEMPERATURE_FIELDS
    }

    screening: dict[str, Any] = {}

    for field in TEMPERATURE_FIELDS:
        column = detected_fields.get(field)
        limits = screening_limits.get(field)

        if not limits:
            screening[field] = {
                "configured": False,
                "outside_limit_count": None,
                "minimum": None,
                "maximum": None,
            }
            continue

        values = _numeric_values(dataframe, column)

        if values is None:
            screening[field] = {
                "configured": True,
                "outside_limit_count": 0,
                "minimum": limits["min"],
                "maximum": limits["max"],
            }
            continue

        outside = (
            (values < limits["min"])
            | (values > limits["max"])
        )

        screening[field] = {
            "configured": True,
            "outside_limit_count": int(outside.sum()),
            "minimum": limits["min"],
            "maximum": limits["max"],
        }

    rise = {
        "oil_above_ambient": _temperature_rise(
            dataframe,
            detected_fields.get("oil_temperature_c"),
            detected_fields.get("ambient_temperature_c"),
        ),
        "winding_above_ambient": _temperature_rise(
            dataframe,
            detected_fields.get("winding_temperature_c"),
            detected_fields.get("ambient_temperature_c"),
        ),
    }

    capacity_column = detected_fields.get(
        "rated_capacity_kva"
    )

    capacity_values = _numeric_values(
        dataframe,
        capacity_column,
    )

    if capacity_values is None:
        capacity = {
            "available": False,
            "latest_kva": None,
            "distinct_values_kva": [],
        }
    else:
        valid_capacity = capacity_values.dropna()

        capacity = {
            "available": not valid_capacity.empty,
            "latest_kva": (
                round(float(valid_capacity.iloc[-1]), 4)
                if not valid_capacity.empty
                else None
            ),
            "distinct_values_kva": [
                round(float(value), 4)
                for value in valid_capacity.unique()[:20]
            ],
        }

    limitations = [
        "Results are preliminary measurement-based indicators.",
        "No certified transformer health index is calculated.",
        "Temperature thresholds require equipment-specific engineering configuration.",
        "Temperature measurements alone cannot establish insulation condition or remaining life.",
        "Tap-position changes are descriptive and are not confirmed faults.",
    ]

    return {
        "transformer_id": str(dataframe.attrs["transformer_id"]),
        "status": "completed",
        "row_count": int(len(dataframe)),
        "capacity": capacity,
        "measurements": measurements,
        "temperature_rise": rise,
        "tap_position": _tap_position_summary(
            dataframe,
            detected_fields.get("tap_position"),
        ),
        "screening": screening,
        "limitations": limitations,
    }


def analyze_transformer_health(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str] | None = None,
    screening_limits: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """
    Analyze transformer-specific customer telemetry.

    Each transformer is analyzed independently. Rows without a valid
    transformer identifier are excluded instead of being aggregated.

    No model is loaded, modified, or retrained.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            "Cannot analyze an empty dataset."
        )

    detected_fields = detected_fields or {}

    configured_limits = {
        **DEFAULT_SCREENING_LIMITS,
        **(screening_limits or {}),
    }

    _validate_screening_limits(configured_limits)

    transformer_column = detected_fields.get(
        "transformer_id"
    )

    if (
        not transformer_column
        or transformer_column not in dataframe.columns
    ):
        return {
            "status": "insufficient_data",
            "message": (
                "A valid transformer identifier column is required. "
                "Measurements will not be aggregated across unidentified "
                "transformers."
            ),
            "transformer_count": 0,
            "unassigned_row_count": len(dataframe),
            "transformers": [],
            "models_modified": False,
            "automatic_retraining": False,
            "health_index_provided": False,
            "interpretation": (
                "This is not a certified transformer health assessment."
            ),
        }

    # Require at least one transformer-specific measurement.
    # Generic temperature_c is deliberately excluded.
    available_transformer_measurements = [
        field
        for field in TRANSFORMER_MEASUREMENT_FIELDS
        if (
            detected_fields.get(field)
            and detected_fields[field] in dataframe.columns
        )
    ]

    if not available_transformer_measurements:
        return {
            "status": "insufficient_data",
            "message": (
                "No transformer-specific measurement columns "
                "were detected. Generic temperature measurements "
                "are not treated as oil or winding temperatures."
            ),
            "transformer_count": 0,
            "unassigned_row_count": len(dataframe),
            "transformers": [],
            "models_modified": False,
            "automatic_retraining": False,
            "health_index_provided": False,
            "interpretation": (
                "This is not a certified transformer health assessment."
            ),
        }

    identifiers = dataframe[transformer_column]

    valid_ids = (
        identifiers.notna()
        & identifiers.astype(str).str.strip().ne("")
    )

    assigned = dataframe.loc[valid_ids].copy()
    unassigned_count = int((~valid_ids).sum())

    transformers = []

    for transformer_id, group in assigned.groupby(
        transformer_column,
        sort=True,
    ):
        # Preserve original measurement order within each transformer.
        group = group.copy()
        group.attrs["transformer_id"] = transformer_id

        transformers.append(
            _analyze_one_transformer(
                group,
                detected_fields,
                configured_limits,
            )
        )

    status = (
        "completed"
        if transformers
        else "insufficient_data"
    )

    return {
        "status": status,
        "transformer_count": len(transformers),
        "unassigned_row_count": unassigned_count,
        "transformers": transformers,
        "models_modified": False,
        "automatic_retraining": False,
        "health_index_provided": False,
        "interpretation": (
            "This is not a certified transformer health assessment. "
            "Results are preliminary transformer telemetry indicators, "
            "not confirmed faults. Equipment-specific engineering limits "
            "and validated operating context are required for interpretation."
        ),
    }
