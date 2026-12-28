"""Eligibility checks for customer-specific time-series forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


FORECASTABLE_FIELDS = {
    "frequency_hz",
    "voltage_v",
    "current_a",
    "load_kw",
    "solar_kw",
    "wind_kw",
    "power_kw",
    "reactive_power_kvar",
    "temperature_c",
    "thd_percent",
    "power_factor",
}


def validate_forecasting_eligibility(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str],
    min_observations: int = 60,
    max_missing_fraction: float = 0.10,
    interval_tolerance_fraction: float = 0.01,
) -> dict[str, Any]:
    """
    Validate whether customer measurements are suitable for forecasting.

    The function does not modify the input dataframe, train models,
    or access simulator/NESO data.
    """

    if min_observations < 2:
        raise ValueError("min_observations must be at least 2.")

    if not 0 <= max_missing_fraction < 1:
        raise ValueError(
            "max_missing_fraction must be between 0 and 1."
        )

    if not 0 <= interval_tolerance_fraction < 1:
        raise ValueError(
            "interval_tolerance_fraction must be between 0 and 1."
        )

    if dataframe.empty:
        return {
            "status": "insufficient_data",
            "eligible": False,
            "reason": "The dataset contains no observations.",
            "row_count": 0,
            "sampling_interval_seconds": None,
            "timestamp_column": None,
            "fields": {},
        }

    timestamp_column = detected_fields.get("timestamp")

    if not timestamp_column or timestamp_column not in dataframe.columns:
        return {
            "status": "invalid_data",
            "eligible": False,
            "reason": "A recognized timestamp column is required.",
            "row_count": len(dataframe),
            "sampling_interval_seconds": None,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    timestamps = pd.to_datetime(
        dataframe[timestamp_column],
        errors="coerce",
        utc=True,
    )

    invalid_count = int(timestamps.isna().sum())

    if invalid_count:
        return {
            "status": "invalid_timestamps",
            "eligible": False,
            "reason": (
                f"{invalid_count} timestamp values could not be parsed."
            ),
            "row_count": len(dataframe),
            "invalid_timestamp_count": invalid_count,
            "sampling_interval_seconds": None,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    if timestamps.duplicated().any():
        duplicate_count = int(timestamps.duplicated().sum())

        return {
            "status": "duplicate_timestamps",
            "eligible": False,
            "reason": (
                f"Found {duplicate_count} duplicate timestamp values."
            ),
            "row_count": len(dataframe),
            "sampling_interval_seconds": None,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    if not timestamps.is_monotonic_increasing:
        return {
            "status": "unordered_timestamps",
            "eligible": False,
            "reason": (
                "Timestamps must be in ascending order. "
                "The validator does not reorder customer data."
            ),
            "row_count": len(dataframe),
            "sampling_interval_seconds": None,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    intervals = timestamps.diff().dropna()
    interval_seconds = intervals.dt.total_seconds()

    if interval_seconds.empty:
        return {
            "status": "insufficient_data",
            "eligible": False,
            "reason": "At least two timestamped observations are required.",
            "row_count": len(dataframe),
            "sampling_interval_seconds": None,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    median_interval = float(interval_seconds.median())

    if not np.isfinite(median_interval) or median_interval <= 0:
        return {
            "status": "invalid_sampling_interval",
            "eligible": False,
            "reason": "Could not determine a valid sampling interval.",
            "row_count": len(dataframe),
            "sampling_interval_seconds": None,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    tolerance_seconds = max(
        median_interval * interval_tolerance_fraction,
        0.001,
    )

    irregular_count = int(
        (
            (interval_seconds - median_interval).abs()
            > tolerance_seconds
        ).sum()
    )

    if irregular_count:
        return {
            "status": "irregular_sampling",
            "eligible": False,
            "reason": (
                f"Found {irregular_count} intervals outside the "
                "allowed sampling tolerance."
            ),
            "row_count": len(dataframe),
            "sampling_interval_seconds": median_interval,
            "irregular_interval_count": irregular_count,
            "timestamp_column": timestamp_column,
            "fields": {},
        }

    field_results: dict[str, dict[str, Any]] = {}

    for canonical_name, column_name in detected_fields.items():
        if canonical_name not in FORECASTABLE_FIELDS:
            continue

        if column_name not in dataframe.columns:
            continue

        numeric_values = pd.to_numeric(
            dataframe[column_name],
            errors="coerce",
        )

        numeric_values = numeric_values.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        valid_count = int(numeric_values.notna().sum())
        missing_count = len(dataframe) - valid_count
        missing_fraction = missing_count / len(dataframe)

        eligible = (
            valid_count >= min_observations
            and missing_fraction <= max_missing_fraction
        )

        reasons = []

        if valid_count < min_observations:
            reasons.append(
                f"Requires at least {min_observations} valid observations."
            )

        if missing_fraction > max_missing_fraction:
            reasons.append(
                f"Missing or invalid measurements exceed "
                f"{max_missing_fraction:.0%}."
            )

        field_results[canonical_name] = {
            "column": column_name,
            "eligible": eligible,
            "valid_observations": valid_count,
            "missing_observations": missing_count,
            "missing_fraction": round(missing_fraction, 4),
            "reasons": reasons,
        }

    eligible_fields = [
        name
        for name, result in field_results.items()
        if result["eligible"]
    ]

    if not field_results:
        status = "no_forecastable_fields"
        reason = "No recognized numeric forecasting fields were found."
    elif not eligible_fields:
        status = "insufficient_data"
        reason = (
            "No measurement field meets the minimum history "
            "and missing-data requirements."
        )
    else:
        status = "eligible"
        reason = None

    return {
        "status": status,
        "eligible": bool(eligible_fields),
        "reason": reason,
        "row_count": len(dataframe),
        "timestamp_column": timestamp_column,
        "sampling_interval_seconds": median_interval,
        "irregular_interval_count": 0,
        "minimum_observations": min_observations,
        "maximum_missing_fraction": max_missing_fraction,
        "eligible_fields": eligible_fields,
        "fields": field_results,
    }
