
"""Customer dataset quality assessment and electrical validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# Configurable screening thresholds, not electrical protection settings.
DEFAULT_THRESHOLDS = {
    "frequency_hz": {"min": 45.0, "max": 55.0},
    "voltage_v": {"min": 0.0, "max": 1000.0},
    "current_a": {"min": 0.0, "max": 10000.0},
    "power_factor": {"min": -1.0, "max": 1.0},
    "thd_percent": {"min": 0.0, "max": 100.0},
    "temperature_c": {"min": -50.0, "max": 250.0},
}


def _issue(
    code: str,
    severity: str,
    message: str,
    column: str | None = None,
    count: int = 0,
) -> dict[str, Any]:
    """Create a standardized diagnostic issue."""
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "column": column,
        "count": int(count),
    }


def assess_data_quality(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str] | None = None,
    thresholds: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """
    Assess customer dataset quality without modifying the input.

    Checks:
    - Missing values.
    - Duplicate records.
    - Timestamp validity, duplication, and ordering.
    - Electrical measurement ranges.
    - Non-numeric and non-finite measurements.
    - Statistical outliers using the IQR method.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("Cannot assess an empty dataset")

    detected_fields = detected_fields or {}

    configured_thresholds = {
        **DEFAULT_THRESHOLDS,
        **(thresholds or {}),
    }

    issues: list[dict[str, Any]] = []
    row_count = len(dataframe)

    # 1. Missing value assessment
    missing_by_column = dataframe.isna().sum()

    for column, count in missing_by_column.items():
        if count:
            issues.append(
                _issue(
                    "MISSING_VALUES",
                    "warning",
                    f"{count} missing values detected.",
                    str(column),
                    count,
                )
            )

    total_missing = int(missing_by_column.sum())
    total_cells = row_count * len(dataframe.columns)

    quality_score = round(
        100 * (1 - total_missing / max(total_cells, 1)),
        2,
    )

    # 2. Duplicate record assessment
    duplicate_count = int(dataframe.duplicated().sum())

    if duplicate_count:
        issues.append(
            _issue(
                "DUPLICATE_ROWS",
                "warning",
                f"{duplicate_count} duplicate records detected.",
                count=duplicate_count,
            )
        )

    # 3. Timestamp assessment
    timestamp_column = detected_fields.get("timestamp")

    if timestamp_column and timestamp_column in dataframe.columns:
        timestamps = pd.to_datetime(
            dataframe[timestamp_column],
            errors="coerce",
            utc=True,
            format="mixed",
        )

        invalid_count = int(timestamps.isna().sum())

        if invalid_count:
            issues.append(
                _issue(
                    "INVALID_TIMESTAMPS",
                    "warning",
                    f"{invalid_count} timestamps could not be parsed.",
                    timestamp_column,
                    invalid_count,
                )
            )

        valid_timestamps = timestamps.dropna()

        duplicate_timestamps = int(
            valid_timestamps.duplicated().sum()
        )

        if duplicate_timestamps:
            issues.append(
                _issue(
                    "DUPLICATE_TIMESTAMPS",
                    "warning",
                    f"{duplicate_timestamps} duplicate timestamps detected.",
                    timestamp_column,
                    duplicate_timestamps,
                )
            )

        if len(valid_timestamps) > 1:
            out_of_order = int(
                (
                    valid_timestamps.diff().dropna()
                    < pd.Timedelta(0)
                ).sum()
            )

            if out_of_order:
                issues.append(
                    _issue(
                        "OUT_OF_ORDER_TIMESTAMPS",
                        "warning",
                        (
                            f"{out_of_order} timestamp transitions "
                            "are out of order."
                        ),
                        timestamp_column,
                        out_of_order,
                    )
                )

    # 4. Electrical measurement range validation
    range_checks: dict[str, Any] = {}

    for canonical_name, column in detected_fields.items():
        if column not in dataframe.columns:
            continue

        limits = configured_thresholds.get(canonical_name)

        if not limits:
            continue

        if "min" not in limits or "max" not in limits:
            raise ValueError(
                f"Threshold for {canonical_name} must contain min and max."
            )

        minimum = float(limits["min"])
        maximum = float(limits["max"])

        if not np.isfinite(minimum) or not np.isfinite(maximum):
            raise ValueError(
                f"Thresholds for {canonical_name} must be finite."
            )

        if minimum > maximum:
            raise ValueError(
                f"Minimum threshold exceeds maximum for {canonical_name}."
            )

        numeric = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        finite = numeric.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        invalid_numeric = int(
            (numeric.notna() & finite.isna()).sum()
        )

        non_numeric = int(
            (dataframe[column].notna() & numeric.isna()).sum()
        )

        if non_numeric:
            issues.append(
                _issue(
                    "NON_NUMERIC_MEASUREMENTS",
                    "warning",
                    f"{non_numeric} non-numeric measurements detected.",
                    column,
                    non_numeric,
                )
            )

        if invalid_numeric:
            issues.append(
                _issue(
                    "NON_FINITE_MEASUREMENTS",
                    "warning",
                    f"{invalid_numeric} infinite measurements detected.",
                    column,
                    invalid_numeric,
                )
            )

        outside = finite.notna() & (
            (finite < minimum) | (finite > maximum)
        )

        outside_count = int(outside.sum())

        range_checks[canonical_name] = {
            "column": column,
            "minimum": minimum,
            "maximum": maximum,
            "outside_range_count": outside_count,
        }

        if outside_count:
            issues.append(
                _issue(
                    "OUT_OF_RANGE_MEASUREMENTS",
                    "warning",
                    (
                        f"{outside_count} values fall outside "
                        f"the configured range "
                        f"[{minimum}, {maximum}]."
                    ),
                    column,
                    outside_count,
                )
            )

    # 5. Statistical outlier detection using IQR
    outlier_summary: dict[str, Any] = {}

    numeric_columns = dataframe.select_dtypes(
        include=[np.number]
    ).columns

    for column in numeric_columns:
        values = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        values = (
            values.replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        if len(values) < 5 or values.nunique() < 2:
            continue

        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        outlier_count = int(outliers.sum())

        outlier_summary[str(column)] = {
            "outlier_count": outlier_count,
            "lower_bound": round(lower_bound, 6),
            "upper_bound": round(upper_bound, 6),
            "method": "IQR",
        }

        if outlier_count:
            issues.append(
                _issue(
                    "STATISTICAL_OUTLIERS",
                    "info",
                    (
                        f"{outlier_count} statistical outliers "
                        "detected using the IQR method. "
                        "These are not confirmed electrical faults."
                    ),
                    str(column),
                    outlier_count,
                )
            )

    # 6. Diagnostic severity summary
    severity_counts = {
        level: sum(
            issue["severity"] == level
            for issue in issues
        )
        for level in ("critical", "warning", "info")
    }

    return {
        "status": "completed",
        "row_count": row_count,
        "column_count": len(dataframe.columns),
        "quality_score": quality_score,
        "missing_values": {
            str(column): int(count)
            for column, count in missing_by_column.items()
        },
        "duplicate_rows": duplicate_count,
        "range_checks": range_checks,
        "statistical_outliers": outlier_summary,
        "severity_counts": severity_counts,
        "issue_count": len(issues),
        "issues": issues,
        "thresholds_are_configurable_screening_limits": True,
    }
