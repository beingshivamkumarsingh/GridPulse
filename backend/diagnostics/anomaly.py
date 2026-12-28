
"""Customer-specific electrical anomaly detection.

This module performs configurable screening and statistical analysis.
It does not confirm electrical faults or use the simulator's trained models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


DEFAULT_ANOMALY_LIMITS = {
    "frequency_hz": {"min": 49.5, "max": 50.5},
    "voltage_v": {"min": 207.0, "max": 253.0},
    "current_a": {"min": 0.0, "max": 10000.0},
    "power_factor": {"min": 0.0, "max": 1.0},
    "thd_percent": {"min": 0.0, "max": 100.0},
    "temperature_c": {"min": -50.0, "max": 100.0},
}


def _validate_limits(
    limits: dict[str, dict[str, float]],
) -> None:
    """Validate configurable screening limits."""

    for field, bounds in limits.items():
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


def _numeric_series(
    dataframe: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Return finite numeric values while preserving row indices."""

    values = pd.to_numeric(
        dataframe[column],
        errors="coerce",
    )

    return values.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def detect_customer_anomalies(
    dataframe: pd.DataFrame,
    detected_fields: dict[str, str] | None = None,
    limits: dict[str, dict[str, float]] | None = None,
    statistical_detection: bool = True,
) -> dict[str, Any]:
    """
    Detect unusual electrical measurements in a customer dataset.

    Detection methods:
    - Configurable electrical screening limits.
    - Abrupt measurement changes.
    - Statistical IQR outlier detection.

    The function does not modify the supplied DataFrame.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            "Cannot detect anomalies in an empty dataset."
        )

    detected_fields = detected_fields or {}

    configured_limits = {
        **DEFAULT_ANOMALY_LIMITS,
        **(limits or {}),
    }

    _validate_limits(configured_limits)

    findings: list[dict[str, Any]] = []
    affected_rows: set[int] = set()

    def add_finding(
        code: str,
        method: str,
        severity: str,
        canonical_field: str,
        column: str,
        count: int,
        message: str,
        row_indices: list[int] | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        if count <= 0:
            return

        indices = row_indices or []

        findings.append({
            "code": code,
            "method": method,
            "severity": severity,
            "field": canonical_field,
            "column": column,
            "count": int(count),
            "message": message,
            "row_indices": indices[:100],
            "evidence": evidence or {},
        })

        affected_rows.update(indices)

    # Resolve only recognized, available measurement columns.
    for canonical_field, column in detected_fields.items():
        if column not in dataframe.columns:
            continue

        values = _numeric_series(dataframe, column)
        valid = values.notna()

        if not valid.any():
            continue

        # 1. Configurable electrical screening.
        field_limits = configured_limits.get(canonical_field)

        if field_limits:
            minimum = float(field_limits["min"])
            maximum = float(field_limits["max"])

            outside = valid & (
                (values < minimum)
                | (values > maximum)
            )

            positions = np.flatnonzero(
                outside.to_numpy()
            ).tolist()

            count = len(positions)

            if count:
                severity = (
                    "critical"
                    if canonical_field in {
                        "frequency_hz",
                        "voltage_v",
                    }
                    else "warning"
                )

                add_finding(
                    code="ELECTRICAL_RANGE_DEVIATION",
                    method="configured_limits",
                    severity=severity,
                    canonical_field=canonical_field,
                    column=column,
                    count=count,
                    message=(
                        f"{count} measurements fall outside "
                        f"the configured range "
                        f"[{minimum}, {maximum}]."
                    ),
                    row_indices=positions,
                    evidence={
                        "minimum": minimum,
                        "maximum": maximum,
                        "observed_minimum": float(
                            values[valid].min()
                        ),
                        "observed_maximum": float(
                            values[valid].max()
                        ),
                    },
                )

        # 2. Abrupt changes between consecutive observations.
        if canonical_field in {
            "frequency_hz",
            "voltage_v",
            "current_a",
            "load_kw",
            "solar_kw",
            "temperature_c",
        }:
            differences = values.diff().abs()
            valid_differences = differences.dropna()

            if len(valid_differences) >= 5:
                median = float(
                    valid_differences.median()
                )

                mad = float(
                    (
                        valid_differences - median
                    ).abs().median()
                )

                # Robust threshold based on median absolute deviation.
                robust_limit = (
                    median + (6.0 * 1.4826 * mad)
                )

                scale = max(
                    float(values[valid].abs().median()),
                    1.0,
                )

                # Require a change to exceed both the robust
                # threshold and a multiple of typical variation.
                jump_limit = max(
                    robust_limit,
                    median * 3.0,
                    scale * 0.001,
                )

                jumps = differences > jump_limit

                positions = np.flatnonzero(
                    jumps.fillna(False).to_numpy()
                ).tolist()

                if positions:
                    add_finding(
                        code="ABRUPT_MEASUREMENT_CHANGE",
                        method="robust_difference_screen",
                        severity="warning",
                        canonical_field=canonical_field,
                        column=column,
                        count=len(positions),
                        message=(
                            f"{len(positions)} unusually large "
                            "consecutive measurement changes detected."
                        ),
                        row_indices=positions,
                        evidence={
                            "absolute_change_limit": round(
                                float(jump_limit),
                                8,
                            ),
                            "median_absolute_change": round(
                                median,
                                8,
                            ),
                            "method": "median_absolute_deviation",
                        },
                    )

        # 3. Statistical univariate outlier detection.
        if statistical_detection:
            clean_values = values.dropna()

            if (
                len(clean_values) >= 8
                and clean_values.nunique() >= 3
            ):
                q1 = float(
                    clean_values.quantile(0.25)
                )

                q3 = float(
                    clean_values.quantile(0.75)
                )

                iqr = q3 - q1

                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr

                    outliers = (
                        (values < lower)
                        | (values > upper)
                    ).fillna(False)

                    positions = np.flatnonzero(
                        outliers.to_numpy()
                    ).tolist()

                    if positions:
                        add_finding(
                            code="STATISTICAL_MEASUREMENT_OUTLIER",
                            method="iqr",
                            severity="info",
                            canonical_field=canonical_field,
                            column=column,
                            count=len(positions),
                            message=(
                                f"{len(positions)} statistical "
                                "outliers detected. These are "
                                "unusual observations, not "
                                "confirmed electrical faults."
                            ),
                            row_indices=positions,
                            evidence={
                                "lower_bound": round(
                                    float(lower), 8
                                ),
                                "upper_bound": round(
                                    float(upper), 8
                                ),
                                "method": "IQR",
                            },
                        )

    severity_counts = {
        severity: sum(
            finding["severity"] == severity
            for finding in findings
        )
        for severity in (
            "critical",
            "warning",
            "info",
        )
    }

    affected_measurements = sorted({
        finding["field"]
        for finding in findings
    })

    return {
        "status": "completed",
        "row_count": len(dataframe),
        "detection_methods": [
            "configured_limits",
            "robust_difference_screen",
            *(
                ["iqr"]
                if statistical_detection
                else []
            ),
        ],
        "anomaly_count": sum(
            finding["count"]
            for finding in findings
        ),
        "affected_row_count": len(affected_rows),
        "affected_measurements": affected_measurements,
        "severity_counts": severity_counts,
        "findings": findings,
        "interpretation": (
            "Anomalies indicate unusual measurements or patterns. "
            "They are not confirmed electrical faults."
        ),
        "models_modified": False,
        "automatic_retraining": False,
    }
