
"""Tests for customer-specific electrical anomaly detection."""

import pandas as pd
import pytest

from backend.diagnostics.anomaly import (
    DEFAULT_ANOMALY_LIMITS,
    detect_customer_anomalies,
)


def make_dataset():
    return pd.DataFrame({
        "frequency": [
            50.01, 50.02, 49.99, 50.00, 50.01,
            50.02, 49.98, 50.00, 50.01, 50.02,
        ],
        "voltage": [
            230, 231, 229, 230, 231,
            230, 229, 231, 230, 232,
        ],
        "current": [
            10, 11, 10, 12, 11,
            10, 9, 11, 10, 12,
        ],
        "timestamp": pd.date_range(
            "2026-12-28",
            periods=10,
            freq="5s",
        ),
    })


def field_mapping():
    return {
        "frequency_hz": "frequency",
        "voltage_v": "voltage",
        "current_a": "current",
    }


def test_normal_dataset_completes_without_findings():
    dataframe = make_dataset()

    result = detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
    )

    assert result["status"] == "completed"
    assert result["row_count"] == 10
    assert result["anomaly_count"] == 0
    assert result["affected_row_count"] == 0
    assert result["findings"] == []
    assert result["models_modified"] is False
    assert result["automatic_retraining"] is False


def test_frequency_outside_configured_limits_is_detected():
    dataframe = make_dataset()
    dataframe.loc[3, "frequency"] = 48.0

    result = detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
    )

    findings = [
        finding
        for finding in result["findings"]
        if finding["code"] == "ELECTRICAL_RANGE_DEVIATION"
        and finding["field"] == "frequency_hz"
    ]

    assert len(findings) == 1
    assert findings[0]["count"] == 1
    assert findings[0]["severity"] == "critical"
    assert 3 in findings[0]["row_indices"]


def test_voltage_outside_configured_limits_is_detected():
    dataframe = make_dataset()
    dataframe.loc[5, "voltage"] = 270.0

    result = detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
    )

    assert any(
        finding["field"] == "voltage_v"
        and finding["code"] == "ELECTRICAL_RANGE_DEVIATION"
        for finding in result["findings"]
    )


def test_custom_limits_are_respected():
    dataframe = make_dataset()

    result = detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
        limits={
            "frequency_hz": {
                "min": 49.99,
                "max": 50.01,
            }
        },
        statistical_detection=False,
    )

    assert any(
        finding["field"] == "frequency_hz"
        and finding["code"] == "ELECTRICAL_RANGE_DEVIATION"
        for finding in result["findings"]
    )


def test_abrupt_measurement_change_is_detected():
    dataframe = pd.DataFrame({
        "frequency": [
            50.00, 50.01, 50.00, 50.01, 50.00,
            50.01, 50.00, 50.01, 50.00, 51.50,
        ]
    })

    result = detect_customer_anomalies(
        dataframe,
        detected_fields={
            "frequency_hz": "frequency",
        },
        statistical_detection=False,
    )

    assert any(
        finding["code"] == "ABRUPT_MEASUREMENT_CHANGE"
        and finding["field"] == "frequency_hz"
        for finding in result["findings"]
    )


def test_iqr_outlier_is_detected():
    dataframe = pd.DataFrame({
        "temperature": [
            30, 31, 32, 30, 31,
            32, 30, 31, 32, 100,
        ]
    })

    result = detect_customer_anomalies(
        dataframe,
        detected_fields={
            "temperature_c": "temperature",
        },
        statistical_detection=True,
    )

    assert any(
        finding["code"] == "STATISTICAL_MEASUREMENT_OUTLIER"
        and finding["field"] == "temperature_c"
        for finding in result["findings"]
    )


def test_missing_values_do_not_crash_detection():
    dataframe = make_dataset()
    dataframe.loc[2, "frequency"] = None

    result = detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
    )

    assert result["status"] == "completed"


def test_missing_detected_column_is_skipped():
    dataframe = make_dataset()

    result = detect_customer_anomalies(
        dataframe,
        detected_fields={
            "frequency_hz": "missing_frequency_column",
        },
    )

    assert result["status"] == "completed"
    assert result["findings"] == []


def test_input_dataframe_is_not_modified():
    dataframe = make_dataset()
    original = dataframe.copy(deep=True)

    detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
    )

    pd.testing.assert_frame_equal(dataframe, original)


def test_empty_dataframe_is_rejected():
    with pytest.raises(ValueError):
        detect_customer_anomalies(
            pd.DataFrame(),
            detected_fields={},
        )


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError):
        detect_customer_anomalies(
            [{"frequency": 50.0}],
            detected_fields={},
        )


def test_invalid_limits_are_rejected():
    dataframe = make_dataset()

    with pytest.raises(ValueError):
        detect_customer_anomalies(
            dataframe,
            detected_fields=field_mapping(),
            limits={
                "frequency_hz": {
                    "min": 51.0,
                    "max": 49.0,
                }
            },
        )


def test_non_finite_limits_are_rejected():
    dataframe = make_dataset()

    with pytest.raises(ValueError):
        detect_customer_anomalies(
            dataframe,
            detected_fields=field_mapping(),
            limits={
                "frequency_hz": {
                    "min": float("-inf"),
                    "max": 50.5,
                }
            },
        )


def test_statistical_detection_can_be_disabled():
    dataframe = make_dataset()

    result = detect_customer_anomalies(
        dataframe,
        detected_fields=field_mapping(),
        statistical_detection=False,
    )

    assert "iqr" not in result["detection_methods"]


def test_default_limits_are_available():
    assert "frequency_hz" in DEFAULT_ANOMALY_LIMITS
    assert "voltage_v" in DEFAULT_ANOMALY_LIMITS
    assert "current_a" in DEFAULT_ANOMALY_LIMITS


def test_result_includes_interpretation_warning():
    result = detect_customer_anomalies(
        make_dataset(),
        detected_fields=field_mapping(),
    )

    assert "not confirmed electrical faults" in (
        result["interpretation"]
    )
