
import pandas as pd
import pytest

from backend.diagnostics.quality import assess_data_quality


@pytest.fixture
def normal_dataset():
    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-12-28 10:00:00",
            periods=10,
            freq="5s",
        ),
        "frequency_hz": [
            50.00, 50.01, 49.99, 50.02, 49.98,
            50.01, 50.00, 49.99, 50.02, 49.98,
        ],
        "voltage_v": [
            230.0, 230.2, 229.8, 230.1, 229.9,
            230.0, 230.1, 229.9, 230.2, 229.8,
        ],
        "current_a": [
            12.0, 12.1, 11.9, 12.2, 11.8,
            12.0, 12.1, 11.9, 12.2, 11.8,
        ],
        "power_factor": [
            0.98, 0.97, 0.99, 0.98, 0.97,
            0.98, 0.99, 0.98, 0.97, 0.98,
        ],
    })


@pytest.fixture
def detected_fields():
    return {
        "timestamp": "timestamp",
        "frequency_hz": "frequency_hz",
        "voltage_v": "voltage_v",
        "current_a": "current_a",
        "power_factor": "power_factor",
    }


def test_normal_dataset_has_no_quality_issues(
    normal_dataset,
    detected_fields,
):
    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert result["status"] == "completed"
    assert result["row_count"] == 10
    assert result["quality_score"] == 100
    assert result["issue_count"] == 0


def test_detects_missing_values(
    normal_dataset,
    detected_fields,
):
    normal_dataset.loc[0, "voltage_v"] = None

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert result["missing_values"]["voltage_v"] == 1
    assert any(
        issue["code"] == "MISSING_VALUES"
        for issue in result["issues"]
    )


def test_detects_duplicate_rows(
    normal_dataset,
    detected_fields,
):
    normal_dataset.loc[9] = normal_dataset.loc[8]

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert result["duplicate_rows"] == 1


def test_detects_duplicate_timestamps(
    normal_dataset,
    detected_fields,
):
    normal_dataset.loc[9, "timestamp"] = (
        normal_dataset.loc[8, "timestamp"]
    )

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert any(
        issue["code"] == "DUPLICATE_TIMESTAMPS"
        for issue in result["issues"]
    )


def test_detects_invalid_timestamps(
    normal_dataset,
    detected_fields,
):
    normal_dataset["timestamp"] = normal_dataset[
        "timestamp"
    ].astype(str)

    normal_dataset.loc[0, "timestamp"] = "not-a-date"

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert any(
        issue["code"] == "INVALID_TIMESTAMPS"
        for issue in result["issues"]
    )


def test_detects_out_of_order_timestamps(
    normal_dataset,
    detected_fields,
):
    normal_dataset.loc[9, "timestamp"] = (
        normal_dataset.loc[0, "timestamp"]
    )

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert any(
        issue["code"] == "OUT_OF_ORDER_TIMESTAMPS"
        for issue in result["issues"]
    )


def test_detects_frequency_outside_configured_range(
    normal_dataset,
    detected_fields,
):
    normal_dataset.loc[0, "frequency_hz"] = 60.0

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert any(
        issue["code"] == "OUT_OF_RANGE_MEASUREMENTS"
        and issue["column"] == "frequency_hz"
        for issue in result["issues"]
    )


def test_detects_invalid_power_factor(
    normal_dataset,
    detected_fields,
):
    normal_dataset.loc[0, "power_factor"] = 1.5

    result = assess_data_quality(
        normal_dataset,
        detected_fields,
    )

    assert result["range_checks"]["power_factor"][
        "outside_range_count"
    ] == 1


def test_detects_statistical_outliers(normal_dataset):
    normal_dataset["load_kw"] = [
        80, 81, 82, 83, 84,
        85, 86, 87, 88, 300,
    ]

    result = assess_data_quality(normal_dataset)

    assert result["statistical_outliers"]["load_kw"][
        "outlier_count"
    ] >= 1


def test_rejects_empty_dataset():
    with pytest.raises(ValueError):
        assess_data_quality(pd.DataFrame())


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        assess_data_quality([1, 2, 3])


def test_does_not_modify_input_dataframe(
    normal_dataset,
    detected_fields,
):
    original = normal_dataset.copy(deep=True)

    assess_data_quality(normal_dataset, detected_fields)

    pd.testing.assert_frame_equal(normal_dataset, original)


def test_supports_custom_thresholds(normal_dataset):
    result = assess_data_quality(
        normal_dataset,
        {"frequency_hz": "frequency_hz"},
        thresholds={
            "frequency_hz": {
                "min": 49.995,
                "max": 50.005,
            }
        },
    )

    assert result["range_checks"]["frequency_hz"][
        "outside_range_count"
    ] > 0
