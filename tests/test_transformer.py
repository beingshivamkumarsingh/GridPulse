
"""Tests for customer-specific transformer health analytics."""

import pandas as pd
import pytest

from backend.diagnostics.transformer import (
    analyze_transformer_health,
)


def make_dataset():
    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-12-28 10:00:00",
            periods=10,
            freq="5min",
        ),
        "transformer_id": [
            "T1", "T1", "T1", "T1", "T1",
            "T2", "T2", "T2", "T2", "T2",
        ],
        "rated_capacity_kva": [
            500, 500, 500, 500, 500,
            1000, 1000, 1000, 1000, 1000,
        ],
        "oil_temperature_c": [
            55, 56, 57, 58, 59,
            60, 61, 62, 63, 64,
        ],
        "winding_temperature_c": [
            65, 66, 67, 68, 69,
            70, 71, 72, 73, 74,
        ],
        "ambient_temperature_c": [
            25, 25, 26, 26, 27,
            28, 28, 29, 29, 30,
        ],
        "tap_position": [
            2, 2, 2, 3, 3,
            4, 4, 5, 5, 5,
        ],
    })


def field_mapping():
    return {
        "timestamp": "timestamp",
        "transformer_id": "transformer_id",
        "rated_capacity_kva": "rated_capacity_kva",
        "oil_temperature_c": "oil_temperature_c",
        "winding_temperature_c": "winding_temperature_c",
        "ambient_temperature_c": "ambient_temperature_c",
        "tap_position": "tap_position",
    }


def test_normal_dataset_analyzes_each_transformer_separately():
    result = analyze_transformer_health(
        make_dataset(),
        detected_fields=field_mapping(),
    )

    assert result["status"] == "completed"
    assert result["transformer_count"] == 2

    transformers = {
        item["transformer_id"]: item
        for item in result["transformers"]
    }

    assert transformers["T1"]["row_count"] == 5
    assert transformers["T2"]["row_count"] == 5


def test_temperature_statistics_are_reported():
    result = analyze_transformer_health(
        make_dataset(),
        detected_fields=field_mapping(),
    )

    transformer = result["transformers"][0]

    oil = transformer["measurements"]["oil_temperature_c"]

    assert oil["observation_count"] == 5
    assert oil["minimum"] == 55.0
    assert oil["maximum"] == 59.0
    assert oil["mean"] == 57.0
    assert oil["latest"] == 59.0


def test_temperature_rise_above_ambient_is_calculated():
    result = analyze_transformer_health(
        make_dataset(),
        detected_fields=field_mapping(),
    )

    transformer = result["transformers"][0]

    rise = transformer["temperature_rise"]

    assert rise["oil_above_ambient"]["latest"] == 32.0
    assert rise["winding_above_ambient"]["latest"] == 42.0


def test_tap_position_changes_are_summarized():
    result = analyze_transformer_health(
        make_dataset(),
        detected_fields=field_mapping(),
    )

    transformer = result["transformers"][0]

    assert transformer["tap_position"]["observation_count"] == 5
    assert transformer["tap_position"]["change_count"] == 1


def test_missing_temperature_values_are_handled():
    dataframe = make_dataset()
    dataframe.loc[0, "oil_temperature_c"] = None

    result = analyze_transformer_health(
        dataframe,
        detected_fields=field_mapping(),
    )

    oil = result["transformers"][0]["measurements"][
        "oil_temperature_c"
    ]

    assert oil["observation_count"] == 4
    assert oil["missing_count"] == 1


def test_transformer_without_id_is_not_aggregated():
    dataframe = make_dataset()
    fields = field_mapping()
    fields.pop("transformer_id")

    result = analyze_transformer_health(
        dataframe,
        detected_fields=fields,
    )

    assert result["status"] == "insufficient_data"
    assert result["transformer_count"] == 0


def test_transformers_with_missing_ids_are_excluded():
    dataframe = make_dataset()
    dataframe.loc[0, "transformer_id"] = None

    result = analyze_transformer_health(
        dataframe,
        detected_fields=field_mapping(),
    )

    assert result["transformer_count"] == 2
    assert result["unassigned_row_count"] == 1


def test_generic_temperature_is_not_used_as_oil_temperature():
    dataframe = pd.DataFrame({
        "transformer_id": ["T1"] * 5,
        "temperature_c": [50, 51, 52, 53, 54],
    })

    result = analyze_transformer_health(
        dataframe,
        detected_fields={
            "transformer_id": "transformer_id",
            "temperature_c": "temperature_c",
        },
    )

    assert result["status"] == "insufficient_data"
    assert result["transformer_count"] == 0


def test_custom_screening_limits_are_respected():
    result = analyze_transformer_health(
        make_dataset(),
        detected_fields=field_mapping(),
        screening_limits={
            "oil_temperature_c": {
                "min": 0,
                "max": 57,
            }
        },
    )

    transformer = result["transformers"][0]

    assert transformer["screening"]["oil_temperature_c"][
        "outside_limit_count"
    ] == 2


def test_invalid_screening_limits_are_rejected():
    with pytest.raises(ValueError):
        analyze_transformer_health(
            make_dataset(),
            detected_fields=field_mapping(),
            screening_limits={
                "oil_temperature_c": {
                    "min": 100,
                    "max": 50,
                }
            },
        )


def test_empty_dataframe_is_rejected():
    with pytest.raises(ValueError):
        analyze_transformer_health(
            pd.DataFrame(),
            detected_fields={},
        )


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError):
        analyze_transformer_health(
            [{"transformer_id": "T1"}],
            detected_fields={},
        )


def test_input_dataframe_is_not_modified():
    dataframe = make_dataset()
    original = dataframe.copy(deep=True)

    analyze_transformer_health(
        dataframe,
        detected_fields=field_mapping(),
    )

    pd.testing.assert_frame_equal(dataframe, original)


def test_results_include_interpretation_limitations():
    result = analyze_transformer_health(
        make_dataset(),
        detected_fields=field_mapping(),
    )

    assert result["models_modified"] is False
    assert result["automatic_retraining"] is False
    assert result["health_index_provided"] is False
    assert "not a certified" in result["interpretation"].lower()
