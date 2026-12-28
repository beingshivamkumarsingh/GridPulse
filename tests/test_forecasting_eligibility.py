"""Tests for customer forecasting eligibility validation."""

import numpy as np
import pandas as pd
import pytest

from backend.forecasting.eligibility import (
    validate_forecasting_eligibility,
)


def make_dataset(rows=60):
    timestamps = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq="min",
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "frequency_hz": 50 + np.sin(np.arange(rows) / 10) * 0.05,
        "load_kw": 100 + np.arange(rows) * 0.5,
    })


FIELDS = {
    "timestamp": "timestamp",
    "frequency_hz": "frequency_hz",
    "load_kw": "load_kw",
}


def test_valid_dataset_is_eligible():
    result = validate_forecasting_eligibility(
        make_dataset(),
        FIELDS,
    )

    assert result["status"] == "eligible"
    assert result["eligible"] is True
    assert result["sampling_interval_seconds"] == 60.0
    assert set(result["eligible_fields"]) == {
        "frequency_hz",
        "load_kw",
    }


def test_duplicate_timestamps_are_rejected():
    dataframe = make_dataset()
    dataframe.loc[10, "timestamp"] = dataframe.loc[9, "timestamp"]

    result = validate_forecasting_eligibility(dataframe, FIELDS)

    assert result["status"] == "duplicate_timestamps"
    assert result["eligible"] is False


def test_unordered_timestamps_are_rejected():
    dataframe = make_dataset()
    dataframe.loc[10, "timestamp"], dataframe.loc[11, "timestamp"] = (
        dataframe.loc[11, "timestamp"],
        dataframe.loc[10, "timestamp"],
    )

    result = validate_forecasting_eligibility(dataframe, FIELDS)

    assert result["status"] == "unordered_timestamps"
    assert result["eligible"] is False


def test_irregular_sampling_is_rejected():
    dataframe = make_dataset()
    dataframe.loc[30:, "timestamp"] += pd.Timedelta(minutes=5)

    result = validate_forecasting_eligibility(dataframe, FIELDS)

    assert result["status"] == "irregular_sampling"
    assert result["eligible"] is False
    assert result["irregular_interval_count"] > 0


def test_invalid_timestamp_is_rejected():
    dataframe = make_dataset()
    dataframe["timestamp"] = dataframe["timestamp"].astype(object)
    dataframe.loc[5, "timestamp"] = "not-a-timestamp"

    result = validate_forecasting_eligibility(dataframe, FIELDS)

    assert result["status"] == "invalid_timestamps"
    assert result["eligible"] is False


def test_insufficient_history_is_rejected():
    result = validate_forecasting_eligibility(
        make_dataset(rows=30),
        FIELDS,
    )

    assert result["status"] == "insufficient_data"
    assert result["eligible"] is False


def test_fields_are_evaluated_independently():
    dataframe = make_dataset()
    dataframe.loc[:19, "frequency_hz"] = np.nan

    result = validate_forecasting_eligibility(dataframe, FIELDS)

    assert result["status"] == "eligible"
    assert "load_kw" in result["eligible_fields"]
    assert "frequency_hz" not in result["eligible_fields"]
    assert result["fields"]["frequency_hz"]["missing_observations"] == 20


def test_missing_measurements_above_limit_are_rejected():
    dataframe = make_dataset()
    dataframe.loc[:10, "frequency_hz"] = np.nan

    result = validate_forecasting_eligibility(dataframe, FIELDS)

    assert result["fields"]["frequency_hz"]["eligible"] is False
    assert "load_kw" in result["eligible_fields"]


def test_missing_timestamp_column_is_rejected():
    result = validate_forecasting_eligibility(
        make_dataset(),
        {"frequency_hz": "frequency_hz"},
    )

    assert result["status"] == "invalid_data"
    assert result["eligible"] is False


def test_input_dataframe_is_not_modified():
    dataframe = make_dataset()
    original = dataframe.copy(deep=True)

    validate_forecasting_eligibility(dataframe, FIELDS)

    pd.testing.assert_frame_equal(dataframe, original)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        validate_forecasting_eligibility(
            make_dataset(),
            FIELDS,
            min_observations=1,
        )
