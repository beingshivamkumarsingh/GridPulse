
"""Tests for dedicated customer-specific load forecasting."""

import numpy as np
import pandas as pd
import pytest

from backend.forecasting.load import (
    HORIZON_PROFILES,
    forecast_customer_load,
)


FIELDS = {
    "timestamp": "timestamp",
    "load_kw": "load_kw",
}


def make_dataset(rows=300, interval="min"):
    timestamps = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq=interval,
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "load_kw": 100.0 + np.arange(rows) * 0.25,
    })


@pytest.mark.parametrize(
    ("profile", "expected_steps"),
    [
        ("short", 5),
        ("medium", 15),
        ("long", 30),
    ],
)
def test_load_forecast_supports_horizon_profiles(
    profile,
    expected_steps,
):
    result = forecast_customer_load(
        make_dataset(),
        FIELDS,
        horizon_profile=profile,
    )

    assert result["status"] == "completed"
    assert result["target"] == "load_kw"
    assert result["horizon"]["profile"] == profile
    assert result["horizon"]["steps"] == expected_steps
    assert len(result["forecasts"]) == expected_steps


def test_load_forecast_duration_uses_sampling_interval():
    result = forecast_customer_load(
        make_dataset(interval="5min"),
        FIELDS,
        horizon_profile="short",
    )

    assert result["status"] == "completed"
    assert result["horizon"]["sampling_interval_seconds"] == 300.0
    assert result["horizon"]["duration_seconds"] == 1500.0


def test_load_forecast_includes_peak_load_summary():
    result = forecast_customer_load(
        make_dataset(),
        FIELDS,
        horizon_profile="short",
    )

    assert result["status"] == "completed"

    peak = result["peak_load"]

    assert peak["available"] is True
    assert peak["predicted_peak_load_kw"] == max(
        item["predicted_value"]
        for item in result["forecasts"]
    )
    assert peak["timestamp"] is not None
    assert peak["forecast_step"] in range(1, 6)


def test_load_forecast_returns_lead_wise_metrics():
    result = forecast_customer_load(
        make_dataset(),
        FIELDS,
        horizon_profile="short",
    )

    assert result["status"] == "completed"

    metrics = result["lead_metrics"]

    assert "persistence" in metrics
    assert "trend_adjusted" in metrics

    for method in metrics:
        assert len(metrics[method]) == 5

        for lead in metrics[method]:
            assert lead["mae"] >= 0
            assert lead["rmse"] >= 0
            assert lead["validation_samples"] > 0


def test_load_forecast_returns_overall_baseline_metrics():
    result = forecast_customer_load(
        make_dataset(),
        FIELDS,
    )

    metrics = result["validation_metrics"]

    assert "persistence" in metrics
    assert "trend_adjusted" in metrics

    assert metrics["persistence"]["mae"] >= 0
    assert metrics["trend_adjusted"]["mae"] >= 0


def test_missing_load_field_is_rejected():
    dataframe = make_dataset()

    result = forecast_customer_load(
        dataframe,
        {"timestamp": "timestamp"},
    )

    assert result["status"] == "missing_load_field"
    assert result["forecast"] is None


def test_incomplete_load_series_is_rejected():
    dataframe = make_dataset()
    dataframe.loc[10, "load_kw"] = np.nan

    result = forecast_customer_load(
        dataframe,
        FIELDS,
    )

    assert result["status"] == "incomplete_load_series"
    assert result["forecast"] is None


def test_negative_load_values_are_rejected():
    dataframe = make_dataset()
    dataframe.loc[10, "load_kw"] = -5.0

    result = forecast_customer_load(
        dataframe,
        FIELDS,
    )

    assert result["status"] == "invalid_load_values"
    assert result["forecast"] is None


def test_insufficient_load_history_is_rejected():
    result = forecast_customer_load(
        make_dataset(rows=30),
        FIELDS,
    )

    assert result["status"] == "insufficient_data"
    assert result["forecast"] is None


def test_invalid_horizon_profile_is_rejected():
    with pytest.raises(ValueError):
        forecast_customer_load(
            make_dataset(),
            FIELDS,
            horizon_profile="weekly",
        )


def test_models_are_never_modified():
    result = forecast_customer_load(
        make_dataset(),
        FIELDS,
    )

    assert result["models_modified"] is False
    assert result["automatic_retraining"] is False


def test_input_dataframe_is_not_modified():
    dataframe = make_dataset()
    original = dataframe.copy(deep=True)

    forecast_customer_load(
        dataframe,
        FIELDS,
    )

    pd.testing.assert_frame_equal(dataframe, original)


def test_horizon_profiles_are_defined():
    assert set(HORIZON_PROFILES) == {
        "short",
        "medium",
        "long",
    }


def test_forecast_interpretation_mentions_limitations():
    result = forecast_customer_load(
        make_dataset(),
        FIELDS,
    )

    assert result["status"] == "completed"
    assert "statistical estimate" in result["interpretation"]
    assert "guaranteed" in result["interpretation"]
