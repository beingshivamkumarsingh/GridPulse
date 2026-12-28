
"""Tests for customer-specific statistical forecasting."""

import numpy as np
import pandas as pd
import pytest

from backend.forecasting.engine import forecast_customer_dataset


FIELDS = {
    "timestamp": "timestamp",
    "frequency_hz": "frequency_hz",
    "load_kw": "load_kw",
}


def make_dataset(rows=120):
    timestamps = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq="min",
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "frequency_hz": np.full(rows, 50.0),
        "load_kw": 100.0 + np.arange(rows) * 0.5,
    })


def test_constant_series_selects_persistence():
    dataframe = make_dataset()

    result = forecast_customer_dataset(
        dataframe,
        FIELDS,
        horizon_steps=3,
    )

    frequency = result["forecasts"]["frequency_hz"]

    assert result["status"] == "completed"
    assert frequency["status"] == "completed"
    assert frequency["method"] == "persistence"
    assert all(
        item["predicted_value"] == pytest.approx(50.0)
        for item in frequency["forecasts"]
    )


def test_linear_trend_selects_trend_adjusted():
    dataframe = make_dataset()

    result = forecast_customer_dataset(
        dataframe,
        FIELDS,
        horizon_steps=3,
    )

    load = result["forecasts"]["load_kw"]

    assert load["status"] == "completed"
    assert load["method"] == "trend_adjusted"

    predictions = [
        item["predicted_value"]
        for item in load["forecasts"]
    ]

    assert predictions == pytest.approx([160.0, 160.5, 161.0])


def test_forecast_timestamps_follow_sampling_interval():
    dataframe = make_dataset()

    result = forecast_customer_dataset(
        dataframe,
        FIELDS,
        horizon_steps=3,
    )

    forecasts = result["forecasts"]["load_kw"]["forecasts"]

    assert len(forecasts) == 3

    first = pd.Timestamp(forecasts[0]["timestamp"])
    second = pd.Timestamp(forecasts[1]["timestamp"])

    assert (second - first).total_seconds() == 60


def test_validation_metrics_are_returned():
    result = forecast_customer_dataset(
        make_dataset(),
        FIELDS,
        horizon_steps=3,
    )

    metrics = result["forecasts"]["load_kw"]["validation_metrics"]

    assert "persistence" in metrics
    assert "trend_adjusted" in metrics

    for method_metrics in metrics.values():
        assert method_metrics["mae"] >= 0
        assert method_metrics["rmse"] >= 0


def test_empirical_error_bounds_are_returned():
    result = forecast_customer_dataset(
        make_dataset(),
        FIELDS,
        horizon_steps=3,
    )

    forecasts = result["forecasts"]["load_kw"]["forecasts"]

    for forecast in forecasts:
        assert forecast["empirical_error_bound"] is not None
        assert forecast["lower_bound"] <= forecast["predicted_value"]
        assert forecast["upper_bound"] >= forecast["predicted_value"]


def test_insufficient_history_returns_non_completed_status():
    dataframe = make_dataset(rows=30)

    result = forecast_customer_dataset(
        dataframe,
        FIELDS,
    )

    assert result["status"] == "insufficient_data"
    assert result["forecasts"] == {}


def test_fields_are_forecast_independently():
    dataframe = make_dataset()
    dataframe.loc[0, "frequency_hz"] = np.nan

    result = forecast_customer_dataset(
        dataframe,
        FIELDS,
        horizon_steps=3,
    )

    assert result["status"] == "completed"

    # Incomplete frequency data must be excluded from forecasting.
    assert "frequency_hz" not in result["forecasts"]

    frequency_eligibility = result["eligibility"]["fields"]["frequency_hz"]

    assert frequency_eligibility["eligible"] is False
    assert frequency_eligibility["missing_observations"] == 1

    # Complete load data must still be forecast independently.
    assert "load_kw" in result["forecasts"]
    assert result["forecasts"]["load_kw"]["status"] == "completed"


def test_models_are_never_modified():
    result = forecast_customer_dataset(
        make_dataset(),
        FIELDS,
        horizon_steps=3,
    )

    assert result["models_modified"] is False
    assert result["automatic_retraining"] is False


def test_input_dataframe_is_not_modified():
    dataframe = make_dataset()
    original = dataframe.copy(deep=True)

    forecast_customer_dataset(
        dataframe,
        FIELDS,
        horizon_steps=3,
    )

    pd.testing.assert_frame_equal(dataframe, original)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon_steps": 0},
        {"min_observations": 10},
        {"validation_fraction": 0.05},
        {"validation_fraction": 0.50},
        {"trend_window": 2},
        {"trend_window": 60},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        forecast_customer_dataset(
            make_dataset(),
            FIELDS,
            **kwargs,
        )
