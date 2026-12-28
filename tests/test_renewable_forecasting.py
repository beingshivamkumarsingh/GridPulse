
"""Tests for customer-specific renewable energy forecasting."""

import numpy as np
import pandas as pd
import pytest

from backend.forecasting.renewable import (
    HORIZON_PROFILES,
    RENEWABLE_FIELDS,
    forecast_customer_renewables,
)


def make_dataset(rows=300, interval="min"):
    timestamps = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq=interval,
    )

    values = np.arange(rows, dtype=float)

    return pd.DataFrame({
        "timestamp": timestamps,
        "solar_kw": 50.0 + 0.15 * values,
        "wind_kw": 80.0 + 0.10 * values,
    })


BOTH_FIELDS = {
    "timestamp": "timestamp",
    "solar_kw": "solar_kw",
    "wind_kw": "wind_kw",
}


@pytest.mark.parametrize(
    ("profile", "expected_steps"),
    [
        ("short", 5),
        ("medium", 15),
        ("long", 30),
    ],
)
def test_renewable_forecasting_supports_horizon_profiles(
    profile,
    expected_steps,
):
    result = forecast_customer_renewables(
        make_dataset(),
        BOTH_FIELDS,
        horizon_profile=profile,
    )

    assert result["status"] == "completed"
    assert result["horizon"]["profile"] == profile
    assert result["horizon"]["steps"] == expected_steps

    for field in RENEWABLE_FIELDS:
        assert result["forecasts"][field]["status"] == "completed"
        assert len(result["forecasts"][field]["forecasts"]) == expected_steps


def test_solar_forecast_works_without_wind_measurements():
    dataframe = make_dataset().drop(columns=["wind_kw"])

    result = forecast_customer_renewables(
        dataframe,
        {
            "timestamp": "timestamp",
            "solar_kw": "solar_kw",
        },
    )

    assert result["status"] == "completed"
    assert result["forecasts"]["solar_kw"]["status"] == "completed"
    assert result["forecasts"]["wind_kw"]["status"] == (
        "missing_wind_kw_field"
    )


def test_wind_forecast_works_without_solar_measurements():
    dataframe = make_dataset().drop(columns=["solar_kw"])

    result = forecast_customer_renewables(
        dataframe,
        {
            "timestamp": "timestamp",
            "wind_kw": "wind_kw",
        },
    )

    assert result["status"] == "completed"
    assert result["forecasts"]["wind_kw"]["status"] == "completed"
    assert result["forecasts"]["solar_kw"]["status"] == (
        "missing_solar_kw_field"
    )


def test_missing_both_renewable_fields_is_reported():
    dataframe = make_dataset()[["timestamp"]]

    result = forecast_customer_renewables(
        dataframe,
        {"timestamp": "timestamp"},
    )

    assert result["status"] == "no_renewable_fields"
    assert result["completed_fields"] == []


def test_solar_incomplete_series_does_not_block_wind():
    dataframe = make_dataset()
    dataframe.loc[10, "solar_kw"] = np.nan

    result = forecast_customer_renewables(
        dataframe,
        BOTH_FIELDS,
    )

    assert result["forecasts"]["solar_kw"]["status"] == (
        "incomplete_series"
    )
    assert result["forecasts"]["wind_kw"]["status"] == "completed"


def test_wind_incomplete_series_does_not_block_solar():
    dataframe = make_dataset()
    dataframe.loc[10, "wind_kw"] = np.nan

    result = forecast_customer_renewables(
        dataframe,
        BOTH_FIELDS,
    )

    assert result["forecasts"]["wind_kw"]["status"] == (
        "incomplete_series"
    )
    assert result["forecasts"]["solar_kw"]["status"] == "completed"


def test_negative_solar_generation_is_rejected():
    dataframe = make_dataset()
    dataframe.loc[10, "solar_kw"] = -5.0

    result = forecast_customer_renewables(
        dataframe,
        BOTH_FIELDS,
    )

    assert result["forecasts"]["solar_kw"]["status"] == (
        "invalid_generation_values"
    )
    assert result["forecasts"]["wind_kw"]["status"] == "completed"


def test_negative_wind_generation_is_rejected():
    dataframe = make_dataset()
    dataframe.loc[10, "wind_kw"] = -5.0

    result = forecast_customer_renewables(
        dataframe,
        BOTH_FIELDS,
    )

    assert result["forecasts"]["wind_kw"]["status"] == (
        "invalid_generation_values"
    )
    assert result["forecasts"]["solar_kw"]["status"] == "completed"


def test_renewable_forecast_includes_lead_wise_metrics():
    result = forecast_customer_renewables(
        make_dataset(),
        BOTH_FIELDS,
    )

    for field in RENEWABLE_FIELDS:
        metrics = result["forecasts"][field]["lead_metrics"]

        assert "persistence" in metrics
        assert "trend_adjusted" in metrics

        for method_metrics in metrics.values():
            assert len(method_metrics) == 5

            for lead in method_metrics:
                assert lead["mae"] >= 0
                assert lead["rmse"] >= 0
                assert lead["validation_samples"] > 0


def test_renewable_forecast_includes_peak_generation():
    result = forecast_customer_renewables(
        make_dataset(),
        BOTH_FIELDS,
    )

    for field in RENEWABLE_FIELDS:
        field_result = result["forecasts"][field]
        peak = field_result["peak_generation"]

        assert peak["available"] is True
        assert peak["predicted_peak_kw"] == max(
            item["predicted_value"]
            for item in field_result["forecasts"]
        )
        assert peak["forecast_step"] in range(1, 6)
        assert peak["target"] == field


def test_sampling_interval_controls_forecast_duration():
    result = forecast_customer_renewables(
        make_dataset(interval="5min"),
        BOTH_FIELDS,
    )

    assert result["status"] == "completed"

    for field in RENEWABLE_FIELDS:
        horizon = result["forecasts"][field]["horizon"]

        assert horizon["sampling_interval_seconds"] == 300.0
        assert horizon["duration_seconds"] == 1500.0


def test_invalid_horizon_profile_is_rejected():
    with pytest.raises(ValueError):
        forecast_customer_renewables(
            make_dataset(),
            BOTH_FIELDS,
            horizon_profile="weekly",
        )


def test_missing_timestamp_is_reported():
    dataframe = make_dataset()

    result = forecast_customer_renewables(
        dataframe,
        {
            "solar_kw": "solar_kw",
            "wind_kw": "wind_kw",
        },
    )

    assert result["status"] == "invalid_data"


def test_models_are_never_modified():
    result = forecast_customer_renewables(
        make_dataset(),
        BOTH_FIELDS,
    )

    assert result["models_modified"] is False
    assert result["automatic_retraining"] is False


def test_input_dataframe_is_not_modified():
    dataframe = make_dataset()
    original = dataframe.copy(deep=True)

    forecast_customer_renewables(
        dataframe,
        BOTH_FIELDS,
    )

    pd.testing.assert_frame_equal(dataframe, original)


def test_horizon_profiles_are_defined():
    assert set(HORIZON_PROFILES) == {
        "short",
        "medium",
        "long",
    }


def test_forecast_interpretation_mentions_limitations():
    result = forecast_customer_renewables(
        make_dataset(),
        BOTH_FIELDS,
    )

    assert result["status"] == "completed"
    assert "statistical estimates" in result["interpretation"]
    assert "guaranteed" in result["interpretation"]
    assert "plant availability" in result["interpretation"]
