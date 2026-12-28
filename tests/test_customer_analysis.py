import pandas as pd
import pytest

from backend.customer_analysis import analyze_customer_dataset


def make_dataset(
    rows=300,
    include_load=True,
    include_solar=True,
    include_wind=True,
    include_transformer=False,
):
    data = {
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=rows,
            freq="min",
        ),
    }

    fields = {
        "timestamp": "timestamp",
    }

    if include_load:
        data["load_kw"] = [
            100 + (i % 12)
            for i in range(rows)
        ]
        fields["load_kw"] = "load_kw"

    if include_solar:
        data["solar_kw"] = [
            max(0, 50 + 20 * ((i % 60) / 60))
            for i in range(rows)
        ]
        fields["solar_kw"] = "solar_kw"

    if include_wind:
        data["wind_kw"] = [
            30 + (i % 10)
            for i in range(rows)
        ]
        fields["wind_kw"] = "wind_kw"

    if include_transformer:
        data["transformer_id"] = ["T1"] * rows
        data["oil_temperature_c"] = [
            50 + (i % 5)
            for i in range(rows)
        ]

        fields["transformer_id"] = "transformer_id"
        fields["oil_temperature_c"] = "oil_temperature_c"

    return pd.DataFrame(data), fields


def test_unified_analysis_returns_all_modules():
    dataframe, fields = make_dataset()

    result = analyze_customer_dataset(
        dataframe,
        fields,
    )

    expected_modules = {
        "data_quality",
        "anomaly_detection",
        "forecasting_eligibility",
        "load_forecasting",
        "renewable_forecasting",
        "transformer_analysis",
    }

    assert set(result["modules"]) == expected_modules
    assert result["status"] == "completed"
    assert result["processing"]["neso_data_modified"] is False
    assert result["processing"]["models_modified"] is False


def test_load_only_dataset_skips_renewables():
    dataframe, fields = make_dataset(
        include_load=True,
        include_solar=False,
        include_wind=False,
    )

    result = analyze_customer_dataset(dataframe, fields)

    assert result["modules"]["load_forecasting"]["status"] in {
        "completed",
        "insufficient_data",
    }

    assert result["modules"]["renewable_forecasting"]["status"] == "skipped"


def test_solar_only_dataset_runs_renewable_analysis():
    dataframe, fields = make_dataset(
        include_load=False,
        include_solar=True,
        include_wind=False,
    )

    result = analyze_customer_dataset(dataframe, fields)

    renewable = result["modules"]["renewable_forecasting"]

    assert renewable["status"] in {
        "completed",
        "insufficient_data",
    }

    if renewable["result"] is not None:
        assert "solar_kw" in renewable["result"]["forecasts"]


def test_wind_only_dataset_runs_renewable_analysis():
    dataframe, fields = make_dataset(
        include_load=False,
        include_solar=False,
        include_wind=True,
    )

    result = analyze_customer_dataset(dataframe, fields)

    renewable = result["modules"]["renewable_forecasting"]

    assert renewable["status"] in {
        "completed",
        "insufficient_data",
    }

    if renewable["result"] is not None:
        assert "wind_kw" in renewable["result"]["forecasts"]


def test_missing_load_field_is_skipped():
    dataframe, fields = make_dataset(
        include_load=False,
    )

    result = analyze_customer_dataset(dataframe, fields)

    assert result["modules"]["load_forecasting"]["status"] == "skipped"


def test_transformer_without_specific_measurements_is_skipped():
    dataframe, fields = make_dataset()

    dataframe["transformer_id"] = ["T1"] * len(dataframe)
    fields["transformer_id"] = "transformer_id"

    result = analyze_customer_dataset(dataframe, fields)

    transformer = result["modules"]["transformer_analysis"]

    assert transformer["status"] == "skipped"
    assert "transformer-specific" in transformer["reason"]


def test_transformer_analysis_requires_identifier():
    dataframe, fields = make_dataset(
        include_transformer=True,
    )

    fields.pop("transformer_id")

    result = analyze_customer_dataset(dataframe, fields)

    assert result["modules"]["transformer_analysis"]["status"] == "skipped"


def test_transformer_analysis_runs_with_specific_measurements():
    dataframe, fields = make_dataset(
        include_transformer=True,
    )

    result = analyze_customer_dataset(dataframe, fields)

    assert result["modules"]["transformer_analysis"]["status"] in {
        "completed",
        "insufficient_data",
    }


def test_input_dataframe_is_not_modified():
    dataframe, fields = make_dataset()

    original = dataframe.copy(deep=True)

    analyze_customer_dataset(dataframe, fields)

    pd.testing.assert_frame_equal(dataframe, original)


def test_invalid_horizon_does_not_hide_other_analyses():
    dataframe, fields = make_dataset()

    result = analyze_customer_dataset(
        dataframe,
        fields,
        horizon_profile="invalid",
    )

    assert result["modules"]["data_quality"]["status"] == "completed"
    assert result["modules"]["anomaly_detection"]["status"] == "completed"
    assert result["modules"]["load_forecasting"]["status"] == "error"
    assert result["modules"]["renewable_forecasting"]["status"] == "error"


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError):
        analyze_customer_dataset(
            pd.DataFrame(),
            {"timestamp": "timestamp"},
        )


def test_invalid_min_observations_is_rejected():
    dataframe, fields = make_dataset()

    with pytest.raises(ValueError):
        analyze_customer_dataset(
            dataframe,
            fields,
            min_observations=1,
        )


def test_processing_safety_flags_are_present():
    dataframe, fields = make_dataset()

    result = analyze_customer_dataset(dataframe, fields)

    processing = result["processing"]

    assert processing["storage"] == "in_memory"
    assert processing["permanently_saved"] is False
    assert processing["neso_data_modified"] is False
    assert processing["simulator_data_modified"] is False
    assert processing["models_modified"] is False
    assert processing["automatic_retraining"] is False


def test_execution_summary_counts_skipped_modules():
    dataframe, fields = make_dataset(
        include_load=False,
        include_solar=False,
        include_wind=False,
    )

    result = analyze_customer_dataset(dataframe, fields)

    assert result["execution_summary"]["skipped"] == 3


def test_module_failure_does_not_stop_other_analyses(monkeypatch):
    import backend.customer_analysis as analysis

    def failing_quality(*args, **kwargs):
        raise RuntimeError("Simulated quality failure")

    monkeypatch.setattr(
        analysis,
        "assess_data_quality",
        failing_quality,
    )

    dataframe, fields = make_dataset()

    result = analysis.analyze_customer_dataset(
        dataframe,
        fields,
    )

    assert result["modules"]["data_quality"]["status"] == "error"
    assert result["modules"]["anomaly_detection"]["status"] == "completed"

def test_execution_summary_counts_eligible_assessment_as_completed():
    dataframe, fields = make_dataset(
        rows=120,
        include_wind=False,
    )

    result = analyze_customer_dataset(dataframe, fields)

    assert result["modules"]["forecasting_eligibility"]["status"] == "eligible"
    assert result["execution_summary"]["completed"] == 5
    assert result["execution_summary"]["skipped"] == 1
    assert result["execution_summary"]["error"] == 0
