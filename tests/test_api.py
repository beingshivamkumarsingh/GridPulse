
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.main import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    """
    Give every API test an isolated temporary SQLite database.

    This prevents test-created workspaces and dataset metadata
    from polluting the actual GridPulse development database.
    """
    test_db_path = tmp_path / "gridpulse_api_test.db"

    monkeypatch.setattr(
        database,
        "DB_PATH",
        test_db_path,
    )

    with TestClient(app) as test_client:
        yield test_client


def make_customer_csv(rows=120):
    """Create a valid customer dataset for API testing."""
    timestamps = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq="min",
    )

    dataframe = pd.DataFrame({
        "timestamp": timestamps,
        "frequency_hz": np.full(rows, 50.0),
        "load_kw": 100.0 + np.arange(rows) * 0.5,
    })

    return dataframe.to_csv(index=False).encode("utf-8")


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "GridPulse"
    assert data["models_loaded"] is True


def test_historical_evaluation_endpoint(client):
    response = client.get("/api/real-data/evaluation")

    assert response.status_code == 200
    data = response.json()

    assert data["dataset"] == "NESO Great Britain historical system frequency"
    assert data["raw_observations"] == 2592000
    assert data["sample_count"] == 518385
    assert data["lightgbm"]["mae_hz"] > 0
    assert data["persistence_baseline"]["mae_hz"] > 0
    assert 0 < data["conformal"]["empirical_test_coverage"] <= 1


def test_live_telemetry_endpoint(client):
    response = client.get("/api/tick")

    assert response.status_code == 200
    data = response.json()

    assert 45 <= data["frequency_hz"] <= 55
    assert data["predicted_freq_15s"] > 0
    assert data["conformal_worst_case_floor"] > 0
    assert data["breaker_state"] in ("GRID_CONNECTED", "ISLANDED")


def test_valid_scenario(client):
    response = client.post("/api/scenario/normal")

    assert response.status_code == 200
    assert response.json()["scenario"] == "normal"


def test_invalid_scenario(client):
    response = client.post("/api/scenario/invalid_mode")

    assert response.status_code == 400


def test_reset_endpoint(client):
    response = client.post("/api/reset")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "reset"
    assert data["breaker_state"] == "GRID_CONNECTED"
    assert data["scenario"] == "normal"


def test_customer_forecasting_endpoint(client):
    response = client.post(
        "/api/customer/forecast",
        files={
            "file": (
                "customer_grid.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["forecasting"]["status"] == "completed"

    forecasts = data["forecasting"]["forecasts"]

    assert "frequency_hz" in forecasts
    assert "load_kw" in forecasts

    assert forecasts["frequency_hz"]["status"] == "completed"
    assert forecasts["load_kw"]["status"] == "completed"

    assert len(forecasts["frequency_hz"]["forecasts"]) == 5
    assert len(forecasts["load_kw"]["forecasts"]) == 5


def test_customer_forecasting_insufficient_history(client):
    response = client.post(
        "/api/customer/forecast",
        files={
            "file": (
                "short_history.csv",
                make_customer_csv(rows=30),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "insufficient_data"
    assert data["forecasting"]["status"] == "insufficient_data"
    assert data["forecasting"]["forecasts"] == {}


def test_customer_forecasting_rejects_invalid_csv(client):
    invalid_csv = (
        b"timestamp,frequency_hz\n"
        b"not-a-valid-timestamp,50.0\n"
        b"another-invalid-timestamp,50.1\n"
    )

    response = client.post(
        "/api/customer/forecast",
        files={
            "file": (
                "invalid.csv",
                invalid_csv,
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "invalid_timestamps"
    assert data["forecasting"]["status"] == "invalid_timestamps"
    assert data["forecasting"]["forecasts"] == {}


def test_customer_forecasting_preserves_model_safety(client):
    response = client.post(
        "/api/customer/forecast",
        files={
            "file": (
                "customer_grid.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    processing = data["processing"]
    forecasting = data["forecasting"]

    assert processing["storage"] == "in_memory"
    assert processing["permanently_saved"] is False
    assert processing["neso_data_modified"] is False
    assert processing["models_modified"] is False
    assert processing["automatic_retraining"] is False

    assert forecasting["models_modified"] is False
    assert forecasting["automatic_retraining"] is False


def make_transformer_csv():
    """Create telemetry for two independent transformers."""

    dataframe = pd.DataFrame({
        "transformer_id": [
            "T1", "T1", "T1",
            "T2", "T2", "T2",
        ],
        "rated_capacity_kva": [
            500, 500, 500,
            1000, 1000, 1000,
        ],
        "oil_temperature_c": [
            55, 57, 59,
            60, 62, 64,
        ],
        "winding_temperature_c": [
            65, 67, 69,
            70, 72, 74,
        ],
        "ambient_temperature_c": [
            25, 26, 27,
            28, 29, 30,
        ],
        "tap_position": [
            2, 2, 3,
            4, 5, 5,
        ],
    })

    return dataframe.to_csv(index=False).encode("utf-8")


def test_customer_transformer_health_endpoint(client):
    response = client.post(
        "/api/customer/transformer-health",
        files={
            "file": (
                "transformer_telemetry.csv",
                make_transformer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["transformer_health"]["status"] == "completed"

    health = data["transformer_health"]

    assert health["transformer_count"] == 2

    transformers = health["transformers"]

    assert len(transformers) == 2
    assert transformers[0]["transformer_id"] == "T1"
    assert transformers[1]["transformer_id"] == "T2"

    assert transformers[0]["measurements"]["oil_temperature_c"]["mean"] == 57.0
    assert transformers[1]["measurements"]["oil_temperature_c"]["mean"] == 62.0


def test_customer_transformer_health_preserves_model_safety(client):
    response = client.post(
        "/api/customer/transformer-health",
        files={
            "file": (
                "transformer_telemetry.csv",
                make_transformer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    processing = data["processing"]
    health = data["transformer_health"]

    assert processing["storage"] == "in_memory"
    assert processing["permanently_saved"] is False
    assert processing["neso_data_modified"] is False
    assert processing["models_modified"] is False
    assert processing["automatic_retraining"] is False

    assert health["models_modified"] is False
    assert health["automatic_retraining"] is False
    assert health["health_index_provided"] is False


def test_customer_transformer_health_rejects_generic_temperature(client):
    dataframe = pd.DataFrame({
        "transformer_id": ["T1", "T1", "T1"],
        "temperature_c": [55, 56, 57],
    })

    response = client.post(
        "/api/customer/transformer-health",
        files={
            "file": (
                "generic_temperature.csv",
                dataframe.to_csv(index=False).encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "insufficient_data"
    assert data["transformer_health"]["transformer_count"] == 0
    assert "Generic temperature" in (
        data["transformer_health"]["message"]
    )


def test_customer_transformer_health_handles_missing_ids(client):
    dataframe = pd.DataFrame({
        "transformer_id": [None, None, None],
        "oil_temperature_c": [55, 56, 57],
        "ambient_temperature_c": [25, 26, 27],
    })

    response = client.post(
        "/api/customer/transformer-health",
        files={
            "file": (
                "missing_transformer_ids.csv",
                dataframe.to_csv(index=False).encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "insufficient_data"
    assert data["transformer_health"]["transformer_count"] == 0
    assert data["transformer_health"]["unassigned_row_count"] == 3


def test_health_endpoint_advertises_transformer_analytics(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    capabilities = response.json()["customer_ingestion"]

    assert capabilities["transformer_health_analytics"] is True


# ---------------------------------------------------------
# CUSTOMER LOAD FORECASTING API TESTS
# ---------------------------------------------------------

def test_customer_load_forecasting_short_horizon(client):
    response = client.post(
        "/api/customer/load-forecast",
        files={
            "file": (
                "load.csv",
                (
                    "timestamp,load_kw\n"
                    + "".join(
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d},{100 + i * 0.2}\n"
                        for i in range(300)
                    )
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["forecasting"]["target"] == "load_kw"
    assert data["forecasting"]["horizon"]["profile"] == "short"
    assert data["forecasting"]["horizon"]["steps"] == 5
    assert len(data["forecasting"]["forecasts"]) == 5
    assert data["processing"]["models_modified"] is False
    assert data["processing"]["automatic_retraining"] is False


def test_customer_load_forecasting_medium_horizon(client):
    response = client.post(
        "/api/customer/load-forecast?horizon_profile=medium",
        files={
            "file": (
                "load.csv",
                (
                    "timestamp,load_kw\n"
                    + "".join(
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d},{100 + i * 0.2}\n"
                        for i in range(300)
                    )
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["forecasting"]["horizon"]["profile"] == "medium"
    assert data["forecasting"]["horizon"]["steps"] == 15
    assert len(data["forecasting"]["forecasts"]) == 15


def test_customer_load_forecasting_long_horizon(client):
    response = client.post(
        "/api/customer/load-forecast?horizon_profile=long",
        files={
            "file": (
                "load.csv",
                (
                    "timestamp,load_kw\n"
                    + "".join(
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d},{100 + i * 0.2}\n"
                        for i in range(300)
                    )
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["forecasting"]["horizon"]["profile"] == "long"
    assert data["forecasting"]["horizon"]["steps"] == 30
    assert len(data["forecasting"]["forecasts"]) == 30


def test_customer_load_forecasting_rejects_invalid_profile(client):
    response = client.post(
        "/api/customer/load-forecast?horizon_profile=weekly",
        files={
            "file": (
                "load.csv",
                "timestamp,load_kw\n2026-01-01T00:00:00,100\n",
                "text/csv",
            )
        },
    )

    assert response.status_code == 400


def test_customer_load_forecasting_rejects_missing_load_column(client):
    response = client.post(
        "/api/customer/load-forecast",
        files={
            "file": (
                "frequency.csv",
                (
                    "timestamp,frequency_hz\n"
                    + "".join(
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d},50.0\n"
                        for i in range(100)
                    )
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["forecasting"]["status"] == "missing_load_field"


def test_customer_load_forecasting_advertised_by_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    capabilities = response.json()["customer_ingestion"]

    assert capabilities["load_forecasting"] is True
    assert capabilities["load_forecasting_horizons"] == [
        "short",
        "medium",
        "long",
    ]


# ---------------------------------------------------------
# UNIFIED CUSTOMER GRID INTELLIGENCE API TESTS
# ---------------------------------------------------------

def make_unified_customer_csv(rows=120):
    """Create a customer dataset with multiple grid measurements."""

    dataframe = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=rows,
            freq="min",
        ),
        "frequency_hz": 50.0 + np.sin(
            np.arange(rows) / 10
        ) * 0.02,
        "load_kw": 100.0 + np.arange(rows) * 0.2,
        "solar_kw": 20.0 + np.arange(rows) * 0.1,
        "wind_kw": 40.0 + np.arange(rows) * 0.05,
        "transformer_id": ["T1"] * rows,
        "oil_temperature_c": 55.0 + np.arange(rows) * 0.01,
        "winding_temperature_c": 65.0 + np.arange(rows) * 0.01,
        "ambient_temperature_c": 25.0 + np.arange(rows) * 0.005,
    })

    return dataframe.to_csv(index=False).encode("utf-8")


def test_unified_customer_analysis_endpoint(client):
    response = client.post(
        "/api/customer/analyze",
        files={
            "file": (
                "unified_customer.csv",
                make_unified_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert "dataset" in data
    assert "analysis" in data

    analysis = data["analysis"]

    expected_modules = {
        "data_quality",
        "anomaly_detection",
        "forecasting_eligibility",
        "load_forecasting",
        "renewable_forecasting",
        "transformer_analysis",
    }

    assert set(analysis["modules"]) == expected_modules

    for module in analysis["modules"].values():
        assert module["status"] in {
            "completed",
            "eligible",
            "skipped",
            "insufficient_data",
            "invalid_data",
            "invalid_timestamps",
            "duplicate_timestamps",
            "error",
        }


def test_unified_customer_analysis_skips_unavailable_modules(client):
    response = client.post(
        "/api/customer/analyze",
        files={
            "file": (
                "load_only.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    analysis = response.json()["analysis"]
    modules = analysis["modules"]

    assert modules["load_forecasting"]["status"] in {
        "completed",
        "insufficient_data",
    }

    assert modules["renewable_forecasting"]["status"] == "skipped"
    assert modules["transformer_analysis"]["status"] == "skipped"

    assert "solar_kw" in modules["renewable_forecasting"]["reason"] or (
        "Neither solar_kw" in modules["renewable_forecasting"]["reason"]
    )


def test_unified_customer_analysis_invalid_horizon_is_isolated(client):
    response = client.post(
        "/api/customer/analyze?horizon_profile=weekly",
        files={
            "file": (
                "customer_grid.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    modules = data["analysis"]["modules"]

    assert modules["load_forecasting"]["status"] == "error"

    assert modules["data_quality"]["status"] == "completed"
    assert modules["anomaly_detection"]["status"] == "completed"

    assert data["analysis"]["processing"]["models_modified"] is False
    assert data["analysis"]["processing"]["automatic_retraining"] is False


def test_unified_customer_analysis_preserves_processing_safety(client):
    response = client.post(
        "/api/customer/analyze",
        files={
            "file": (
                "unified_customer.csv",
                make_unified_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    processing = response.json()["analysis"]["processing"]

    assert processing["storage"] == "in_memory"
    assert processing["permanently_saved"] is False
    assert processing["neso_data_modified"] is False
    assert processing["simulator_data_modified"] is False
    assert processing["models_modified"] is False
    assert processing["automatic_retraining"] is False


def test_unified_customer_analysis_rejects_unsupported_file(client):
    response = client.post(
        "/api/customer/analyze",
        files={
            "file": (
                "customer_data.exe",
                b"not a supported dataset",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400


def test_health_endpoint_advertises_unified_analysis(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    capabilities = response.json()["customer_ingestion"]

    assert capabilities["unified_customer_analysis"] is True
    assert capabilities["unified_analysis_endpoint"] == (
        "/api/customer/analyze"
    )


# ---------------------------------------------------------
# CUSTOMER RENEWABLE FORECASTING API TESTS
# ---------------------------------------------------------

def make_renewable_csv(
    include_solar=True,
    include_wind=True,
    rows=300,
):
    """Create an independently configurable renewable dataset."""

    dataframe = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=rows,
            freq="min",
        ),
    })

    if include_solar:
        dataframe["solar_kw"] = (
            20.0 + np.arange(rows) * 0.1
        )

    if include_wind:
        dataframe["wind_kw"] = (
            40.0 + np.arange(rows) * 0.05
        )

    return dataframe.to_csv(index=False).encode("utf-8")


def test_customer_renewable_forecasting_solar_only(client):
    response = client.post(
        "/api/customer/renewable-forecast",
        files={
            "file": (
                "solar.csv",
                make_renewable_csv(
                    include_solar=True,
                    include_wind=False,
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    forecasting = data["forecasting"]

    assert data["status"] == "completed"
    assert forecasting["completed_fields"] == ["solar_kw"]

    solar = forecasting["forecasts"]["solar_kw"]

    assert solar["status"] == "completed"
    assert solar["target"] == "solar_kw"
    assert len(solar["forecasts"]) == 5
    assert solar["peak_generation"]["available"] is True

    assert forecasting["forecasts"]["wind_kw"]["status"] == (
        "missing_wind_kw_field"
    )

    assert data["processing"]["models_modified"] is False
    assert data["processing"]["automatic_retraining"] is False


def test_customer_renewable_forecasting_wind_only(client):
    response = client.post(
        "/api/customer/renewable-forecast",
        files={
            "file": (
                "wind.csv",
                make_renewable_csv(
                    include_solar=False,
                    include_wind=True,
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    forecasting = data["forecasting"]

    assert data["status"] == "completed"
    assert forecasting["completed_fields"] == ["wind_kw"]

    wind = forecasting["forecasts"]["wind_kw"]

    assert wind["status"] == "completed"
    assert wind["target"] == "wind_kw"
    assert len(wind["forecasts"]) == 5
    assert wind["peak_generation"]["available"] is True

    assert forecasting["forecasts"]["solar_kw"]["status"] == (
        "missing_solar_kw_field"
    )

    assert data["processing"]["models_modified"] is False
    assert data["processing"]["automatic_retraining"] is False


def test_customer_renewable_forecasting_both_fields(client):
    response = client.post(
        "/api/customer/renewable-forecast",
        files={
            "file": (
                "renewables.csv",
                make_renewable_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    forecasting = data["forecasting"]

    assert data["status"] == "completed"
    assert set(forecasting["completed_fields"]) == {
        "solar_kw",
        "wind_kw",
    }

    for field in ("solar_kw", "wind_kw"):
        result = forecasting["forecasts"][field]

        assert result["status"] == "completed"
        assert len(result["forecasts"]) == 5
        assert result["peak_generation"]["available"] is True
        assert result["horizon"]["steps"] == 5

    assert data["processing"]["storage"] == "in_memory"
    assert data["processing"]["permanently_saved"] is False
    assert data["processing"]["neso_data_modified"] is False
    assert data["processing"]["models_modified"] is False
    assert data["processing"]["automatic_retraining"] is False


@pytest.mark.parametrize(
    ("profile", "expected_steps"),
    [
        ("short", 5),
        ("medium", 15),
        ("long", 30),
    ],
)
def test_customer_renewable_forecasting_horizon_profiles(
    client,
    profile,
    expected_steps,
):
    response = client.post(
        f"/api/customer/renewable-forecast?horizon_profile={profile}",
        files={
            "file": (
                "renewables.csv",
                make_renewable_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    forecasting = response.json()["forecasting"]

    assert forecasting["horizon"]["profile"] == profile
    assert forecasting["horizon"]["steps"] == expected_steps

    for field in ("solar_kw", "wind_kw"):
        result = forecasting["forecasts"][field]

        assert result["status"] == "completed"
        assert len(result["forecasts"]) == expected_steps


def test_customer_renewable_forecasting_rejects_invalid_profile(client):
    response = client.post(
        "/api/customer/renewable-forecast?horizon_profile=weekly",
        files={
            "file": (
                "renewables.csv",
                make_renewable_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 400


def test_customer_renewable_forecasting_handles_missing_fields(client):
    response = client.post(
        "/api/customer/renewable-forecast",
        files={
            "file": (
                "frequency.csv",
                (
                    "timestamp,frequency_hz\n"
                    + "".join(
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d},50.0\n"
                        for i in range(100)
                    )
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    forecasting = response.json()["forecasting"]

    assert forecasting["status"] == "no_renewable_fields"
    assert forecasting["completed_fields"] == []

    assert forecasting["forecasts"]["solar_kw"]["status"] == (
        "missing_solar_kw_field"
    )
    assert forecasting["forecasts"]["wind_kw"]["status"] == (
        "missing_wind_kw_field"
    )


def test_customer_renewable_forecasting_advertised_by_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    capabilities = response.json()["customer_ingestion"]

    assert capabilities["renewable_forecasting"] is True
    assert capabilities["renewable_forecasting_fields"] == [
        "solar_kw",
        "wind_kw",
    ]
    assert capabilities["renewable_forecasting_horizons"] == [
        "short",
        "medium",
        "long",
    ]


# ---------------------------------------------------------
# CUSTOMER WORKSPACE API TESTS - PHASE 11
# ---------------------------------------------------------

def create_test_workspace(client, name="Test Customer"):
    response = client.post(
        "/api/workspaces",
        json={"name": name},
    )
    assert response.status_code == 201
    return response.json()["workspace"]


def test_create_workspace_api(client):
    response = client.post(
        "/api/workspaces",
        json={"name": "Customer Alpha"},
    )

    assert response.status_code == 201
    data = response.json()

    assert data["status"] == "created"
    assert data["workspace"]["name"] == "Customer Alpha"
    assert data["workspace"]["status"] == "active"


def test_create_workspace_rejects_invalid_name_api(client):
    response = client.post(
        "/api/workspaces",
        json={"name": "   "},
    )

    assert response.status_code == 400


def test_list_workspaces_api(client):
    workspace = create_test_workspace(client, "Customer List Test")

    response = client.get("/api/workspaces")

    assert response.status_code == 200
    workspace_ids = [
        item["workspace_id"]
        for item in response.json()["workspaces"]
    ]
    assert workspace["workspace_id"] in workspace_ids


def test_get_workspace_api(client):
    workspace = create_test_workspace(client)

    response = client.get(
        f"/api/workspaces/{workspace['workspace_id']}"
    )

    assert response.status_code == 200
    assert response.json()["workspace"]["workspace_id"] == (
        workspace["workspace_id"]
    )


def test_get_missing_workspace_returns_404(client):
    response = client.get("/api/workspaces/missing-workspace")

    assert response.status_code == 404


def test_update_workspace_status_api(client):
    workspace = create_test_workspace(client)
    workspace_id = workspace["workspace_id"]

    response = client.patch(
        f"/api/workspaces/{workspace_id}/status",
        json={"status": "inactive"},
    )

    assert response.status_code == 200
    assert response.json()["workspace"]["status"] == "inactive"


def test_update_workspace_rejects_invalid_status(client):
    workspace = create_test_workspace(client)

    response = client.patch(
        f"/api/workspaces/{workspace['workspace_id']}/status",
        json={"status": "deleted"},
    )

    assert response.status_code == 400


def test_update_missing_workspace_returns_404(client):
    response = client.patch(
        "/api/workspaces/missing-workspace/status",
        json={"status": "inactive"},
    )

    assert response.status_code == 404


def test_workspace_dataset_listing_api(client):
    workspace = create_test_workspace(client)
    workspace_id = workspace["workspace_id"]

    upload = client.post(
        f"/api/workspaces/{workspace_id}/analyze",
        files={
            "file": (
                "customer.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert upload.status_code == 200

    response = client.get(
        f"/api/workspaces/{workspace_id}/datasets"
    )

    assert response.status_code == 200
    data = response.json()

    assert data["count"] == 1
    assert data["datasets"][0]["filename"] == "customer.csv"


def test_workspace_dataset_listing_isolated(client):
    workspace_a = create_test_workspace(client, "Customer A")
    workspace_b = create_test_workspace(client, "Customer B")

    response = client.post(
        f"/api/workspaces/{workspace_a['workspace_id']}/analyze",
        files={
            "file": (
                "customer_a.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    datasets_a = client.get(
        f"/api/workspaces/{workspace_a['workspace_id']}/datasets"
    ).json()

    datasets_b = client.get(
        f"/api/workspaces/{workspace_b['workspace_id']}/datasets"
    ).json()

    assert datasets_a["count"] == 1
    assert datasets_a["datasets"][0]["filename"] == "customer_a.csv"
    assert datasets_b["count"] == 0


def test_workspace_analysis_registers_metadata_only(client):
    workspace = create_test_workspace(client)

    response = client.post(
        f"/api/workspaces/{workspace['workspace_id']}/analyze",
        files={
            "file": (
                "customer.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["workspace"]["workspace_id"] == workspace["workspace_id"]
    assert data["dataset"]["filename"] == "customer.csv"
    assert data["registration"]["filename"] == "customer.csv"
    assert data["registration"]["row_count"] == 120
    assert data["storage"] == "metadata_only"
    assert data["file_contents_permanently_saved"] is False
    assert data["model_retraining_triggered"] is False
    assert "analysis" in data


def test_workspace_analysis_rejects_missing_workspace(client):
    response = client.post(
        "/api/workspaces/missing-workspace/analyze",
        files={
            "file": (
                "customer.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 404


def test_workspace_analysis_rejects_inactive_workspace(client):
    workspace = create_test_workspace(client)

    client.patch(
        f"/api/workspaces/{workspace['workspace_id']}/status",
        json={"status": "inactive"},
    )

    response = client.post(
        f"/api/workspaces/{workspace['workspace_id']}/analyze",
        files={
            "file": (
                "customer.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 409


def test_workspace_analysis_rejects_unsupported_format(client):
    workspace = create_test_workspace(client)

    response = client.post(
        f"/api/workspaces/{workspace['workspace_id']}/analyze",
        files={
            "file": (
                "customer.exe",
                b"invalid content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400


def test_workspace_analysis_rejects_invalid_csv(client):
    workspace = create_test_workspace(client)

    response = client.post(
        f"/api/workspaces/{workspace['workspace_id']}/analyze",
        files={
            "file": (
                "customer.csv",
                b"",
                "text/csv",
            )
        },
    )

    assert response.status_code == 400

    datasets = client.get(
        f"/api/workspaces/{workspace['workspace_id']}/datasets"
    )

    assert datasets.status_code == 200
    assert datasets.json()["count"] == 0


def test_existing_customer_analysis_remains_in_memory(client):
    response = client.post(
        "/api/customer/analyze",
        files={
            "file": (
                "legacy_customer.csv",
                make_customer_csv(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["dataset"]["filename"] == "legacy_customer.csv"
    assert "analysis" in data
    assert "storage" not in data
    assert "registration" not in data
