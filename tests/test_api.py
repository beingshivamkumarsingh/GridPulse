
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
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
