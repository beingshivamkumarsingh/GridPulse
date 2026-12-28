import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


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
