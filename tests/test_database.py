from backend import database


def sample_row():
    return {
        "timestamp": "2026-12-28T10:00:00+00:00",
        "frequency_hz": 50.02,
        "voltage_v": 230.1,
        "solar_kw": 55.0,
        "load_kw": 48.0,
        "thd_percent": 2.1,
        "rocof_hz_s": 0.001,
        "predicted_freq_15s": 50.01,
        "conformal_worst_case_floor": 49.95,
        "is_anomaly": False,
        "breaker_state": "GRID_CONNECTED",
        "scenario": "normal",
    }


def setup_test_database(monkeypatch, tmp_path):
    test_db = tmp_path / "gridpulse_test.db"
    monkeypatch.setattr(database, "DB_PATH", test_db)
    database.init_db()
    return test_db


def test_database_initialization(monkeypatch, tmp_path):
    test_db = setup_test_database(monkeypatch, tmp_path)

    assert test_db.exists()

    counts = database.counts()
    assert counts["telemetry_rows"] == 0
    assert counts["breaker_events"] == 0


def test_telemetry_persistence(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    database.log_telemetry(sample_row())

    counts = database.counts()
    assert counts["telemetry_rows"] == 1


def test_breaker_event_persistence(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    row = sample_row()
    row["breaker_state"] = "ISLANDED"
    row["scenario"] = "load_surge"

    database.log_breaker_event(
        "TRIP_TO_ISLANDED",
        "ISOLATION_FOREST_ANOMALY",
        row,
    )

    events = database.recent_events()

    assert len(events) == 1
    assert events[0]["event"] == "TRIP_TO_ISLANDED"
    assert events[0]["reason"] == "ISOLATION_FOREST_ANOMALY"
    assert events[0]["scenario"] == "load_surge"


def test_recent_events_limit(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    for index in range(5):
        row = sample_row()
        row["timestamp"] = f"2026-12-28T10:00:0{index}+00:00"
        database.log_breaker_event("TRIP_TO_ISLANDED", "TEST", row)

    events = database.recent_events(limit=2)

    assert len(events) == 2
    assert events[0]["timestamp"].endswith("04+00:00")
    assert events[1]["timestamp"].endswith("03+00:00")


def test_database_counts_after_multiple_inserts(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    database.log_telemetry(sample_row())
    database.log_telemetry(sample_row())

    row = sample_row()
    database.log_breaker_event("TRIP_TO_ISLANDED", "TEST", row)

    counts = database.counts()

    assert counts["telemetry_rows"] == 2
    assert counts["breaker_events"] == 1
