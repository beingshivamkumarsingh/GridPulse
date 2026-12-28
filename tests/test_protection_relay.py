from backend.protection_relay import ProtectionRelay, DANGER_FLOOR_HZ


def normal_inference():
    return {
        "conformal_worst_case_floor": 49.90,
        "is_anomaly": False,
    }


def test_relay_does_not_trip_under_normal_conditions():
    relay = ProtectionRelay()

    tripped, reason = relay.evaluate(normal_inference())

    assert tripped is False
    assert reason == "NO_TRIP"
    assert relay.state == "GRID_CONNECTED"


def test_relay_trips_when_frequency_floor_below_threshold():
    relay = ProtectionRelay()
    inference = normal_inference()
    inference["conformal_worst_case_floor"] = DANGER_FLOOR_HZ - 0.01

    tripped, reason = relay.evaluate(inference)

    assert tripped is True
    assert "CONFORMAL_FREQUENCY_FLOOR_BELOW_49_50_HZ" in reason
    assert relay.state == "ISLANDED"


def test_relay_trips_on_anomaly():
    relay = ProtectionRelay()
    inference = normal_inference()
    inference["is_anomaly"] = True

    tripped, reason = relay.evaluate(inference)

    assert tripped is True
    assert reason == "ISOLATION_FOREST_ANOMALY"
    assert relay.state == "ISLANDED"


def test_relay_reports_both_trip_reasons():
    relay = ProtectionRelay()
    inference = {
        "conformal_worst_case_floor": 49.40,
        "is_anomaly": True,
    }

    tripped, reason = relay.evaluate(inference)

    assert tripped is True
    assert "CONFORMAL_FREQUENCY_FLOOR_BELOW_49_50_HZ" in reason
    assert "ISOLATION_FOREST_ANOMALY" in reason


def test_relay_does_not_repeat_trip_while_islanded():
    relay = ProtectionRelay()
    inference = normal_inference()
    inference["is_anomaly"] = True

    first_trip, _ = relay.evaluate(inference)
    second_trip, second_reason = relay.evaluate(inference)

    assert first_trip is True
    assert second_trip is False
    assert second_reason == "NO_TRIP"
    assert relay.state == "ISLANDED"


def test_relay_reset_restores_grid_connection():
    relay = ProtectionRelay()
    inference = normal_inference()
    inference["is_anomaly"] = True

    relay.evaluate(inference)
    relay.reset()

    assert relay.state == "GRID_CONNECTED"
