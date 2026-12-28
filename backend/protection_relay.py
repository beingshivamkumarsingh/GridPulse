"""Deterministic simulated islanding relay decision logic."""
DANGER_FLOOR_HZ = 49.50

class ProtectionRelay:
    def __init__(self):
        self.state = "GRID_CONNECTED"

    def evaluate(self, inference):
        reasons = []
        if inference["conformal_worst_case_floor"] < DANGER_FLOOR_HZ:
            reasons.append("CONFORMAL_FREQUENCY_FLOOR_BELOW_49_50_HZ")
        if inference["is_anomaly"]:
            reasons.append("ISOLATION_FOREST_ANOMALY")
        if reasons and self.state != "ISLANDED":
            self.state = "ISLANDED"
            return True, ";".join(reasons)
        return False, "NO_TRIP"

    def reset(self):
        self.state = "GRID_CONNECTED"
