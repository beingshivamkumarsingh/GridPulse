"""Loads trained models and performs lightweight single-tick inference."""
from pathlib import Path
import json
import joblib
import pandas as pd
from backend.grid_physics import enrich_window, FEATURES

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"

class MLEngine:
    def __init__(self):
        self.anomaly_model = joblib.load(MODEL_DIR/"isolation_forest.joblib")
        self.forecaster = joblib.load(MODEL_DIR/"frequency_forecaster.joblib")
        self.calibration = json.loads((MODEL_DIR/"conformal.json").read_text())
        self.q_hat = float(self.calibration["q_hat"])

    def predict(self, history):
        frame = enrich_window(pd.DataFrame(history))
        latest = frame.iloc[[-1]][FEATURES]
        is_anomaly = bool(self.anomaly_model.predict(latest)[0] == -1)
        predicted = float(self.forecaster.predict(latest)[0])
        return {"is_anomaly": is_anomaly, "predicted_freq_15s": predicted,
                "conformal_q_hat": self.q_hat,
                "conformal_worst_case_floor": predicted-self.q_hat}
