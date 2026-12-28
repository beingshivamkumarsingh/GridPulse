"""Physics-informed feature extraction for the GridPulse simulated microgrid."""
from __future__ import annotations
import numpy as np
import pandas as pd

BASE_FREQUENCY_HZ = 50.0
DANGER_FREQUENCY_HZ = 49.50

def enrich_window(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with causal rolling features; input is ordered oldest first."""
    x = frame.copy()
    required = ["frequency_hz", "voltage_v", "solar_kw", "load_kw", "thd_percent"]
    for col in required:
        if col not in x:
            raise ValueError(f"Missing telemetry column: {col}")
    x["rocof_hz_s"] = x["frequency_hz"].diff().fillna(0.0)
    x["power_deficit_kw"] = x["load_kw"] - x["solar_kw"]
    x["voltage_sag_pu"] = (230.0 - x["voltage_v"]) / 230.0
    x["frequency_volatility"] = x["frequency_hz"].rolling(10, min_periods=2).std().fillna(0.0)
    x["voltage_volatility"] = x["voltage_v"].rolling(10, min_periods=2).std().fillna(0.0)
    x["thd_delta"] = x["thd_percent"].diff().fillna(0.0)
    return x.replace([np.inf, -np.inf], 0.0).fillna(0.0)

FEATURES = [
    "frequency_hz", "voltage_v", "solar_kw", "load_kw", "thd_percent",
    "rocof_hz_s", "power_deficit_kw", "voltage_sag_pu",
    "frequency_volatility", "voltage_volatility", "thd_delta",
]
