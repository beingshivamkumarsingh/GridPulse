"""Generate synthetic grid data, train CPU models, and calibrate split conformal."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from lightgbm import LGBMRegressor
from backend.grid_physics import enrich_window, FEATURES

MODEL_DIR = ROOT / "models"
RNG = np.random.default_rng(20261228)

def generate_data(n=9000):
    t = np.arange(n)
    scenario = np.full(n, "normal", dtype=object)
    solar = 55 + 5*np.sin(t/500) + RNG.normal(0, 1.2, n)
    load = 48 + 4*np.sin(t/300) + RNG.normal(0, 1.5, n)
    voltage = 230 + RNG.normal(0, 1.0, n)
    thd = np.clip(2.0 + RNG.normal(0, .25, n), .8, 3.5)
    # Repeating event windows provide multiple operating regimes.
    for start in range(500, n-30, 1100):
        kind = (start // 1100) % 3
        end = min(start+90, n)
        if kind == 0:
            scenario[start:end] = "cloud_cover"
            solar[start:end] *= np.linspace(1.0, .25, end-start)
        elif kind == 1:
            scenario[start:end] = "load_surge"
            load[start:end] += 25
        else:
            scenario[start:end] = "harmonic_fault"
            thd[start:end] += 7
            voltage[start:end] -= 7
    deficit = load - solar
    freq = 50.0 - .010*deficit + RNG.normal(0, .035, n)
    # Dynamic recovery and event response; keep data physically plausible.
    freq = np.clip(freq, 48.7, 50.4)
    voltage = np.clip(voltage - np.maximum(deficit-5, 0)*.035, 190, 240)
    raw = pd.DataFrame(dict(frequency_hz=freq, voltage_v=voltage, solar_kw=np.clip(solar,0,80),
                            load_kw=np.clip(load,10,110), thd_percent=thd))
    features = enrich_window(raw)
    # Target approximates a 15-second ahead response with a simple inertia/recovery model.
    future = np.empty(n)
    for i in range(n):
        j = min(i+15, n-1)
        future[i] = freq[j] + RNG.normal(0, .012)
    return features, scenario, future

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    x, scenario, y = generate_data()
    # Chronological train/calibration/test split; conformal residuals are held out.
    n = len(x); train_end = int(n*.65); cal_end = int(n*.82)
    normal_train = (scenario[:train_end] == "normal")
    anomaly = IsolationForest(n_estimators=100, contamination=0.035,
                              random_state=42, n_jobs=1)
    anomaly.fit(x.loc[:train_end-1, FEATURES][normal_train])
    reg = LGBMRegressor(n_estimators=180, max_depth=5, num_leaves=15,
                        learning_rate=.045, subsample=.9, colsample_bytree=.9,
                        reg_lambda=1.0, random_state=42, n_jobs=1, verbosity=-1)
    reg.fit(x.loc[:train_end-1, FEATURES], y[:train_end])
    cal_pred = reg.predict(x.iloc[train_end:cal_end][FEATURES])
    residuals = np.abs(y[train_end:cal_end] - cal_pred)
    alpha = .05
    # Finite-sample split-conformal quantile (ceil((n+1)*(1-alpha))/n).
    rank = min(len(residuals), int(np.ceil((len(residuals)+1)*(1-alpha))))
    q_hat = float(np.sort(residuals)[rank-1])
    joblib.dump(anomaly, MODEL_DIR/"isolation_forest.joblib")
    joblib.dump(reg, MODEL_DIR/"frequency_forecaster.joblib")
    with open(MODEL_DIR/"conformal.json","w",encoding="utf-8") as f:
        json.dump({"alpha":alpha,"confidence":1-alpha,"q_hat":q_hat,
                   "calibration_samples":len(residuals),
                   "method":"absolute-residual split conformal; marginal under exchangeability"},
                  f, indent=2)
    print(f"Training complete. Calibration samples={len(residuals)}, alpha={alpha:.2f}, q_hat={q_hat:.5f} Hz")
    print(f"Models saved to: {MODEL_DIR}")

if __name__ == "__main__":
    main()
