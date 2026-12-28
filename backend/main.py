from __future__ import annotations
from collections import deque
from pathlib import Path
from contextlib import asynccontextmanager
import subprocess, sys
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from backend.database import init_db, log_telemetry, log_breaker_event, recent_events, counts
from backend.simulator import VirtualSmartMeter, VALID_SCENARIOS
from backend.ml_engine import MLEngine
from backend.protection_relay import ProtectionRelay

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = [ROOT/"models/isolation_forest.joblib", ROOT/"models/frequency_forecaster.joblib", ROOT/"models/conformal.json"]
history = deque(maxlen=60)
meter = VirtualSmartMeter()
relay = ProtectionRelay()
engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    init_db()
    if not all(p.exists() for p in MODEL_FILES):
        subprocess.run([sys.executable, str(ROOT/"backend/train.py")], cwd=ROOT, check=True)
    engine = MLEngine()
    yield

app = FastAPI(title="GridPulse", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT/"frontend"), name="static")

@app.get("/")
def index():
    return FileResponse(ROOT/"frontend/index.html")

@app.get("/api/health")
def health():
    return {"status":"ok","service":"GridPulse","database":counts(),"models_loaded":engine is not None}

@app.get("/api/tick")
def tick():
    if engine is None:
        raise HTTPException(503,"Models are initializing")
    raw = meter.next_tick()
    history.append(raw)
    # Keep a minimum warm-up history; causal feature extractor handles short windows.
    inference = engine.predict(list(history))
    tripped, reason = relay.evaluate(inference)
    row = {**raw, **inference, "rocof_hz_s":0.0, "breaker_state":relay.state, "scenario":meter.scenario}
    if len(history) >= 2:
        row["rocof_hz_s"] = round(raw["frequency_hz"]-history[-2]["frequency_hz"],5)
    log_telemetry(row)
    if tripped:
        log_breaker_event("TRIP_TO_ISLANDED", reason, row)
    return {**row, "relay_reason":reason, "recent_events":recent_events(12),
            "conformal_confidence":engine.calibration["confidence"]}

class ScenarioRequest(BaseModel):
    mode: str

@app.post("/api/scenario/{mode}")
def scenario(mode: str):
    if mode not in VALID_SCENARIOS:
        raise HTTPException(400, f"Invalid mode. Choose from {sorted(VALID_SCENARIOS)}")
    meter.set_scenario(mode)
    return {"scenario":meter.scenario,"status":"updated"}

@app.post("/api/reset")
def reset():
    meter.reset()
    relay.reset()
    history.clear()
    return {"status":"reset","breaker_state":relay.state,"scenario":meter.scenario}



@app.get("/api/real-data/evaluation")
def real_data_evaluation():
    """Return precomputed evaluation metrics for historical NESO data."""
    import json

    evaluation_file = ROOT / "models" / "neso" / "evaluation.json"

    if not evaluation_file.exists():
        raise HTTPException(
            status_code=503,
            detail="Historical NESO evaluation artifact is unavailable.",
        )

    try:
        with evaluation_file.open("r", encoding="utf-8") as file:
            evaluation = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not read historical evaluation artifact.",
        ) from exc

    return evaluation
