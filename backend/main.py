
from __future__ import annotations

import json
import subprocess
import sys

from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.database import (
    init_db,
    log_telemetry,
    log_breaker_event,
    recent_events,
    counts,
)

from backend.simulator import VirtualSmartMeter, VALID_SCENARIOS
from backend.ml_engine import MLEngine
from backend.protection_relay import ProtectionRelay

from backend.ingestion.parser import (
    parse_uploaded_file,
    IngestionError,
    MAX_UPLOAD_BYTES,
)

from backend.diagnostics.quality import assess_data_quality

from backend.diagnostics.anomaly import (
    detect_customer_anomalies,
)

from backend.diagnostics.transformer import (
    analyze_transformer_health,
)

from backend.forecasting.engine import forecast_customer_dataset

from backend.forecasting.load import forecast_customer_load

from backend.forecasting.renewable import forecast_customer_renewables

from backend.customer_analysis import analyze_customer_dataset


ROOT = Path(__file__).resolve().parents[1]

MODEL_FILES = [
    ROOT / "models/isolation_forest.joblib",
    ROOT / "models/frequency_forecaster.joblib",
    ROOT / "models/conformal.json",
]

history = deque(maxlen=60)
meter = VirtualSmartMeter()
relay = ProtectionRelay()

engine = None


# ---------------------------------------------------------
# APPLICATION LIFECYCLE
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine

    init_db()

    if not all(path.exists() for path in MODEL_FILES):
        subprocess.run(
            [sys.executable, str(ROOT / "backend/train.py")],
            cwd=ROOT,
            check=True,
        )

    engine = MLEngine()

    yield


app = FastAPI(
    title="GridPulse",
    version="2.0.0",
    description=(
        "Predictive grid intelligence platform with "
        "customer dataset ingestion, data quality diagnostics, "
        "electrical anomaly screening, transformer health "
        "analytics, dedicated customer load forecasting, "
        "renewable energy forecasting, and unified customer "
        "grid intelligence."
    ),
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "frontend"),
    name="static",
)


# ---------------------------------------------------------
# FRONTEND
# ---------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(ROOT / "frontend/index.html")


# ---------------------------------------------------------
# HEALTH
# ---------------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "GridPulse",
        "version": "2.0.0",
        "database": counts(),
        "models_loaded": engine is not None,
        "customer_ingestion": {
            "enabled": True,
            "supported_formats": ["csv", "xlsx", "json"],
            "max_upload_size_mb": 20,
            "persistent_upload_storage": False,
            "data_quality_diagnostics": True,
            "anomaly_detection": True,
            "transformer_health_analytics": True,
            "load_forecasting": True,
            "load_forecasting_horizons": [
                "short",
                "medium",
                "long",
            ],
            "renewable_forecasting": True,
            "renewable_forecasting_fields": [
                "solar_kw",
                "wind_kw",
            ],
            "renewable_forecasting_horizons": [
                "short",
                "medium",
                "long",
            ],
            "unified_customer_analysis": True,
            "unified_analysis_endpoint": "/api/customer/analyze",
        },
    }


# ---------------------------------------------------------
# LIVE GRID SIMULATION
# ---------------------------------------------------------

@app.get("/api/tick")
def tick():
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Models are initializing.",
        )

    raw = meter.next_tick()

    history.append(raw)

    inference = engine.predict(list(history))

    tripped, reason = relay.evaluate(inference)

    row = {
        **raw,
        **inference,
        "rocof_hz_s": 0.0,
        "breaker_state": relay.state,
        "scenario": meter.scenario,
    }

    if len(history) >= 2:
        row["rocof_hz_s"] = round(
            raw["frequency_hz"] - history[-2]["frequency_hz"],
            5,
        )

    log_telemetry(row)

    if tripped:
        log_breaker_event(
            "TRIP_TO_ISLANDED",
            reason,
            row,
        )

    return {
        **row,
        "relay_reason": reason,
        "recent_events": recent_events(12),
        "conformal_confidence": engine.calibration["confidence"],
    }


# ---------------------------------------------------------
# SCENARIO MANAGEMENT
# ---------------------------------------------------------

class ScenarioRequest(BaseModel):
    mode: str


@app.post("/api/scenario/{mode}")
def scenario(mode: str):
    if mode not in VALID_SCENARIOS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode. Choose from {sorted(VALID_SCENARIOS)}",
        )

    meter.set_scenario(mode)

    return {
        "scenario": meter.scenario,
        "status": "updated",
    }


# ---------------------------------------------------------
# SIMULATOR RESET
# ---------------------------------------------------------

@app.post("/api/reset")
def reset():
    meter.reset()
    relay.reset()
    history.clear()

    return {
        "status": "reset",
        "breaker_state": relay.state,
        "scenario": meter.scenario,
    }


# ---------------------------------------------------------
# HISTORICAL NESO EVALUATION
# ---------------------------------------------------------

@app.get("/api/real-data/evaluation")
def real_data_evaluation():
    """Return precomputed evaluation metrics for historical NESO data."""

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


# ---------------------------------------------------------
# CUSTOMER DATA UPLOAD AND ANALYSIS
# ---------------------------------------------------------

@app.post("/api/customer/upload")
async def upload_customer_dataset(
    file: UploadFile = File(...),
):
    """
    Upload and analyze an individual customer dataset.

    Processing is in memory only.

    This endpoint does not:
    - Save customer files permanently.
    - Modify NESO datasets.
    - Modify existing trained models.
    - Trigger automatic model retraining.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        dataset = parse_uploaded_file(
            filename=file.filename,
            content=content,
        )

        dataframe = dataset.dataframe

        preview_json = dataframe.head(10).to_json(
            orient="records",
            date_format="iso",
        )

        preview = json.loads(preview_json)

        numeric_dataframe = dataframe.select_dtypes(
            include="number",
        )

        if not numeric_dataframe.empty:
            statistics_json = (
                numeric_dataframe.describe()
                .round(4)
                .to_json()
            )

            numeric_summary = json.loads(statistics_json)
        else:
            numeric_summary = {}

        data_quality = assess_data_quality(
            dataframe,
            detected_fields=dataset.detected_fields,
        )

        anomaly_detection = detect_customer_anomalies(
            dataframe,
            detected_fields=dataset.detected_fields,
        )

        return {
            "status": "success",
            "message": (
                "Customer dataset uploaded and analyzed successfully."
            ),
            "dataset": dataset.metadata,
            "analysis": {
                "dataset_type": dataset.dataset_type,
                "detected_fields": dataset.detected_fields,
                "numeric_columns": list(
                    numeric_dataframe.columns
                ),
                "numeric_summary": numeric_summary,
            },
            "data_quality": data_quality,
            "anomaly_detection": anomaly_detection,
            "preview": preview,
            "processing": {
                "storage": "in_memory",
                "permanently_saved": False,
                "neso_data_modified": False,
                "models_modified": False,
                "automatic_retraining": False,
            },
        }

    except IngestionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred while "
                "processing the dataset."
            ),
        ) from exc

    finally:
        await file.close()


# ---------------------------------------------------------
# CUSTOMER-SPECIFIC FORECASTING
# ---------------------------------------------------------

@app.post("/api/customer/forecast")
async def forecast_customer_upload(
    file: UploadFile = File(...),
):
    """
    Generate statistical forecasts from an individual customer dataset.

    Processing is in memory only. No NESO or simulator models
    are reused, modified, or retrained.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        dataset = parse_uploaded_file(
            filename=file.filename,
            content=content,
        )

        result = forecast_customer_dataset(
            dataframe=dataset.dataframe,
            detected_fields=dataset.detected_fields,
        )

        return {
            "status": result["status"],
            "message": (
                "Customer-specific forecasting completed."
                if result["status"] == "completed"
                else "Customer dataset is not eligible for forecasting."
            ),
            "dataset": dataset.metadata,
            "forecasting": result,
            "processing": {
                "storage": "in_memory",
                "permanently_saved": False,
                "neso_data_modified": False,
                "models_modified": False,
                "automatic_retraining": False,
            },
        }

    except IngestionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred during "
                "customer forecasting."
            ),
        ) from exc

    finally:
        await file.close()


# ---------------------------------------------------------
# CUSTOMER-SPECIFIC LOAD FORECASTING
# ---------------------------------------------------------

@app.post("/api/customer/load-forecast")
async def forecast_customer_load_upload(
    file: UploadFile = File(...),
    horizon_profile: str = "short",
):
    """
    Generate a dedicated customer-specific electrical load forecast.

    Supported profiles: short, medium, long.

    Processing is in memory only. Existing models, NESO data,
    and simulator data are never modified or retrained.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        dataset = parse_uploaded_file(
            filename=file.filename,
            content=content,
        )

        result = forecast_customer_load(
            dataframe=dataset.dataframe,
            detected_fields=dataset.detected_fields,
            horizon_profile=horizon_profile,
        )

        return {
            "status": result["status"],
            "message": (
                "Customer-specific load forecasting completed."
                if result["status"] == "completed"
                else "Customer dataset is not eligible for load forecasting."
            ),
            "dataset": dataset.metadata,
            "forecasting": result,
            "processing": {
                "storage": "in_memory",
                "permanently_saved": False,
                "neso_data_modified": False,
                "models_modified": False,
                "automatic_retraining": False,
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except IngestionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred during "
                "customer load forecasting."
            ),
        ) from exc

    finally:
        await file.close()


# ---------------------------------------------------------
# CUSTOMER-SPECIFIC RENEWABLE ENERGY FORECASTING
# ---------------------------------------------------------

@app.post("/api/customer/renewable-forecast")
async def forecast_customer_renewable_upload(
    file: UploadFile = File(...),
    horizon_profile: str = "short",
):
    """
    Generate independent customer-specific solar and wind forecasts.

    Supported profiles: short, medium, long.

    Solar and wind are evaluated independently.
    Processing is in memory only. Existing models, NESO data,
    and simulator data are never modified or retrained.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        dataset = parse_uploaded_file(
            filename=file.filename,
            content=content,
        )

        result = forecast_customer_renewables(
            dataframe=dataset.dataframe,
            detected_fields=dataset.detected_fields,
            horizon_profile=horizon_profile,
        )

        return {
            "status": result["status"],
            "message": (
                "Customer-specific renewable forecasting completed."
                if result["status"] == "completed"
                else (
                    "Customer dataset is not eligible for renewable "
                    "forecasting."
                )
            ),
            "dataset": dataset.metadata,
            "forecasting": result,
            "processing": {
                "storage": "in_memory",
                "permanently_saved": False,
                "neso_data_modified": False,
                "models_modified": False,
                "automatic_retraining": False,
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except IngestionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred during "
                "customer renewable forecasting."
            ),
        ) from exc

    finally:
        await file.close()


# ---------------------------------------------------------
# CUSTOMER-SPECIFIC TRANSFORMER HEALTH ANALYTICS
# ---------------------------------------------------------

@app.post("/api/customer/transformer-health")
async def analyze_customer_transformer_health(
    file: UploadFile = File(...),
):
    """
    Analyze customer-specific transformer telemetry.

    Processing is in memory only.

    This endpoint does not:
    - Save customer files permanently.
    - Modify NESO datasets.
    - Modify existing trained models.
    - Trigger automatic model retraining.
    - Calculate a certified transformer health index.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        dataset = parse_uploaded_file(
            filename=file.filename,
            content=content,
        )

        transformer_health = analyze_transformer_health(
            dataframe=dataset.dataframe,
            detected_fields=dataset.detected_fields,
        )

        return {
            "status": transformer_health["status"],
            "message": (
                "Customer transformer telemetry analyzed successfully."
                if transformer_health["status"] == "completed"
                else (
                    "Insufficient transformer-specific measurements "
                    "for transformer health analytics."
                )
            ),
            "dataset": dataset.metadata,
            "transformer_health": transformer_health,
            "processing": {
                "storage": "in_memory",
                "permanently_saved": False,
                "neso_data_modified": False,
                "models_modified": False,
                "automatic_retraining": False,
            },
        }

    except IngestionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred during "
                "transformer health analysis."
            ),
        ) from exc

    finally:
        await file.close()


# ---------------------------------------------------------
# UNIFIED CUSTOMER GRID INTELLIGENCE
# ---------------------------------------------------------

@app.post("/api/customer/analyze")
async def analyze_customer_upload(
    file: UploadFile = File(...),
    horizon_profile: str = "short",
):
    """
    Run all compatible customer-specific GridPulse analyses.

    Includes:
    - Data quality diagnostics.
    - Electrical anomaly screening.
    - General forecasting eligibility.
    - Dedicated load forecasting when load_kw is available.
    - Renewable forecasting when solar_kw or wind_kw is available.
    - Transformer analytics when transformer-specific telemetry
      and transformer_id are available.

    Processing is in memory only.

    This endpoint does not:
    - Save customer files permanently.
    - Modify NESO datasets.
    - Modify simulator datasets.
    - Modify existing trained models.
    - Trigger automatic model retraining.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded file exceeds the maximum allowed size.",
            )

        dataset = parse_uploaded_file(
            filename=file.filename,
            content=content,
        )

        analysis = analyze_customer_dataset(
            dataframe=dataset.dataframe,
            detected_fields=dataset.detected_fields,
            horizon_profile=horizon_profile,
        )

        return {
            "status": analysis["status"],
            "message": analysis["message"],
            "dataset": dataset.metadata,
            "analysis": analysis,
        }

    except IngestionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred during "
                "unified customer analysis."
            ),
        ) from exc

    finally:
        await file.close()
