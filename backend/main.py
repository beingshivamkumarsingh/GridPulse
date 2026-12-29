
from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time

from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Depends,
    Request,
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.database import (
    init_db,
    log_telemetry,
    log_breaker_event,
    recent_events,
    counts,
    create_workspace,
    get_workspace,
    list_workspaces,
    set_workspace_status,
    register_customer_dataset,
    list_customer_datasets,
    create_customer_user,
    get_customer_user_by_email,
    verify_customer_password,
    create_auth_token,
    get_user_by_auth_token,
    revoke_auth_token,
    consume_auth_rate_limit,
    get_auth_rate_limit_status,
    cleanup_auth_rate_limits,
)

from backend.db_adapter import dispose_engine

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


logger = logging.getLogger(__name__)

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
# AUTHENTICATION RATE LIMIT CONFIGURATION
# ---------------------------------------------------------

# Login requests from one client IP:
# 5 requests per 60 seconds.
AUTH_LOGIN_IP_LIMIT = 5
AUTH_LOGIN_IP_WINDOW = 60

# Failed login attempts against one normalized email:
# 10 failed attempts per 15 minutes.
AUTH_LOGIN_EMAIL_LIMIT = 10
AUTH_LOGIN_EMAIL_WINDOW = 15 * 60

# Registration requests from one client IP:
# 3 requests per hour.
AUTH_REGISTER_IP_LIMIT = 3
AUTH_REGISTER_IP_WINDOW = 60 * 60

# Run expired rate-limit record cleanup at most once
# every five minutes per application process.
_AUTH_CLEANUP_INTERVAL = 300

_auth_cleanup_lock = threading.Lock()
_last_auth_cleanup = 0.0


# ---------------------------------------------------------
# APPLICATION LIFECYCLE
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine

    try:
        init_db()

        if not all(path.exists() for path in MODEL_FILES):
            subprocess.run(
                [sys.executable, str(ROOT / "backend/train.py")],
                cwd=ROOT,
                check=True,
            )

        engine = MLEngine()

        yield

    finally:
        dispose_engine()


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
# AUTHENTICATION RATE LIMIT HELPERS
# ---------------------------------------------------------

def get_auth_client_ip(request: Request) -> str:
    """Return the direct ASGI client address.

    Forwarded headers are intentionally not trusted here.
    They require an explicitly configured trusted proxy chain.
    """

    if request.client is None:
        return "unknown"

    return request.client.host or "unknown"


def enforce_auth_rate_limit(
    scope: str,
    identifier: str,
    limit: int,
    window_seconds: int,
) -> None:
    """Consume an authentication rate-limit attempt.

    The database operation is atomic and supports SQLite
    and PostgreSQL through the existing database adapter.

    Periodic cleanup is best-effort: cleanup failures are logged
    but cannot interrupt authentication requests.
    """

    global _last_auth_cleanup

    result = consume_auth_rate_limit(
        scope=scope,
        identifier=identifier,
        limit=limit,
        window_seconds=window_seconds,
    )

    # Expired buckets are cleaned periodically rather than
    # executing a DELETE statement for every authentication request.
    now = time.monotonic()

    if now - _last_auth_cleanup >= _AUTH_CLEANUP_INTERVAL:
        if _auth_cleanup_lock.acquire(blocking=False):
            try:
                now = time.monotonic()

                if now - _last_auth_cleanup >= _AUTH_CLEANUP_INTERVAL:
                    try:
                        cleanup_auth_rate_limits()

                    except Exception:
                        logger.exception(
                            "Authentication rate-limit cleanup failed."
                        )

                    finally:
                        # Avoid attempting cleanup on every request
                        # if the cleanup operation repeatedly fails.
                        _last_auth_cleanup = now

            finally:
                _auth_cleanup_lock.release()

    if not result["allowed"]:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later.",
            headers={
                "Retry-After": str(result["retry_after"]),
            },
        )


def enforce_failed_login_email_limit(email: str) -> None:
    """Consume one failed login attempt for a normalized email."""

    normalized_email = email.strip().lower()

    # Avoid an empty identifier if the client submits a blank email.
    if not normalized_email:
        normalized_email = "<empty>"

    enforce_auth_rate_limit(
        scope="login_failed_email",
        identifier=normalized_email,
        limit=AUTH_LOGIN_EMAIL_LIMIT,
        window_seconds=AUTH_LOGIN_EMAIL_WINDOW,
    )


def check_failed_login_email_lockout(email: str) -> None:
    """Check the email lockout without consuming another attempt.

    This is deliberately performed before Argon2 password verification.
    Once the failed-attempt threshold is reached, even a correct
    password is blocked until the fixed rate-limit window expires.
    """

    normalized_email = email.strip().lower()

    if not normalized_email:
        normalized_email = "<empty>"

    result = get_auth_rate_limit_status(
        scope="login_failed_email",
        identifier=normalized_email,
        limit=AUTH_LOGIN_EMAIL_LIMIT,
        window_seconds=AUTH_LOGIN_EMAIL_WINDOW,
    )

    if not result["allowed"]:
        raise HTTPException(
            status_code=429,
            detail=(
                "Too many failed login attempts. "
                "Please try again later."
            ),
            headers={
                "Retry-After": str(result["retry_after"]),
            },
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
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Service not ready.",
        )

    # Verify database connectivity without exposing internal row counts.
    counts()

    return {
        "status": "ok",
        "service": "GridPulse",
        "version": "2.0.0",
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
# CUSTOMER AUTHENTICATION MODELS
# ---------------------------------------------------------

bearer_scheme = HTTPBearer(auto_error=False)


class CustomerRegisterRequest(BaseModel):
    email: str
    password: str


class CustomerLoginRequest(BaseModel):
    email: str
    password: str


# ---------------------------------------------------------
# CUSTOMER AUTHENTICATION DEPENDENCY
# ---------------------------------------------------------

def get_current_customer(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
):
    """Resolve an authenticated customer from a valid bearer token."""

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user_by_auth_token(credentials.credentials)

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


# ---------------------------------------------------------
# CUSTOMER DATA UPLOAD AND ANALYSIS
# ---------------------------------------------------------

@app.post(
    "/api/customer/upload",
    dependencies=[Depends(get_current_customer)],
)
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

@app.post(
    "/api/customer/forecast",
    dependencies=[Depends(get_current_customer)],
)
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

@app.post(
    "/api/customer/load-forecast",
    dependencies=[Depends(get_current_customer)],
)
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

@app.post(
    "/api/customer/renewable-forecast",
    dependencies=[Depends(get_current_customer)],
)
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

@app.post(
    "/api/customer/transformer-health",
    dependencies=[Depends(get_current_customer)],
)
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

@app.post(
    "/api/customer/analyze",
    dependencies=[Depends(get_current_customer)],
)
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


# ---------------------------------------------------------
# CUSTOMER AUTHENTICATION
# ---------------------------------------------------------

@app.post("/api/auth/register", status_code=201)
def api_register_customer(
    request: CustomerRegisterRequest,
    http_request: Request,
):
    """Register a customer with IP-based rate limiting."""

    # Every registration attempt counts, including invalid
    # passwords and duplicate email addresses.
    enforce_auth_rate_limit(
        scope="register_ip",
        identifier=get_auth_client_ip(http_request),
        limit=AUTH_REGISTER_IP_LIMIT,
        window_seconds=AUTH_REGISTER_IP_WINDOW,
    )

    try:
        user = create_customer_user(
            email=request.email,
            password=request.password,
        )

        token = create_auth_token(user["user_id"])

        return {
            "status": "registered",
            "user": user,
            **token,
        }

    except ValueError as exc:
        message = str(exc)

        status_code = (
            409 if "already exists" in message else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc


@app.post("/api/auth/login")
def api_login_customer(
    request: CustomerLoginRequest,
    http_request: Request,
):
    """Authenticate a customer with IP and failed-email limits."""

    # Count every login request against the client IP.
    # This limits expensive password-verification operations.
    enforce_auth_rate_limit(
        scope="login_ip",
        identifier=get_auth_client_ip(http_request),
        limit=AUTH_LOGIN_IP_LIMIT,
        window_seconds=AUTH_LOGIN_IP_WINDOW,
    )

    # Check the email lockout before account lookup and Argon2.
    # No password verification is performed while locked out.
    check_failed_login_email_lockout(request.email)

    user = get_customer_user_by_email(request.email)

    password_valid = (
        user is not None
        and verify_customer_password(
            user["password_hash"],
            request.password,
        )
    )

    if not password_valid:
        # The failed attempt that reaches the threshold still
        # returns 401. The next request receives 429.
        enforce_failed_login_email_limit(request.email)

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_auth_token(user["user_id"])

    return {
        "status": "authenticated",
        "user": {
            "user_id": user["user_id"],
            "email": user["email"],
            "created_at": user["created_at"],
        },
        **token,
    }


@app.get("/api/auth/me")
def api_get_current_customer(
    current_user: dict = Depends(get_current_customer),
):
    return {"user": current_user}


@app.post("/api/auth/logout")
def api_logout_customer(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    current_user: dict = Depends(get_current_customer),
):
    # The dependency above validates this token before revocation.
    revoked = revoke_auth_token(credentials.credentials)

    if not revoked:
        raise HTTPException(
            status_code=401,
            detail="Authentication token is no longer valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {"status": "logged_out"}


# ---------------------------------------------------------
# CUSTOMER WORKSPACES
# ---------------------------------------------------------

class WorkspaceCreateRequest(BaseModel):
    name: str


class WorkspaceStatusRequest(BaseModel):
    status: str


@app.post("/api/workspaces", status_code=201)
def api_create_workspace(
    request: WorkspaceCreateRequest,
    current_user: dict = Depends(get_current_customer),
):
    try:
        return {
            "status": "created",
            "workspace": create_workspace(
                request.name,
                current_user["user_id"],
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.get("/api/workspaces")
def api_list_workspaces(
    current_user: dict = Depends(get_current_customer),
):
    return {
        "workspaces": list_workspaces(current_user["user_id"]),
    }


@app.get("/api/workspaces/{workspace_id}")
def api_get_workspace(
    workspace_id: str,
    current_user: dict = Depends(get_current_customer),
):
    workspace = get_workspace(
        workspace_id,
        current_user["user_id"],
    )

    if workspace is None:
        raise HTTPException(
            status_code=404,
            detail="Workspace does not exist.",
        )

    return {"workspace": workspace}


@app.patch("/api/workspaces/{workspace_id}/status")
def api_update_workspace_status(
    workspace_id: str,
    request: WorkspaceStatusRequest,
    current_user: dict = Depends(get_current_customer),
):
    try:
        updated = set_workspace_status(
            workspace_id,
            request.status,
            current_user["user_id"],
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Workspace does not exist.",
        )

    return {
        "status": "updated",
        "workspace": get_workspace(
            workspace_id,
            current_user["user_id"],
        ),
    }


@app.get("/api/workspaces/{workspace_id}/datasets")
def api_list_workspace_datasets(
    workspace_id: str,
    current_user: dict = Depends(get_current_customer),
):
    try:
        datasets = list_customer_datasets(
            workspace_id,
            current_user["user_id"],
        )

    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Workspace does not exist.",
        )

    return {
        "workspace_id": workspace_id,
        "count": len(datasets),
        "datasets": datasets,
    }


@app.post("/api/workspaces/{workspace_id}/analyze")
async def api_analyze_workspace_upload(
    workspace_id: str,
    file: UploadFile = File(...),
    horizon_profile: str = "short",
    current_user: dict = Depends(get_current_customer),
):
    try:
        workspace = get_workspace(
            workspace_id,
            current_user["user_id"],
        )

        if workspace is None:
            raise HTTPException(
                status_code=404,
                detail="Workspace does not exist.",
            )

        if workspace["status"] != "active":
            raise HTTPException(
                status_code=409,
                detail="Cannot upload datasets to an inactive workspace.",
            )

        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="A filename is required.",
            )

        file_format = Path(file.filename).suffix.lower().lstrip(".")

        if file_format not in {"csv", "xlsx", "json"}:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file format. Use CSV, XLSX, or JSON.",
            )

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

        registered_dataset = register_customer_dataset(
            workspace_id=workspace_id,
            filename=file.filename,
            file_format=file_format,
            row_count=len(dataset.dataframe),
            column_count=len(dataset.dataframe.columns),
            file_size_bytes=len(content),
            owner_user_id=current_user["user_id"],
        )

        return {
            "status": analysis["status"],
            "message": analysis["message"],
            "workspace": {
                "workspace_id": workspace_id,
                "name": workspace["name"],
            },
            "dataset": dataset.metadata,
            "registration": registered_dataset,
            "analysis": analysis,
            "storage": "metadata_only",
            "file_contents_permanently_saved": False,
            "model_retraining_triggered": False,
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
        logger.exception(
            "Unexpected error during workspace analysis"
        )

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during workspace analysis.",
        ) from exc

    finally:
        await file.close()
