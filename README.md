# ⚡ GridPulse
### Predictive Grid Intelligence & Digital Twin Platform

**Physics-informed simulation · Machine learning · Uncertainty quantification · Customer energy analytics**

[![Live Demo](https://img.shields.io/badge/Live-Demo-success)](https://gridpulse-ab8i.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![Deployment](https://img.shields.io/badge/Deployment-Render-purple)](https://render.com/)

**Live application:** https://gridpulse-ab8i.onrender.com
**GitHub repository:** https://github.com/beingshivamkumarsingh/GridPulse

---

## 1. Overview

GridPulse is a predictive smart-grid intelligence platform that combines a physics-informed digital-twin simulation, machine-learning forecasting, anomaly detection, conformal uncertainty estimation, historical grid-frequency evaluation, and customer-specific energy analytics.

The platform explores how AI and data-driven techniques can help understand grid behaviour, forecast frequency changes, assess uncertainty, and analyze customer energy datasets.

Rather than presenting only predictions, GridPulse combines simulation, model evaluation, customer analytics, and backend engineering into one application.

### Core capabilities

- Smart-grid digital-twin simulation.
- Machine-learning frequency forecasting.
- Isolation Forest anomaly detection.
- Conformal prediction intervals.
- Simulated protection-relay decision logic.
- Historical NESO frequency-data evaluation.
- Customer load and renewable forecasting.
- Transformer-condition analytics.
- Customer registration and authentication.
- Customer workspaces and dataset metadata management.
- REST APIs and interactive dashboard.

> **Important:** GridPulse is an educational and analytical digital-twin platform. It is not a certified grid-protection, SCADA, or real-time grid-control system.

---

## 2. System Architecture

```text
                    GRIDPULSE PLATFORM
                           |
             +-------------+-------------+
             |                           |
       DIGITAL TWIN               CUSTOMER PLATFORM
             |                           |
     Virtual Smart Meter          Authentication
             |                           |
     Physics Features              Workspaces
             |                           |
     Scenario Simulation           Dataset Upload
             |                           |
             +-------------+-------------+
                           |
                   INTELLIGENCE LAYER
                           |
          +----------------+----------------+
          |                |                |
       LightGBM       Isolation Forest   Conformal
      Forecasting      Anomaly Model    Prediction
          |                |                |
          +----------------+----------------+
                           |
                    EVALUATION LAYER
                           |
                 Historical NESO Data
                           |
                    Dashboard / APIs
```

### Backend

- FastAPI application.
- Modular simulation and forecasting components.
- Customer authentication and workspace management.
- SQLite/PostgreSQL-compatible database adapter.
- Dataset metadata and analysis workflows.

### Frontend

- HTML, CSS, and vanilla JavaScript.
- Responsive monitoring dashboard.
- Interactive charts and simulation controls.
- Customer registration and sign-in.
- Customer dataset analysis interface.

---

## 3. Digital Twin and Simulation

GridPulse simulates a 50 Hz smart-grid environment.

The simulation includes:

- Virtual smart-meter telemetry.
- Frequency and voltage monitoring.
- Solar generation and load signals.
- Total harmonic distortion indicators.
- Rate of Change of Frequency (RoCoF).
- Physics-informed signal features.
- Simulated relay state transitions.
- Historical event tracking.

### Available scenarios

| Scenario | Description |
|---|---|
| Normal | Baseline grid operation |
| Cloud cover | Simulated reduction in solar generation |
| Load surge | Simulated demand increase |
| Harmonic fault | Simulated harmonic disturbance |

The simulated relay uses a deterministic rule involving the conformal lower frequency bound and anomaly detection.

These transitions are software simulations, not certified electrical protection actions.

---

## 4. Machine Learning and Predictive Intelligence

### LightGBM frequency forecasting

LightGBM predicts short-term grid frequency using engineered telemetry and signal features.

The platform displays a 15-second frequency forecast.

### Isolation Forest

An unsupervised anomaly detector identifies unusual patterns in simulated telemetry.

An anomaly score is a model output, not proof of a physical grid fault.

### Conformal prediction

GridPulse uses split conformal calibration to estimate prediction uncertainty.

The process:

1. Train a forecasting model.
2. Calculate residuals on a separate calibration partition.
3. Estimate the conformal quantile.
4. Construct a prediction interval around the forecast.

The lower bound is calculated as:

`forecast - q_hat`

The calibration target is 95% marginal coverage under the relevant exchangeability assumptions.

Coverage is not guaranteed under arbitrary distribution shifts, temporal dependence, or nonstationary operating conditions.

---

## 5. NESO Historical Real-World Evaluation

GridPulse includes an evaluation workflow using historical frequency observations from the UK National Energy System Operator (NESO).

### Dataset characteristics

| Property | Value |
|---|---|
| Source | NESO |
| Period | April 2021 |
| Sampling frequency | 1 second |
| Observations | 2,592,000 |
| Evaluation samples | 77,758 |

### Recorded evaluation results

| Metric | LightGBM / Evaluation |
|---|---:|
| LightGBM MAE | 0.01271 Hz |
| Persistence MAE | 0.01324 Hz |
| LightGBM RMSE | 0.01696 Hz |
| Empirical interval coverage | 93.98% |
| Target coverage | 95% |
| Mean interval width | 0.06179 Hz |

The persistence model provides a baseline for comparison.

**Interpretation:** These metrics represent a historical evaluation on a specific dataset. They do not establish live-grid performance, generalization to other grid operators, or operational safety.

---

## 6. Customer Energy Intelligence

GridPulse provides customer-specific data analysis through dedicated API workflows.

### Dataset upload

Supported formats:

- CSV
- XLSX
- JSON

The upload pipeline includes data validation and analysis eligibility checks.

### Customer analysis modules

| Module | Capability |
|---|---|
| Data quality | Validate dataset structure and values |
| Anomaly detection | Identify unusual observations |
| Load forecasting | Estimate future electricity demand |
| Renewable forecasting | Analyze solar and wind generation |
| Transformer assessment | Analyze supplied transformer-condition indicators |
| Unified analysis | Execute applicable customer analysis modules |

### Forecasting horizons

Customer forecasting supports short-, medium-, and long-term horizons:

- 5 minutes
- 15 minutes
- 30 minutes

Forecasting results depend on the quality, sampling frequency, and characteristics of uploaded data.

Transformer assessment results are analytical indicators, not certified equipment health indices.

---

## 7. Customer Authentication and Workspaces

GridPulse includes a customer account and workspace layer.

### Authentication

- Customer registration.
- Customer login and logout.
- Argon2id password hashing.
- Bearer-token authentication.
- Hashed token storage.
- Token expiration and revocation.
- Authentication rate limiting.
- HMAC-based rate-limit bucket identifiers.

### Workspace management

- Create and retrieve customer workspaces.
- Activate or deactivate workspaces.
- Register dataset metadata.
- Associate datasets with workspaces.
- Enforce workspace ownership in customer operations.

Dataset metadata registration is distinct from permanent raw-file storage.

Workspace isolation is implemented at the application and database-access level; production security should also be independently tested.

---

## 8. Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Machine learning | LightGBM, scikit-learn |
| Data processing | NumPy, Pandas, SciPy |
| Uncertainty estimation | Split conformal prediction |
| Database | SQLite, SQLAlchemy |
| PostgreSQL support | psycopg |
| Authentication | Argon2id, bearer tokens, HMAC |
| Testing | Pytest |
| Version control | Git and GitHub |
| Deployment | Render |
| Containerization | Docker |

---

## 9. Local Installation

### Prerequisites

- Python 3.11
- Git
- PowerShell or another terminal

### Step 1: Clone the repository

```powershell
git clone https://github.com/beingshivamkumarsingh/GridPulse.git
cd GridPulse
```

### Step 2: Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Configure the authentication secret

Generate a unique secret locally:

```powershell
$env:GRIDPULSE_RATE_LIMIT_SECRET = (python -c "import secrets; print(secrets.token_urlsafe(48))")
```

The secret must contain at least 32 UTF-8 bytes.

Keep the secret private and stable across application restarts.

### Step 5: Start the application

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open:

- Dashboard: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/api/health

Model artifacts are included in the project. The training script can also be executed separately when regenerating model artifacts:

```powershell
python backend\train.py
```

---

## 10. Environment Configuration

| Variable | Purpose |
|---|---|
| `GRIDPULSE_DB` | SQLite database path |
| `GRIDPULSE_DATABASE_URL` | Database connection URL |
| `GRIDPULSE_RATE_LIMIT_SECRET` | HMAC secret for authentication rate-limit buckets |

Never commit credentials, access tokens, or production secrets.

For production deployments, configure secrets using the hosting provider's environment settings.

---

## 11. API Overview

The application exposes REST endpoints through FastAPI.

### Authentication

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/auth/register` | Register customer |
| POST | `/api/auth/login` | Authenticate customer |
| GET | `/api/auth/me` | Get authenticated customer |
| POST | `/api/auth/logout` | Revoke customer session |

### Simulation

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Application health |
| `GET /api/tick` | Advance simulation and obtain telemetry |
| `POST /api/scenario/normal` | Normal scenario |
| `POST /api/scenario/cloud_cover` | Cloud-cover scenario |
| `POST /api/scenario/load_surge` | Load-surge scenario |
| `POST /api/scenario/harmonic_fault` | Harmonic-fault scenario |
| `POST /api/reset` | Reset simulation |

### Customer analytics

| Endpoint | Purpose |
|---|---|
| `/api/customer/upload` | Upload customer dataset |
| `/api/customer/analyze` | Unified customer analysis |
| `/api/customer/forecast` | Customer forecasting |
| `/api/customer/load-forecast` | Load forecasting |
| `/api/customer/renewable-forecast` | Renewable forecasting |
| `/api/customer/transformer-health` | Transformer assessment |
| `/api/real-data/evaluation` | Historical NESO evaluation |

Workspace operations are exposed through `/api/workspaces`.

For exact request and response schemas, consult the live OpenAPI documentation:

https://gridpulse-ab8i.onrender.com/docs

---

## 12. Testing and Validation

Run the complete automated test suite:

```powershell
python -m pytest -q
```

Additional validation:

```powershell
python -m py_compile backend\main.py backend\database.py backend\db_adapter.py tests\test_api.py

python -m pip check

node --check frontend\app.js

git diff --check
```

### Latest recorded test results

| Check | Recorded result |
|---|---|
| Automated tests | 234 passed |
| Python compilation | Passed |
| Dependency validation | Passed |
| JavaScript syntax | Passed |
| Git diff validation | Passed |

These results represent the latest recorded validation snapshot and should be rerun after code changes.

---

## 13. Deployment

GridPulse is deployed on Render.

**Live application:** https://gridpulse-ab8i.onrender.com

### Render service configuration

Start command:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

Health-check endpoint:

```text
/api/health
```

Production configuration should include:

- A stable `GRIDPULSE_RATE_LIMIT_SECRET`.
- A correctly configured database.
- Persistent database storage.
- Secure environment variables.
- Backup and recovery procedures.
- Application monitoring.

The database adapter supports SQLite and PostgreSQL. A live PostgreSQL integration test has not yet been established as part of the recorded validation.

**Storage note:** Render free web services have ephemeral local filesystems. SQLite data stored only on that filesystem can be lost when instances are replaced or restarted. Configure an appropriate persistent database before relying on production customer data.

---

## 14. Limitations and Safety

GridPulse is a predictive digital-twin and learning-validation platform.

It is not:

- A certified SCADA system.
- A certified protection relay.
- A real-time grid-control system.
- A substitute for electrical engineering judgement.
- A guarantee of blackout prevention or equipment protection.

The simulation and relay behaviour are educational and analytical.

Historical NESO evaluation does not establish performance on other grids or guarantee real-world safety.

Customer forecasts and transformer assessments should be independently validated before operational use.

---

## 15. Future Improvements

Potential engineering improvements include:

- Live PostgreSQL integration testing.
- Production backup and recovery verification.
- Expanded model monitoring and drift detection.
- Additional historical grid datasets.
- Improved forecast explainability.
- Broader integration and security testing.
- Production observability and monitoring.

---

## Project Summary

GridPulse brings together:

**Digital Twins + Machine Learning + Conformal Prediction + Real-World Evaluation + Customer Analytics + Secure Backend Engineering**

The project demonstrates an end-to-end applied AI engineering workflow, from simulation and model development to customer-facing analytics, API development, testing, and cloud deployment.

**GridPulse — Predictive intelligence for a more understandable and resilient energy future.**
