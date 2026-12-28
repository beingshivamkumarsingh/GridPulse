# GridPulse — Conformal Smart-Grid Blackout & Islanding Predictor

GridPulse is a CPU-only **educational microgrid digital-twin simulation**. It combines physics-informed signal features, an Isolation Forest anomaly detector, a LightGBM 15-second frequency forecaster, split conformal calibration, a deterministic simulated relay, FastAPI, and SQLite.

> **Safety boundary:** This is not a certified protection relay and must never be connected to real grid controls, breakers, inverters, batteries, or safety-critical infrastructure. Synthetic telemetry and software state transitions cannot guarantee zero blackout, prevent equipment damage, or replace grid-code-compliant protection engineering.

## Architecture

```text
  Virtual Smart Meter (1 Hz synthetic telemetry)
       | frequency / voltage / solar / load / THD
       v
  Physics Feature Extractor
  RoCoF | power deficit | voltage sag | rolling volatility
       |
       +--------------------------+
       |                          |
       v                          v
  Isolation Forest            LightGBM Regressor
  anomaly score               frequency forecast +15 s
       |                          |
       |                     Split Conformal Calibration
       |                     q_hat from held-out residuals
       |                          |
       +------------+-------------+
                    v
          Deterministic Simulated Relay
       floor < 49.50 Hz OR anomaly => ISLANDED
                    |
           +--------+--------+
           v                 v
      SQLite logs       FastAPI REST API
                             |
                     HTML/CSS/Vanilla JS
                  Chart.js + Canvas topology
```

## Algorithms and interpretation

1. **Isolation Forest:** trained on synthetic normal operating samples to flag unusual multivariate readings. Anomaly output is a model signal, not proof of a physical fault.
2. **LightGBM:** predicts synthetic grid frequency 15 seconds ahead from current/rolling features. Model performance depends on the synthetic data-generating process and is not validated against a real utility grid.
3. **Split Conformal Prediction:** trains the forecaster on one chronological partition and calibrates absolute residuals on a separate held-out partition. The lower prediction bound is `forecast - q_hat`. Under exchangeability between calibration and future examples, this yields approximately 95% marginal coverage. It is not a per-tick or worst-case guarantee; distribution shift, autocorrelation, and nonstationarity can invalidate the assumptions.
4. **Relay:** trips the simulated utility tie when the conformal lower bound falls below 49.50 Hz or Isolation Forest flags an anomaly. Reset reconnects the simulated breaker.

### Included model calibration

The bundled synthetic-data training run completed successfully with 1,530 calibration examples and `q_hat = 0.09882 Hz` (`alpha = 0.05`). Re-run `python backend/train.py` to regenerate the artifacts.

## SQLite

`gridpulse.db` is created automatically and stores:
- `telemetry_logs`: each `/api/tick` inference and telemetry record.
- `breaker_events`: every transition that trips the simulated relay.

The database is local to the running instance. Render's free web service has an ephemeral filesystem, so data can be lost on redeploy/restart and is not shared across multiple instances. For durable production history, use persistent storage (which may not be available on the free tier).

## Local run (Python 3.11 recommended)

```powershell
# From the directory containing gridpulse/
cd gridpulse
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Train and calibrate models; prints q_hat
python backend\train.py

# Start the API + frontend
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs.

If model files are absent, the FastAPI startup hook trains them automatically. Training on first boot can take longer than a typical health-check window on constrained hosts; pre-generated model files are included in this project to avoid that.

## API

- `GET /` — dashboard
- `GET /api/health` — service/model/database health
- `GET /api/tick` — advance one simulated second, infer, apply relay rule, persist telemetry, return recent events
- `POST /api/scenario/normal`
- `POST /api/scenario/cloud_cover`
- `POST /api/scenario/load_surge`
- `POST /api/scenario/harmonic_fault`
- `POST /api/reset` — reset meter and simulated breaker

Example:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/scenario/cloud_cover
Invoke-RestMethod http://127.0.0.1:8000/api/tick
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/reset
```

## GitHub deployment

1. Extract `gridpulse.zip`.
2. Open PowerShell in the extracted `gridpulse` directory.
3. Initialize and push:

```powershell
git init
git add .
git commit -m "Build GridPulse smart-grid prediction simulator"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/gridpulse.git
git push -u origin main
```

Create an empty GitHub repository named `gridpulse` first. Replace `YOUR_USERNAME` with your GitHub username.

## Render deployment (free tier, subject to provider limits)

1. Sign in at https://render.com and choose **New → Blueprint**.
2. Connect the GitHub repository containing `render.yaml`.
3. Review the `gridpulse` web service and select the Free plan.
4. Deploy. Render installs `requirements.txt` and runs `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
5. Open the generated `https://....onrender.com` URL and verify `/api/health`.

Alternatively choose **New → Web Service**, connect the repo, set:
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Plan: Free

Free services may sleep after inactivity, have limited CPU/RAM, and do not provide durable local SQLite storage. A cold start or first-time model training may take time. This project has no paid external service dependency; Render's free-tier availability and terms are controlled by Render and can change.


## Responsive dashboard update (V2)

The dashboard stylesheet now adapts across desktop, tablet, and mobile widths:
- Desktop: four metric cards and side-by-side topology / scenario panels.
- Tablet: two-column metric cards and a layout that collapses cleanly when space is limited.
- Mobile: single-column content, compact metric cards, touch-friendly scenario controls, and horizontally scrollable incident history.
- Charts and topology canvas scale to the available content width.
- Added safe-area viewport support, keyboard focus styles, semantic canvas labels, and reduced-motion handling.

No backend API, model artifact, relay rule, or database schema was changed in this responsive update. The dashboard still depends on Chart.js from its CDN, so the chart requires an internet connection to load.
