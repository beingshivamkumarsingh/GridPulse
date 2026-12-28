"""Load and prepare historical NESO frequency observations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "frequency_hz",
    "lag_1s",
    "lag_5s",
    "lag_10s",
    "lag_15s",
    "lag_30s",
    "lag_60s",
    "mean_5s",
    "mean_15s",
    "mean_60s",
    "std_15s",
    "std_60s",
    "rocof_1s",
    "rocof_5s",
]

HORIZON_SECONDS = 15
SAMPLE_STEP_SECONDS = 5


def load_neso_csv(path: str | Path) -> pd.DataFrame:
    """Load NESO CSV and validate its one-second frequency observations."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"NESO dataset not found: {path}")

    df = pd.read_csv(path)

    required = {"dtm", "f"}
    if not required.issubset(df.columns):
        raise ValueError(f"Expected columns {required}; received {set(df.columns)}")

    df = df[["dtm", "f"]].copy()
    df["dtm"] = pd.to_datetime(df["dtm"], errors="coerce")
    df["f"] = pd.to_numeric(df["f"], errors="coerce")

    if df["dtm"].isna().any():
        raise ValueError("Dataset contains invalid timestamps.")

    if df["f"].isna().any():
        raise ValueError("Dataset contains missing or non-numeric frequency values.")

    if not np.isfinite(df["f"].to_numpy()).all():
        raise ValueError("Dataset contains infinite frequency values.")

    df = df.sort_values("dtm").reset_index(drop=True)

    if df["dtm"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    if len(df) < 120:
        raise ValueError("Dataset is too small for 60-second features.")

    differences = df["dtm"].diff().dropna()

    if not (differences == pd.Timedelta(seconds=1)).all():
        raise ValueError(
            "Expected continuous one-second observations. "
            "Missing or irregular timestamps were detected."
        )

    if not df["f"].between(45.0, 55.0).all():
        raise ValueError("Frequency contains values outside the configured plausibility range.")

    return df


def build_frequency_samples(
    df: pd.DataFrame,
    sample_step: int = SAMPLE_STEP_SECONDS,
    horizon: int = HORIZON_SECONDS,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build causal frequency-only features and a future frequency target.

    Features at time t predict frequency at t + horizon.
    Rows are sampled every five seconds to control memory and training time.
    """
    if sample_step < 1 or horizon < 1:
        raise ValueError("sample_step and horizon must be positive.")

    frequency = df["f"].astype("float32")
    n = len(df)

    # Rolling features use only current and previous observations.
    rolling_5 = frequency.rolling(5, min_periods=5).mean()
    rolling_15 = frequency.rolling(15, min_periods=15).mean()
    rolling_60 = frequency.rolling(60, min_periods=60).mean()
    std_15 = frequency.rolling(15, min_periods=15).std()
    std_60 = frequency.rolling(60, min_periods=60).std()

    # Begin only after the complete 60-second lookback is available.
    indices = np.arange(60, n - horizon, sample_step)

    values = frequency.to_numpy()

    features = pd.DataFrame({
        "frequency_hz": values[indices],
        "lag_1s": values[indices - 1],
        "lag_5s": values[indices - 5],
        "lag_10s": values[indices - 10],
        "lag_15s": values[indices - 15],
        "lag_30s": values[indices - 30],
        "lag_60s": values[indices - 60],
        "mean_5s": rolling_5.to_numpy()[indices],
        "mean_15s": rolling_15.to_numpy()[indices],
        "mean_60s": rolling_60.to_numpy()[indices],
        "std_15s": std_15.to_numpy()[indices],
        "std_60s": std_60.to_numpy()[indices],
        "rocof_1s": values[indices] - values[indices - 1],
        "rocof_5s": (values[indices] - values[indices - 5]) / 5.0,
    })

    targets = pd.Series(
        values[indices + horizon],
        name="target_frequency_hz",
        dtype="float32",
    )

    timestamps = df["dtm"].iloc[indices + horizon].reset_index(drop=True)

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Non-finite values found in generated features.")

    return features[FEATURES], targets, timestamps
