import numpy as np
import pandas as pd
import pytest

from backend.real_data.neso import (
    FEATURES,
    build_frequency_samples,
    load_neso_csv,
)


def make_dataset(rows=180):
    timestamps = pd.date_range(
        "2021-04-01 00:00:00",
        periods=rows,
        freq="s",
    )
    frequency = 50.0 + np.sin(np.arange(rows) / 10) * 0.05

    return pd.DataFrame({
        "dtm": timestamps,
        "f": frequency,
    })


def test_load_valid_neso_csv(tmp_path):
    df = make_dataset()
    path = tmp_path / "valid.csv"
    df.to_csv(path, index=False)

    result = load_neso_csv(path)

    assert len(result) == 180
    assert list(result.columns) == ["dtm", "f"]
    assert result["dtm"].is_monotonic_increasing


def test_loader_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_neso_csv(tmp_path / "missing.csv")


def test_loader_rejects_missing_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"timestamp": [1], "frequency": [50]}).to_csv(
        path, index=False
    )

    with pytest.raises(ValueError, match="Expected columns"):
        load_neso_csv(path)


def test_loader_rejects_duplicate_timestamps(tmp_path):
    df = make_dataset()
    df.loc[100, "dtm"] = df.loc[99, "dtm"]
    path = tmp_path / "duplicates.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate timestamps"):
        load_neso_csv(path)


def test_loader_rejects_irregular_timestamps(tmp_path):
    df = make_dataset()
    df.loc[100:, "dtm"] += pd.Timedelta(seconds=2)
    path = tmp_path / "irregular.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="continuous one-second"):
        load_neso_csv(path)


def test_loader_rejects_invalid_frequency(tmp_path):
    df = make_dataset()
    df.loc[100, "f"] = 70.0
    path = tmp_path / "invalid_frequency.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="plausibility range"):
        load_neso_csv(path)


def test_build_frequency_samples_shape_and_features():
    df = make_dataset()
    features, targets, timestamps = build_frequency_samples(df)

    assert list(features.columns) == FEATURES
    assert len(features) == len(targets)
    assert len(features) == len(timestamps)
    assert features.shape[1] == 14
    assert np.isfinite(features.to_numpy()).all()
    assert np.isfinite(targets.to_numpy()).all()


def test_build_frequency_samples_uses_future_target():
    df = make_dataset()
    features, targets, timestamps = build_frequency_samples(df)

    # First feature row corresponds to source index 60.
    # Its target is the frequency 15 seconds later, at index 75.
    expected_target = df["f"].iloc[75]

    assert features.iloc[0]["frequency_hz"] == pytest.approx(
        df["f"].iloc[60]
    )
    assert targets.iloc[0] == pytest.approx(expected_target)
    assert timestamps.iloc[0] == df["dtm"].iloc[75]


def test_build_frequency_samples_rejects_invalid_parameters():
    df = make_dataset()

    with pytest.raises(ValueError, match="must be positive"):
        build_frequency_samples(df, sample_step=0)

    with pytest.raises(ValueError, match="must be positive"):
        build_frequency_samples(df, horizon=0)
