"""Tests for feature extraction."""

import numpy as np
import pandas as pd

from src.feature_extraction import (
    FEATURE_NAMES,
    extract_features,
    window_features,
)


def test_feature_names_stable():
    f1 = window_features(np.ones((10, 4)), fs=100)
    assert set(f1.keys()) == set(FEATURE_NAMES)


def test_window_features_finite():
    rng = np.random.default_rng(0)
    feats = window_features(rng.normal(5, 1, (64, 9)), fs=100)
    assert all(np.isfinite(v) for v in feats.values())


def test_extract_features_count_and_columns():
    rng = np.random.default_rng(0)
    csi = rng.normal(10, 1, (256, 9))
    df = extract_features(csi, window_size=64, step_size=32)
    expected = len(range(0, 256 - 64 + 1, 32))
    assert len(df) == expected
    for name in FEATURE_NAMES:
        assert name in df.columns


def test_extract_features_with_labels():
    rng = np.random.default_rng(0)
    csi = rng.normal(10, 1, (128, 9))
    labels = pd.DataFrame(
        {"n_people": [2] * 128, "x": [3.0] * 128, "y": [2.0] * 128}
    )
    df = extract_features(csi, labels=labels, window_size=64, step_size=32)
    assert (df["n_people"] == 2).all()
    assert np.allclose(df["x"], 3.0)


def test_short_signal_single_window():
    csi = np.ones((10, 5))
    df = extract_features(csi, window_size=64, step_size=32)
    assert len(df) == 1
