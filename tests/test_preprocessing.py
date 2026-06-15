"""Tests for signal preprocessing & noise removal."""

import numpy as np

from src.preprocessing import (
    CSIPreprocessor,
    butter_lowpass,
    hampel_filter,
    remove_dc,
)


def test_hampel_removes_outlier():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 0.5, (200, 3))
    x[100] += 50  # spike
    cleaned = hampel_filter(x, window=7, n_sigmas=3)
    # The spike should be pulled back close to the median (~10).
    assert abs(cleaned[100].mean() - 10) < 2
    assert cleaned.shape == x.shape


def test_lowpass_reduces_high_freq_noise():
    fs = 100.0
    t = np.arange(0, 5, 1 / fs)
    clean = np.sin(2 * np.pi * 1.0 * t)            # 1 Hz signal
    noisy = clean + 0.5 * np.sin(2 * np.pi * 30 * t)  # + 30 Hz noise
    out = butter_lowpass(noisy[:, None], cutoff_hz=5, fs=fs).ravel()
    # Filtered signal should be closer to the clean 1 Hz tone.
    assert np.mean((out - clean) ** 2) < np.mean((noisy - clean) ** 2)


def test_remove_dc_zero_mean():
    x = np.ones((50, 4)) * 7.0 + np.random.normal(0, 1, (50, 4))
    out = remove_dc(x)
    assert np.allclose(out.mean(axis=0), 0, atol=1e-9)


def test_preprocessor_pipeline_runs():
    rng = np.random.default_rng(1)
    raw = rng.normal(10, 1, (256, 9))
    pre = CSIPreprocessor(sampling_rate_hz=100)
    out = pre.transform(raw)
    assert out.shape == raw.shape
    assert np.isfinite(out).all()


def test_preprocessor_handles_short_input():
    pre = CSIPreprocessor()
    out = pre.transform(np.ones((1, 5)))
    assert out.shape == (1, 5)
