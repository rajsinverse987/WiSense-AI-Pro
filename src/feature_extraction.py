"""Feature extraction from CSI signal windows.

Given a cleaned ``(n_frames, n_channels)`` matrix we slide a window across time
and compute a fixed-length feature vector per window. Features blend:

    * **Statistical** (time domain): mean, std, var, min, max, range, median,
      skewness, kurtosis, mean-absolute-deviation, RMS.
    * **Dynamics**: mean & std of the first difference (captures motion energy).
    * **Spectral**: dominant frequency, spectral energy & entropy (Doppler-like
      signatures introduced by human movement).
    * **Cross-channel**: average pairwise correlation & total variance across
      channels (helps separate occupancy levels and localisation).

The output is a tidy DataFrame, one row per window, ready for sklearn models.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import settings

logger = logging.getLogger(__name__)

# Number of contiguous channel regions used for spatial features.
# Channels are laid out anchor-by-anchor, so regional aggregates retain the
# spatial information that localisation depends on.
_N_SPATIAL_REGIONS = 6


# --------------------------------------------------------------------------- #
# Per-channel feature helpers
# --------------------------------------------------------------------------- #
def _skewness(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=0)
    s = x.std(axis=0) + 1e-9
    return (((x - m) / s) ** 3).mean(axis=0)


def _kurtosis(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=0)
    s = x.std(axis=0) + 1e-9
    return (((x - m) / s) ** 4).mean(axis=0) - 3.0


def _spectral_features(x: np.ndarray, fs: float):
    """Return (dominant_freq, spectral_energy, spectral_entropy) per channel."""
    n = x.shape[0]
    # FFT along time axis; drop DC component.
    fft = np.abs(np.fft.rfft(x - x.mean(axis=0), axis=0)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    if fft.shape[0] > 1:
        fft_nodc = fft[1:]
        freqs_nodc = freqs[1:]
        dom_idx = fft_nodc.argmax(axis=0)
        dominant = freqs_nodc[dom_idx]
    else:
        dominant = np.zeros(x.shape[1])
    energy = fft.sum(axis=0)
    psd = fft / (fft.sum(axis=0, keepdims=True) + 1e-12)
    entropy = -(psd * np.log(psd + 1e-12)).sum(axis=0)
    return dominant, energy, entropy


# --------------------------------------------------------------------------- #
# Window-level feature vector
# --------------------------------------------------------------------------- #
def window_features(window: np.ndarray, fs: float) -> dict:
    """Compute an aggregated feature dict for a single CSI window.

    Channel-level features are reduced (mean / std across channels) to keep the
    feature vector size independent of ``n_channels``.
    """
    w = np.asarray(window, dtype=float)
    if w.ndim == 1:
        w = w[:, None]

    diff = np.diff(w, axis=0) if w.shape[0] > 1 else np.zeros_like(w)
    dom, energy, entropy = _spectral_features(w, fs)

    # Cross-channel correlation (motion couples channels).
    if w.shape[1] > 1 and w.shape[0] > 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(w.T)
        iu = np.triu_indices_from(corr, k=1)
        vals = corr[iu]
        mean_corr = float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
    else:
        mean_corr = 0.0

    def agg(arr):
        """Reduce a per-channel vector to (mean, std)."""
        return float(np.nanmean(arr)), float(np.nanstd(arr))

    feats = {}
    feats["mean_mean"], feats["mean_std"] = agg(w.mean(axis=0))
    feats["std_mean"], feats["std_std"] = agg(w.std(axis=0))
    feats["var_mean"], feats["var_std"] = agg(w.var(axis=0))
    feats["min_mean"], _ = agg(w.min(axis=0))
    feats["max_mean"], _ = agg(w.max(axis=0))
    feats["range_mean"], feats["range_std"] = agg(w.max(axis=0) - w.min(axis=0))
    feats["median_mean"], _ = agg(np.median(w, axis=0))
    feats["mad_mean"], _ = agg(np.mean(np.abs(w - w.mean(axis=0)), axis=0))
    feats["rms_mean"], _ = agg(np.sqrt((w**2).mean(axis=0)))
    feats["skew_mean"], _ = agg(_skewness(w))
    feats["kurt_mean"], _ = agg(_kurtosis(w))
    feats["diff_abs_mean"], feats["diff_abs_std"] = agg(np.abs(diff).mean(axis=0))
    feats["dom_freq_mean"], feats["dom_freq_std"] = agg(dom)
    feats["spec_energy_mean"], feats["spec_energy_std"] = agg(energy)
    feats["spec_entropy_mean"], _ = agg(entropy)
    feats["mean_corr"] = mean_corr
    feats["total_var"] = float(np.nanvar(w))

    # --- Spatial (per-region) features ------------------------------- #
    # Channels are laid out as [anchor0 subcarriers..., anchor1 ..., ...].
    # Aggregating per region preserves *which* links are attenuated, which is
    # essential for localisation and improves occupancy separability. We split
    # the channel axis into a fixed number of contiguous regions so the feature
    # count stays constant regardless of the exact channel layout.
    n_regions = min(_N_SPATIAL_REGIONS, w.shape[1])
    region_means = np.array(
        [seg.mean() for seg in np.array_split(w.mean(axis=0), n_regions)]
    )
    region_energy = np.array(
        [seg.mean() for seg in np.array_split(np.abs(diff).mean(axis=0), n_regions)]
    )
    # Pad to a fixed length so every window yields the same feature vector.
    region_means = np.pad(region_means, (0, _N_SPATIAL_REGIONS - region_means.size))
    region_energy = np.pad(region_energy, (0, _N_SPATIAL_REGIONS - region_energy.size))
    for r in range(_N_SPATIAL_REGIONS):
        feats[f"region{r}_mean"] = float(region_means[r])
        feats[f"region{r}_motion"] = float(region_energy[r])
    return feats


FEATURE_NAMES: List[str] = list(
    window_features(np.ones((8, 3)), fs=100.0).keys()
)


# --------------------------------------------------------------------------- #
# Batch extraction
# --------------------------------------------------------------------------- #
def extract_features(
    csi: np.ndarray,
    labels: Optional[pd.DataFrame] = None,
    window_size: Optional[int] = None,
    step_size: Optional[int] = None,
    fs: Optional[float] = None,
) -> pd.DataFrame:
    """Slide a window over *csi* and build a feature DataFrame.

    Parameters
    ----------
    csi:
        Cleaned matrix ``(n_frames, n_channels)``.
    labels:
        Optional per-frame labels (``n_people``, ``x``, ``y``). The window label
        is taken as the rounded mean over the window.
    window_size, step_size, fs:
        Override defaults from :data:`config.settings`.
    """
    window_size = window_size or settings.window.window_size
    step_size = step_size or settings.window.step_size
    fs = fs or settings.csi.sampling_rate_hz

    csi = np.asarray(csi, dtype=float)
    n = csi.shape[0]
    rows = []

    # If signal is shorter than one window, use the whole thing.
    if n < window_size:
        windows = [(0, n)]
    else:
        windows = [
            (s, s + window_size) for s in range(0, n - window_size + 1, step_size)
        ]

    for start, end in windows:
        feats = window_features(csi[start:end], fs)
        if labels is not None:
            lab = labels.iloc[start:end]
            if "n_people" in lab:
                feats["n_people"] = int(round(lab["n_people"].mean()))
            if "x" in lab:
                feats["x"] = float(lab["x"].mean())
            if "y" in lab:
                feats["y"] = float(lab["y"].mean())
        rows.append(feats)

    df = pd.DataFrame(rows)
    logger.info("Extracted %d windows x %d features", len(df), len(FEATURE_NAMES))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(0)
    fake = rng.normal(10, 1, (512, 9))
    feat_df = extract_features(fake)
    print(feat_df.shape)
    print(feat_df.head())
