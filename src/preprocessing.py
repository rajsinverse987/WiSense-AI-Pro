"""Signal preprocessing & noise removal for CSI streams.

Raw CSI amplitude is noisy (thermal noise, automatic gain control jumps,
phase offsets). This module provides a composable set of cleaners that operate
on a ``(n_frames, n_channels)`` amplitude matrix:

    * outlier_removal       – Hampel filter (median absolute deviation)
    * lowpass_filter        – Butterworth low-pass to remove high-freq noise
    * remove_dc             – subtract per-channel running mean
    * normalize             – z-score / min-max scaling
    * CSIPreprocessor       – a sklearn-style transformer chaining the above
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Stateless cleaners
# --------------------------------------------------------------------------- #
def hampel_filter(x: np.ndarray, window: int = 7, n_sigmas: float = 3.0) -> np.ndarray:
    """Remove impulsive outliers per channel using a Hampel (MAD) filter.

    Parameters
    ----------
    x:
        Array of shape ``(n_frames, n_channels)``.
    window:
        Half-window length (in frames) of the moving median.
    n_sigmas:
        Threshold (in robust std deviations) above which a sample is replaced.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    cleaned = x.copy()
    k = 1.4826  # scale factor making MAD consistent with std for Gaussian data
    n = x.shape[0]
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        win = x[lo:hi]
        med = np.median(win, axis=0)
        mad = k * np.median(np.abs(win - med), axis=0) + 1e-9
        diff = np.abs(x[i] - med)
        mask = diff > n_sigmas * mad
        cleaned[i, mask] = med[mask]
    return cleaned


def butter_lowpass(x: np.ndarray, cutoff_hz: float, fs: float, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter column-wise.

    Falls back to a moving-average filter if SciPy is unavailable.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    try:
        from scipy.signal import butter, filtfilt

        nyq = 0.5 * fs
        normal_cutoff = min(cutoff_hz / nyq, 0.99)
        b, a = butter(order, normal_cutoff, btype="low", analog=False)
        # filtfilt needs length > padlen; guard against short signals.
        if x.shape[0] > 3 * order:
            return filtfilt(b, a, x, axis=0)
    except Exception as exc:  # pragma: no cover
        logger.warning("SciPy low-pass unavailable (%s); using moving average.", exc)

    # Fallback: simple causal moving average.
    win = max(2, int(fs / max(cutoff_hz, 1e-3)))
    kernel = np.ones(win) / win
    return np.apply_along_axis(
        lambda c: np.convolve(c, kernel, mode="same"), axis=0, arr=x
    )


def remove_dc(x: np.ndarray) -> np.ndarray:
    """Subtract the per-channel mean (removes static reflections / DC offset)."""
    x = np.asarray(x, dtype=float)
    return x - x.mean(axis=0, keepdims=True)


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
@dataclass
class CSIPreprocessor:
    """Composable, configurable CSI cleaning pipeline.

    Example
    -------
    >>> pre = CSIPreprocessor(sampling_rate_hz=100)
    >>> clean = pre.transform(raw_csi)
    """

    sampling_rate_hz: float = 100.0
    do_hampel: bool = True
    hampel_window: int = 7
    hampel_sigmas: float = 3.0
    do_lowpass: bool = True
    lowpass_cutoff_hz: float = 10.0
    do_remove_dc: bool = False

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Run the configured cleaning steps and return a cleaned matrix."""
        x = np.nan_to_num(np.asarray(x, dtype=float))
        if x.ndim == 1:
            x = x[:, None]

        if self.do_hampel and x.shape[0] >= 3:
            x = hampel_filter(x, self.hampel_window, self.hampel_sigmas)
        if self.do_lowpass and x.shape[0] >= 3:
            x = butter_lowpass(x, self.lowpass_cutoff_hz, self.sampling_rate_hz)
        if self.do_remove_dc:
            x = remove_dc(x)
        return x

    # sklearn-style aliases ------------------------------------------------- #
    def fit(self, x, y=None):  # noqa: D401 - stateless transformer
        return self

    def fit_transform(self, x, y=None):
        return self.transform(x)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(0)
    raw = rng.normal(10, 1, (200, 5))
    raw[50] += 30  # inject an outlier
    pre = CSIPreprocessor()
    out = pre.transform(raw)
    print("Raw std:", raw.std(0).mean(), "Clean std:", out.std(0).mean())
