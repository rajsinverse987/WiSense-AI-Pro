"""CSI data ingestion for WiSense AI.

Two ingestion paths are supported:

1. **Real captures** parsed with `CSIKit` (Intel 5300, Atheros, Nexmon, ESP32
   PCAP/DAT files). If `CSIKit` is not installed the loader raises a helpful
   message instead of crashing the whole pipeline.

2. **Synthetic data** – a physically-inspired generator that produces labelled
   CSI streams for a configurable number of people at known locations. This lets
   the whole project run end-to-end (training, dashboard, API) without any
   special hardware, which is invaluable for development & CI.

The public surface is intentionally small:

    >>> from src.data_ingestion import load_csi_file, generate_synthetic_dataset
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Real CSI loading (CSIKit)
# --------------------------------------------------------------------------- #
def load_csi_file(path: str | Path) -> np.ndarray:
    """Load a CSI capture file and return amplitude matrix.

    Parameters
    ----------
    path:
        Path to a CSIKit-readable file (``.pcap``, ``.dat`` ...).

    Returns
    -------
    np.ndarray
        Amplitude matrix of shape ``(n_frames, n_channels)`` where
        ``n_channels = n_subcarriers * n_rx * n_tx``.

    Raises
    ------
    ImportError
        If CSIKit is not installed.
    FileNotFoundError
        If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSI file not found: {path}")

    try:
        from CSIKit.reader import get_reader
        from CSIKit.util import csitools
    except ImportError as exc:  # pragma: no cover - depends on optional dep
        raise ImportError(
            "CSIKit is required to read real capture files. "
            "Install it with `pip install CSIKit`, or use the synthetic "
            "data generator (`generate_synthetic_dataset`) instead."
        ) from exc

    logger.info("Reading CSI capture: %s", path)
    reader = get_reader(str(path))
    csi_data = reader.read_file(str(path))

    # csitools returns a (n_frames, n_sub, n_rx, n_tx) complex/amplitude array.
    csi_amp, n_frames, _ = csitools.get_CSI(csi_data, metric="amplitude")
    csi_amp = np.nan_to_num(np.asarray(csi_amp, dtype=float))

    # Flatten antenna/subcarrier dims -> (n_frames, n_channels)
    flat = csi_amp.reshape(n_frames, -1)
    logger.info("Loaded CSI matrix with shape %s", flat.shape)
    return flat


def load_csi_csv(path: str | Path) -> pd.DataFrame:
    """Load a pre-exported CSI CSV (one row per frame, channels as columns)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Synthetic CSI generator
# --------------------------------------------------------------------------- #
def _rician_fading(rng: np.random.Generator, size, k_factor: float = 6.0) -> np.ndarray:
    """Generate Rician-distributed multipath fading magnitudes.

    A higher ``k_factor`` means a stronger line-of-sight component (less fading).
    """
    s = np.sqrt(k_factor / (k_factor + 1.0))
    sigma = np.sqrt(1.0 / (2.0 * (k_factor + 1.0)))
    real = rng.normal(s, sigma, size=size)
    imag = rng.normal(0.0, sigma, size=size)
    return np.sqrt(real**2 + imag**2)


def _human_perturbation(
    people_xy: np.ndarray,
    anchors: np.ndarray,
    n_subcarriers: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute per-subcarrier attenuation caused by people blocking paths.

    Each person attenuates the signal on each anchor link proportionally to how
    close they are to the line between the (virtual) transmitter and that anchor.
    Returns an attenuation vector of length ``n_subcarriers * n_anchors``.
    """
    # Virtual transmitter at room centre.
    room = settings.room
    tx = np.array([room.width_m / 2.0, room.length_m / 2.0])

    atten = []
    for anchor in anchors:
        link_atten = 0.0
        for person in people_xy:
            # Distance of person from the tx->anchor segment.
            d = _point_to_segment_distance(person, tx, anchor)
            # Closer people block more; exponential decay with distance.
            # Scaled up so the human signature is clearly above channel noise.
            link_atten += 6.0 * np.exp(-d / 1.2)
        # Frequency-selective fading varies per subcarrier (per-anchor phase).
        sub_profile = 1.0 + 0.25 * np.sin(
            np.linspace(0, 3 * np.pi, n_subcarriers) + rng.uniform(0, np.pi)
        )
        atten.append(link_atten * sub_profile)
    return np.concatenate(atten)


def _point_to_segment_distance(p, a, b) -> float:
    """Euclidean distance from point *p* to segment *ab*."""
    p, a, b = np.asarray(p), np.asarray(a), np.asarray(b)
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def generate_synthetic_dataset(
    n_scenes: int = 600,
    frames_per_scene: int = 40,
    seed: int = 42,
    save: bool = True,
    n_samples: int | None = None,  # backwards-compatible alias
) -> pd.DataFrame:
    """Create a labelled synthetic CSI dataset organised into *scenes*.

    A **scene** is a fixed configuration of people held for ``frames_per_scene``
    consecutive frames. Within a scene people *micro-move* (breathing / fidget)
    which produces realistic frame-to-frame variation while the macro layout
    (count + centroid) stays constant. This temporal coherence is what makes the
    windowed features genuinely predictive of occupancy & location — exactly the
    structure present in real CSI captures.

    Labels per frame:
        - ``n_people``: occupancy count (0..max_people).
        - ``x``, ``y``:  occupant centroid in metres (NaN when empty).
        - ``scene_id``:  groups frames belonging to the same configuration.

    Parameters
    ----------
    n_scenes:
        Number of distinct people configurations.
    frames_per_scene:
        Consecutive frames generated per scene.
    n_samples:
        Optional alias: if given, ``n_scenes`` is derived as
        ``n_samples // frames_per_scene`` (keeps older calls working).
    """
    if n_samples is not None:
        n_scenes = max(1, n_samples // frames_per_scene)

    rng = np.random.default_rng(seed)
    csi = settings.csi
    room = settings.room
    anchors = np.array(room.anchors[: csi.n_rx]) if len(room.anchors) >= csi.n_rx \
        else np.array(room.anchors)
    n_anchors = len(anchors)
    n_sub = csi.n_subcarriers

    rows = []
    for scene_id in range(n_scenes):
        n_people = int(rng.integers(0, room.max_people + 1))

        if n_people == 0:
            people_xy = np.empty((0, 2))
            cx, cy = np.nan, np.nan
        else:
            people_xy = np.column_stack(
                [
                    rng.uniform(0, room.width_m, n_people),
                    rng.uniform(0, room.length_m, n_people),
                ]
            )
            cx, cy = float(people_xy[:, 0].mean()), float(people_xy[:, 1].mean())

        # A per-scene fading "fingerprint": the static multipath profile.
        # The deterministic component (mean 20) is shared across scenes so the
        # human-induced attenuation remains the dominant discriminative signal;
        # only a modest random component varies per scene (furniture, etc.).
        scene_base = 20.0 + _rician_fading(rng, n_sub * n_anchors) * 2.0
        scene_perturb = _human_perturbation(people_xy, anchors, n_sub, rng)

        for _ in range(frames_per_scene):
            # Micro-motion: occupants breathe / shift slightly each frame.
            if n_people > 0:
                jitter_xy = people_xy + rng.normal(0, 0.05, people_xy.shape)
                frame_perturb = _human_perturbation(jitter_xy, anchors, n_sub, rng)
                # Blend the stable scene fingerprint with per-frame motion.
                perturb = 0.7 * scene_perturb + 0.3 * frame_perturb
            else:
                perturb = scene_perturb

            amplitude = scene_base - perturb + rng.normal(0, 0.4, scene_base.shape)
            amplitude = np.clip(amplitude, 0.1, None)

            # Tile across tx antennas if configured for more channels.
            if csi.n_streams > n_anchors:
                reps = int(np.ceil(csi.n_channels / amplitude.size))
                amplitude = np.tile(amplitude, reps)[: csi.n_channels]

            row = list(amplitude[: max(amplitude.size, n_sub * n_anchors)])
            rows.append(row + [n_people, cx, cy, scene_id])

    n_chan = len(rows[0]) - 4
    cols = [f"csi_{i}" for i in range(n_chan)] + ["n_people", "x", "y", "scene_id"]
    df = pd.DataFrame(rows, columns=cols)

    if save:
        out_path = settings.SYNTHETIC_DIR / "csi_synthetic.csv"
        df.to_csv(out_path, index=False)
        logger.info(
            "Saved synthetic dataset -> %s (%d frames, %d scenes)",
            out_path, len(df), n_scenes,
        )

    return df


def stream_frames(
    df: pd.DataFrame, batch_size: int = 1
) -> "Iterator[Tuple[np.ndarray, Optional[dict]]]":
    """Yield CSI frames (and labels if present) to simulate a live stream.

    Useful for the real-time pipeline & dashboard demos.
    """
    from typing import Iterator  # local import for typing only

    label_cols = [c for c in ("n_people", "x", "y") if c in df.columns]
    feat_cols = [c for c in df.columns if c.startswith("csi_")]

    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size]
        feats = chunk[feat_cols].to_numpy(dtype=float)
        labels = chunk[label_cols].to_dict("records") if label_cols else None
        yield feats, labels


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    d = generate_synthetic_dataset(n_samples=1000)
    print(d.head())
    print("Shape:", d.shape)
