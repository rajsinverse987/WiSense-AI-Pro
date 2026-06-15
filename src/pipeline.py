"""Real-time prediction pipeline.

Ties together preprocessing -> feature extraction -> occupancy & localisation
models into a single object usable by the dashboard, the REST API and live
streaming demos.

Typical usage
-------------
>>> pipe = WiSensePipeline.load()           # load trained artefacts
>>> result = pipe.predict_window(csi_window) # dict with count + location
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

from .config import settings
from .feature_extraction import extract_features
from .localization_model import LocalizationModel
from .occupancy_model import OccupancyModel
from .preprocessing import CSIPreprocessor

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured output of a single inference call."""

    n_people: int
    location: Optional[Dict[str, float]]  # {"x":..,"y":..} or None when empty
    confidence: float
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "n_people": int(self.n_people),
            "location": self.location,
            "confidence": round(float(self.confidence), 4),
            "timestamp": self.timestamp,
        }


class WiSensePipeline:
    """End-to-end CSI -> (occupancy, location) inference pipeline."""

    def __init__(
        self,
        occupancy: OccupancyModel,
        localization: LocalizationModel,
        preprocessor: Optional[CSIPreprocessor] = None,
        smoothing: int = 5,
    ):
        self.occupancy = occupancy
        self.localization = localization
        self.pre = preprocessor or CSIPreprocessor(
            sampling_rate_hz=settings.csi.sampling_rate_hz
        )
        # Buffers for temporal smoothing of noisy frame-to-frame predictions.
        self._count_hist: Deque[int] = deque(maxlen=smoothing)
        self._loc_hist: Deque[np.ndarray] = deque(maxlen=smoothing)

    # ------------------------------------------------------------------ #
    @classmethod
    def load(
        cls,
        occupancy_path: Optional[str | Path] = None,
        localization_path: Optional[str | Path] = None,
        smoothing: int = 5,
    ) -> "WiSensePipeline":
        """Load trained model artefacts from ``models/``."""
        occ = OccupancyModel.load(occupancy_path)
        loc = LocalizationModel.load(localization_path)
        return cls(occ, loc, smoothing=smoothing)

    # ------------------------------------------------------------------ #
    def predict_window(self, csi_window: np.ndarray, smooth: bool = True) -> PredictionResult:
        """Run the full pipeline on a raw CSI window ``(n_frames, n_channels)``."""
        csi = np.asarray(csi_window, dtype=float)
        if csi.ndim == 1:
            csi = csi[None, :]

        clean = self.pre.transform(csi)
        feats = extract_features(clean, window_size=clean.shape[0], step_size=clean.shape[0])

        # Occupancy ---------------------------------------------------- #
        proba = self.occupancy.predict_proba(feats)[0]
        classes = self.occupancy.classes_
        n_people = int(classes[int(np.argmax(proba))])
        confidence = float(np.max(proba))

        # Localisation (only when occupied) --------------------------- #
        location = None
        if n_people > 0:
            xy = self.localization.predict(feats)[0]
            location = {"x": float(xy[0]), "y": float(xy[1])}

        # Temporal smoothing ------------------------------------------ #
        if smooth:
            self._count_hist.append(n_people)
            n_people = int(round(np.median(self._count_hist)))
            if location is not None:
                self._loc_hist.append(np.array([location["x"], location["y"]]))
                smoothed = np.mean(self._loc_hist, axis=0)
                location = {"x": float(smoothed[0]), "y": float(smoothed[1])}
            elif n_people == 0:
                self._loc_hist.clear()

        return PredictionResult(n_people, location, confidence)

    # ------------------------------------------------------------------ #
    def predict_batch(self, csi_matrix: np.ndarray) -> List[PredictionResult]:
        """Process a long capture by sliding windows over it."""
        clean = self.pre.transform(np.asarray(csi_matrix, dtype=float))
        feats = extract_features(clean)

        proba = self.occupancy.predict_proba(feats)
        classes = self.occupancy.classes_
        counts = classes[proba.argmax(axis=1)]
        conf = proba.max(axis=1)

        locs = self.localization.predict(feats)

        results = []
        for i, (c, p) in enumerate(zip(counts, conf)):
            loc = None
            if int(c) > 0:
                loc = {"x": float(locs[i, 0]), "y": float(locs[i, 1])}
            results.append(PredictionResult(int(c), loc, float(p)))
        return results

    def reset(self) -> None:
        """Clear temporal smoothing buffers (e.g. new session)."""
        self._count_hist.clear()
        self._loc_hist.clear()
