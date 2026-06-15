"""Indoor location estimation model.

Predicts the approximate ``(x, y)`` centroid of occupants (in metres) from a
window-level feature vector using a multi-output regressor. When the room is
empty the model is simply not queried (the occupancy model gates it).

We use a RandomForestRegressor wrapped in ``MultiOutputRegressor`` so x & y are
estimated jointly. A dedicated feature scaler is bundled for portability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from .config import settings
from .feature_extraction import FEATURE_NAMES

logger = logging.getLogger(__name__)


class LocalizationModel:
    """Regresses occupant centroid coordinates from CSI features."""

    def __init__(self, scaler: Optional[StandardScaler] = None, **rf_kwargs):
        defaults = dict(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=settings.model.random_state,
        )
        defaults.update(rf_kwargs)
        self.model = RandomForestRegressor(**defaults)
        self.scaler = scaler or StandardScaler()
        self.feature_names = FEATURE_NAMES
        self._fitted = False

    # ------------------------------------------------------------------ #
    def _matrix(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            cols = [c for c in self.feature_names if c in X.columns]
            return X[cols].to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit(self, X, y) -> "LocalizationModel":
        """Fit on rows where coordinates are known (drop empty-room rows)."""
        Xm = self._matrix(X)
        ym = np.asarray(y, dtype=float)
        mask = ~np.isnan(ym).any(axis=1)
        Xm, ym = Xm[mask], ym[mask]
        if len(Xm) == 0:
            raise ValueError("No labelled (non-empty-room) samples to train on.")
        Xs = self.scaler.fit_transform(Xm)
        self.model.fit(Xs, ym)
        self._fitted = True
        logger.info("LocalizationModel trained on %d occupied samples", len(Xm))
        return self

    def predict(self, X) -> np.ndarray:
        """Return predicted ``(x, y)`` clipped to the room boundaries."""
        Xs = self.scaler.transform(self._matrix(X))
        pred = self.model.predict(Xs)
        room = settings.room
        pred[:, 0] = np.clip(pred[:, 0], 0, room.width_m)
        pred[:, 1] = np.clip(pred[:, 1], 0, room.length_m)
        return pred

    # ------------------------------------------------------------------ #
    def save(self, path: Optional[str | Path] = None) -> Path:
        path = Path(path or settings.MODELS_DIR / settings.model.localization_model_file)
        joblib.dump(
            {"model": self.model, "scaler": self.scaler, "features": self.feature_names},
            path,
        )
        logger.info("Saved LocalizationModel -> %s", path)
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "LocalizationModel":
        path = Path(path or settings.MODELS_DIR / settings.model.localization_model_file)
        bundle = joblib.load(path)
        obj = cls(scaler=bundle["scaler"])
        obj.model = bundle["model"]
        obj.feature_names = bundle["features"]
        obj._fitted = True
        return obj
