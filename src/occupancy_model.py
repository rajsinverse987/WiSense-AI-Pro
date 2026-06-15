"""Occupancy detection model (people counting).

Wraps a scikit-learn classifier (RandomForest by default) behind a small,
serialisable interface. Predicts the number of people in the room from a
window-level feature vector.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from .config import settings
from .feature_extraction import FEATURE_NAMES

logger = logging.getLogger(__name__)


class OccupancyModel:
    """People-counting classifier with an integrated feature scaler."""

    def __init__(self, scaler: Optional[StandardScaler] = None, **rf_kwargs):
        defaults = dict(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=settings.model.random_state,
        )
        defaults.update(rf_kwargs)
        self.model = RandomForestClassifier(**defaults)
        self.scaler = scaler or StandardScaler()
        self.feature_names = FEATURE_NAMES
        self._fitted = False

    # ------------------------------------------------------------------ #
    def _matrix(self, X) -> np.ndarray:
        """Select & order feature columns from a DataFrame or array."""
        if isinstance(X, pd.DataFrame):
            cols = [c for c in self.feature_names if c in X.columns]
            return X[cols].to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit(self, X, y) -> "OccupancyModel":
        """Fit scaler + classifier."""
        Xm = self._matrix(X)
        Xs = self.scaler.fit_transform(Xm)
        self.model.fit(Xs, np.asarray(y).ravel())
        self._fitted = True
        logger.info("OccupancyModel trained on %d samples", len(Xm))
        return self

    def predict(self, X) -> np.ndarray:
        Xs = self.scaler.transform(self._matrix(X))
        return self.model.predict(Xs)

    def predict_proba(self, X) -> np.ndarray:
        Xs = self.scaler.transform(self._matrix(X))
        return self.model.predict_proba(Xs)

    @property
    def classes_(self):
        return self.model.classes_

    def feature_importances(self) -> pd.Series:
        """Return importances indexed by feature name (sorted descending)."""
        return (
            pd.Series(self.model.feature_importances_, index=self.feature_names)
            .sort_values(ascending=False)
        )

    # ------------------------------------------------------------------ #
    def save(self, path: Optional[str | Path] = None) -> Path:
        path = Path(path or settings.MODELS_DIR / settings.model.occupancy_model_file)
        joblib.dump(
            {"model": self.model, "scaler": self.scaler, "features": self.feature_names},
            path,
        )
        logger.info("Saved OccupancyModel -> %s", path)
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "OccupancyModel":
        path = Path(path or settings.MODELS_DIR / settings.model.occupancy_model_file)
        bundle = joblib.load(path)
        obj = cls(scaler=bundle["scaler"])
        obj.model = bundle["model"]
        obj.feature_names = bundle["features"]
        obj._fitted = True
        return obj
