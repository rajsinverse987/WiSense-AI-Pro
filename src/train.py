"""Model training & evaluation modules.

Run as a script to (1) build a dataset (synthetic by default), (2) preprocess &
extract features, (3) train both models, (4) evaluate them and (5) persist the
artefacts + a metadata JSON.

    python -m src.train --samples 5000 --report

The evaluation helpers are also importable for notebooks / tests.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from .config import settings
from .data_ingestion import generate_synthetic_dataset
from .feature_extraction import extract_features
from .localization_model import LocalizationModel
from .occupancy_model import OccupancyModel
from .preprocessing import CSIPreprocessor

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Dataset preparation
# --------------------------------------------------------------------------- #
def build_feature_dataset(
    df: pd.DataFrame, window_size: int = 32, step_size: int = 16
) -> pd.DataFrame:
    """Preprocess raw frames then extract windowed features with labels.

    Windows are extracted **within each scene** (group of consecutive frames
    sharing one people configuration). This preserves the temporal coherence
    that real CSI captures have and ensures every window has a consistent label.
    If no ``scene_id`` column is present (e.g. a real ordered capture) the whole
    sequence is treated as one stream.
    """
    feat_cols = [c for c in df.columns if c.startswith("csi_")]
    label_cols = [c for c in ("n_people", "x", "y") if c in df.columns]

    pre = CSIPreprocessor(sampling_rate_hz=settings.csi.sampling_rate_hz)
    group_key = "scene_id" if "scene_id" in df.columns else None
    groups = df.groupby(group_key) if group_key else [(0, df)]

    chunks = []
    for gid, grp in groups:
        grp = grp.reset_index(drop=True)
        csi = pre.transform(grp[feat_cols].to_numpy(dtype=float))
        labels = grp[label_cols].reset_index(drop=True)
        feats = extract_features(
            csi, labels=labels, window_size=window_size, step_size=step_size
        )
        # Tag windows with their scene so we can split without leakage.
        feats["scene_id"] = gid if group_key else 0
        chunks.append(feats)
    out = pd.concat(chunks, ignore_index=True)
    logger.info("Built feature dataset: %s", out.shape)
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_models(
    feat_df: pd.DataFrame, report: bool = True
) -> Tuple[OccupancyModel, LocalizationModel, Dict]:
    """Train occupancy & localisation models and return them with metrics."""
    from .feature_extraction import FEATURE_NAMES

    X = feat_df[FEATURE_NAMES]
    y_count = feat_df["n_people"]
    y_xy = feat_df[["x", "y"]].to_numpy()

    # Scene-aware split: no scene appears in both train & test (prevents the
    # optimistic leakage you'd get by splitting correlated windows randomly).
    if "scene_id" in feat_df.columns and feat_df["scene_id"].nunique() > 1:
        from sklearn.model_selection import GroupShuffleSplit

        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=settings.model.test_size,
            random_state=settings.model.random_state,
        )
        tr_idx, te_idx = next(gss.split(X, y_count, groups=feat_df["scene_id"]))
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        yc_tr, yc_te = y_count.iloc[tr_idx], y_count.iloc[te_idx]
        yxy_tr, yxy_te = y_xy[tr_idx], y_xy[te_idx]
    else:
        X_tr, X_te, yc_tr, yc_te, yxy_tr, yxy_te = train_test_split(
            X, y_count, y_xy,
            test_size=settings.model.test_size,
            random_state=settings.model.random_state,
            stratify=y_count,
        )

    # --- Occupancy ---------------------------------------------------- #
    occ = OccupancyModel().fit(X_tr, yc_tr)
    yc_pred = occ.predict(X_te)
    occ_metrics = {
        "accuracy": float(accuracy_score(yc_te, yc_pred)),
        "f1_macro": float(f1_score(yc_te, yc_pred, average="macro")),
        "confusion_matrix": confusion_matrix(yc_te, yc_pred).tolist(),
    }

    # --- Localisation (train only on occupied windows) ---------------- #
    occ_mask_tr = yc_tr.to_numpy() > 0
    occ_mask_te = yc_te.to_numpy() > 0
    loc = LocalizationModel().fit(X_tr[occ_mask_tr], yxy_tr[occ_mask_tr])
    yxy_pred = loc.predict(X_te[occ_mask_te])
    yxy_true = yxy_te[occ_mask_te]
    euclid = np.sqrt(((yxy_pred - yxy_true) ** 2).sum(axis=1))
    loc_metrics = {
        "mae_x": float(mean_absolute_error(yxy_true[:, 0], yxy_pred[:, 0])),
        "mae_y": float(mean_absolute_error(yxy_true[:, 1], yxy_pred[:, 1])),
        "rmse": float(np.sqrt(mean_squared_error(yxy_true, yxy_pred))),
        "mean_euclidean_error_m": float(euclid.mean()),
        "median_euclidean_error_m": float(np.median(euclid)),
        "r2": float(r2_score(yxy_true, yxy_pred)),
    }

    metrics = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "occupancy": occ_metrics,
        "localization": loc_metrics,
        "config": settings.to_dict(),
    }

    if report:
        logger.info("=== Occupancy report ===\n%s",
                    classification_report(yc_te, yc_pred, zero_division=0))
        logger.info("Occupancy accuracy: %.3f | F1(macro): %.3f",
                    occ_metrics["accuracy"], occ_metrics["f1_macro"])
        logger.info("Localisation mean error: %.2f m | R2: %.3f",
                    loc_metrics["mean_euclidean_error_m"], loc_metrics["r2"])

    return occ, loc, metrics


def save_artifacts(occ: OccupancyModel, loc: LocalizationModel, metrics: Dict) -> None:
    """Persist models + metadata to ``models/``."""
    occ.save()
    loc.save()
    meta_path = settings.MODELS_DIR / settings.model.metadata_file
    meta_path.write_text(json.dumps(metrics, indent=2))
    logger.info("Saved metadata -> %s", meta_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Train WiSense AI models.")
    parser.add_argument("--scenes", type=int, default=800,
                        help="number of synthetic people-configurations to generate")
    parser.add_argument("--frames-per-scene", type=int, default=48,
                        help="consecutive frames generated per scene")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--csv", type=str, default=None,
                        help="optional path to a labelled CSI CSV instead of synthetic")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--seed", type=int, default=settings.model.random_state)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.csv:
        logger.info("Loading dataset from %s", args.csv)
        df = pd.read_csv(args.csv)
    else:
        logger.info("Generating %d scenes x %d frames", args.scenes, args.frames_per_scene)
        df = generate_synthetic_dataset(
            n_scenes=args.scenes,
            frames_per_scene=args.frames_per_scene,
            seed=args.seed,
        )

    feat_df = build_feature_dataset(df, window_size=args.window, step_size=args.step)
    occ, loc, metrics = train_models(feat_df, report=args.report)
    save_artifacts(occ, loc, metrics)
    logger.info("Training complete. Models saved in %s", settings.MODELS_DIR)


if __name__ == "__main__":
    main()
