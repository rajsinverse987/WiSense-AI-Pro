"""Integration tests for models, training and the inference pipeline."""

import numpy as np
import pytest

from src.data_ingestion import generate_synthetic_dataset
from src.localization_model import LocalizationModel
from src.occupancy_model import OccupancyModel
from src.pipeline import WiSensePipeline
from src.train import build_feature_dataset, train_models


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train small models once and reuse across tests."""
    df = generate_synthetic_dataset(n_scenes=120, frames_per_scene=40, seed=2, save=False)
    feat_df = build_feature_dataset(df, window_size=32, step_size=8)
    occ, loc, metrics = train_models(feat_df, report=False)
    return occ, loc, metrics, feat_df


def test_occupancy_model_better_than_chance(trained):
    _, _, metrics, _ = trained
    # 6 classes -> random ~0.17; require clearly better than chance.
    assert metrics["occupancy"]["accuracy"] > 0.30


def test_localization_positive_r2(trained):
    _, _, metrics, _ = trained
    assert metrics["localization"]["mean_euclidean_error_m"] < 2.5


def test_occupancy_save_load_roundtrip(trained, tmp_path):
    occ, _, _, feat_df = trained
    path = tmp_path / "occ.joblib"
    occ.save(path)
    loaded = OccupancyModel.load(path)
    from src.feature_extraction import FEATURE_NAMES

    x = feat_df[FEATURE_NAMES].head(5)
    assert np.array_equal(occ.predict(x), loaded.predict(x))


def test_localization_save_load_roundtrip(trained, tmp_path):
    _, loc, _, feat_df = trained
    path = tmp_path / "loc.joblib"
    loc.save(path)
    loaded = LocalizationModel.load(path)
    from src.feature_extraction import FEATURE_NAMES

    x = feat_df[FEATURE_NAMES].head(5)
    assert np.allclose(loc.predict(x), loaded.predict(x))


def test_pipeline_predict_window(trained):
    occ, loc, _, _ = trained
    pipe = WiSensePipeline(occ, loc, smoothing=3)
    df = generate_synthetic_dataset(n_scenes=2, frames_per_scene=40, seed=9, save=False)
    feat_cols = [c for c in df.columns if c.startswith("csi_")]
    window = df[feat_cols].to_numpy()[:32]
    result = pipe.predict_window(window)
    assert 0 <= result.n_people <= 5
    assert 0.0 <= result.confidence <= 1.0
    if result.n_people > 0:
        assert result.location is not None


def test_pipeline_predict_batch(trained):
    occ, loc, _, _ = trained
    pipe = WiSensePipeline(occ, loc)
    df = generate_synthetic_dataset(n_scenes=3, frames_per_scene=40, seed=10, save=False)
    feat_cols = [c for c in df.columns if c.startswith("csi_")]
    results = pipe.predict_batch(df[feat_cols].to_numpy())
    assert len(results) > 0
    for r in results:
        d = r.to_dict()
        assert "n_people" in d and "confidence" in d
