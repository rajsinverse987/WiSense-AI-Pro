"""Tests for the data ingestion / synthetic generator."""

import numpy as np
import pandas as pd

from src.config import settings
from src.data_ingestion import generate_synthetic_dataset, stream_frames


def test_synthetic_shape_and_labels():
    df = generate_synthetic_dataset(n_scenes=10, frames_per_scene=20, seed=1, save=False)
    assert len(df) == 200
    for col in ("n_people", "x", "y", "scene_id"):
        assert col in df.columns
    feat_cols = [c for c in df.columns if c.startswith("csi_")]
    assert len(feat_cols) > 0
    # Occupancy within configured bounds.
    assert df["n_people"].min() >= 0
    assert df["n_people"].max() <= settings.room.max_people


def test_empty_room_has_nan_location():
    df = generate_synthetic_dataset(n_scenes=40, frames_per_scene=5, seed=3, save=False)
    empty = df[df["n_people"] == 0]
    if len(empty):
        assert empty["x"].isna().all()
        assert empty["y"].isna().all()


def test_locations_within_room():
    df = generate_synthetic_dataset(n_scenes=40, frames_per_scene=5, seed=4, save=False)
    occ = df[df["n_people"] > 0]
    assert (occ["x"] >= 0).all() and (occ["x"] <= settings.room.width_m).all()
    assert (occ["y"] >= 0).all() and (occ["y"] <= settings.room.length_m).all()


def test_stream_frames_yields_batches():
    df = generate_synthetic_dataset(n_scenes=5, frames_per_scene=10, seed=5, save=False)
    batches = list(stream_frames(df, batch_size=8))
    total = sum(b[0].shape[0] for b in batches)
    assert total == len(df)


def test_n_samples_alias_backwards_compat():
    df = generate_synthetic_dataset(n_samples=200, frames_per_scene=20, save=False)
    assert len(df) == 200
