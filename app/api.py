"""REST API for exporting WiSense AI predictions.

Built with FastAPI. Exposes endpoints to:
    * GET  /health                  – liveness + whether models are loaded
    * GET  /metadata                – training metrics & config
    * POST /predict                 – single CSI window -> occupancy + location
    * POST /predict/batch           – long capture -> list of predictions
    * POST /predict/file            – upload a CSI .csv and get predictions
    * GET  /demo                     – run a prediction on freshly generated data

Run with:
    uvicorn app.api:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import settings
from src.pipeline import WiSensePipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wisense.api")

app = FastAPI(
    title="WiSense AI API",
    description="Wi-Fi CSI based occupancy detection & indoor localization.",
    version="1.0.0",
)

# --------------------------------------------------------------------------- #
# Lazy pipeline loading (so the server boots even before models are trained).
# --------------------------------------------------------------------------- #
_pipeline: Optional[WiSensePipeline] = None


def get_pipeline() -> WiSensePipeline:
    """Load the pipeline on first use; raise a clear error if untrained."""
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = WiSensePipeline.load()
            logger.info("Pipeline loaded.")
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Models not found. Train them first: `python -m src.train`.",
            ) from exc
    return _pipeline


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class CSIWindow(BaseModel):
    """A CSI window: a 2-D list of shape (n_frames, n_channels)."""

    csi: List[List[float]] = Field(..., description="2-D CSI amplitude matrix")
    smooth: bool = Field(True, description="apply temporal smoothing")


class Location(BaseModel):
    x: float
    y: float


class Prediction(BaseModel):
    n_people: int
    location: Optional[Location]
    confidence: float
    timestamp: float


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health():
    """Liveness probe + model availability."""
    models_ready = (
        settings.MODELS_DIR / settings.model.occupancy_model_file
    ).exists()
    return {"status": "ok", "models_ready": models_ready, "version": app.version}


@app.get("/metadata")
def metadata():
    """Return training metrics & configuration saved at train time."""
    meta_path = settings.MODELS_DIR / settings.model.metadata_file
    if not meta_path.exists():
        raise HTTPException(404, "No metadata found. Train the models first.")
    return json.loads(meta_path.read_text())


@app.post("/predict", response_model=Prediction)
def predict(window: CSIWindow):
    """Predict occupancy & location for a single CSI window."""
    pipe = get_pipeline()
    arr = np.asarray(window.csi, dtype=float)
    if arr.ndim != 2:
        raise HTTPException(400, "csi must be a 2-D array (frames x channels).")
    result = pipe.predict_window(arr, smooth=window.smooth)
    return result.to_dict()


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(window: CSIWindow):
    """Slide windows across a long capture and return one prediction each."""
    pipe = get_pipeline()
    arr = np.asarray(window.csi, dtype=float)
    if arr.ndim != 2:
        raise HTTPException(400, "csi must be a 2-D array (frames x channels).")
    results = pipe.predict_batch(arr)
    return [r.to_dict() for r in results]


@app.post("/predict/file", response_model=List[Prediction])
async def predict_file(file: UploadFile = File(...)):
    """Upload a CSI CSV (csi_* columns) and receive batched predictions."""
    pipe = get_pipeline()
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc
    feat_cols = [c for c in df.columns if c.startswith("csi_")]
    if not feat_cols:
        raise HTTPException(400, "No 'csi_*' columns found in upload.")
    results = pipe.predict_batch(df[feat_cols].to_numpy(dtype=float))
    return [r.to_dict() for r in results]


@app.get("/demo")
def demo(seed: int = 0):
    """Generate a synthetic scene and run a prediction (no hardware needed)."""
    from src.data_ingestion import generate_synthetic_dataset

    pipe = get_pipeline()
    df = generate_synthetic_dataset(n_scenes=3, frames_per_scene=40, seed=seed, save=False)
    feat_cols = [c for c in df.columns if c.startswith("csi_")]
    scene = df[df.scene_id == df.scene_id.unique()[-1]]
    window = scene[feat_cols].to_numpy()[: settings.window.window_size]
    result = pipe.predict_window(window)
    out = result.to_dict()
    out["_ground_truth"] = {
        "n_people": int(scene.n_people.iloc[0]),
        "x": None if pd.isna(scene.x.iloc[0]) else float(scene.x.iloc[0]),
        "y": None if pd.isna(scene.y.iloc[0]) else float(scene.y.iloc[0]),
    }
    return out


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False)
