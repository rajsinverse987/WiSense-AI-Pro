"""Central configuration for WiSense AI.

All tunable parameters live here so that the rest of the code base stays free of
magic numbers. Values can be overridden with environment variables (prefixed
with ``WISENSE_``) which makes containerised / CI deployments straightforward.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Tuple


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MODELS_DIR = PROJECT_ROOT / "models"

for _d in (RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env(name: str, default):
    """Read ``WISENSE_<NAME>`` from the environment, falling back to *default*.

    The returned value is cast to the type of *default*.
    """
    raw = os.environ.get(f"WISENSE_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class CSIConfig:
    """Describes the physical Wi-Fi CSI layout we expect to ingest."""

    n_subcarriers: int = _env("N_SUBCARRIERS", 30)   # e.g. Intel 5300 -> 30
    n_tx: int = _env("N_TX", 1)                       # transmit antennas
    n_rx: int = _env("N_RX", 3)                       # receive antennas
    sampling_rate_hz: float = _env("SAMPLING_RATE_HZ", 100.0)

    @property
    def n_streams(self) -> int:
        """Total spatial streams = tx * rx."""
        return self.n_tx * self.n_rx

    @property
    def n_channels(self) -> int:
        """Total CSI channels = subcarriers * streams."""
        return self.n_subcarriers * self.n_streams


@dataclass
class WindowConfig:
    """Sliding-window settings used for feature extraction / inference."""

    window_size: int = _env("WINDOW_SIZE", 128)      # samples per window
    step_size: int = _env("STEP_SIZE", 32)           # hop between windows

    @property
    def window_seconds(self) -> float:
        return self.window_size / CSIConfig().sampling_rate_hz


@dataclass
class RoomConfig:
    """Physical room geometry used for localization (metres)."""

    width_m: float = _env("ROOM_WIDTH_M", 6.0)
    length_m: float = _env("ROOM_LENGTH_M", 5.0)
    max_people: int = _env("MAX_PEOPLE", 5)
    # Anchor (access-point / receiver) positions used by the synthetic model.
    anchors: Tuple[Tuple[float, float], ...] = field(
        default_factory=lambda: ((0.0, 0.0), (6.0, 0.0), (3.0, 5.0))
    )


@dataclass
class ModelConfig:
    """Model hyper-parameters & artefact names."""

    random_state: int = _env("RANDOM_STATE", 42)
    test_size: float = _env("TEST_SIZE", 0.2)
    occupancy_model_file: str = "occupancy_model.joblib"
    localization_model_file: str = "localization_model.joblib"
    scaler_file: str = "feature_scaler.joblib"
    metadata_file: str = "model_metadata.json"


@dataclass
class Settings:
    csi: CSIConfig = field(default_factory=CSIConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    room: RoomConfig = field(default_factory=RoomConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    # Convenient path handles (module-level constants exposed on the object).
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: Path = DATA_DIR
    RAW_DIR: Path = RAW_DIR
    PROCESSED_DIR: Path = PROCESSED_DIR
    SYNTHETIC_DIR: Path = SYNTHETIC_DIR
    MODELS_DIR: Path = MODELS_DIR

    def to_dict(self) -> dict:
        d = asdict(self)
        # Paths are not JSON-serialisable; cast to str.
        for k in ("PROJECT_ROOT", "DATA_DIR", "RAW_DIR", "PROCESSED_DIR",
                  "SYNTHETIC_DIR", "MODELS_DIR"):
            d[k] = str(d[k])
        return d


# Singleton-style settings object imported across the project.
settings = Settings()


if __name__ == "__main__":
    import json

    print(json.dumps(settings.to_dict(), indent=2))
