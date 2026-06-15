# WiSense AI — Architecture

## Overview

WiSense AI turns commodity Wi-Fi **Channel State Information (CSI)** into two
estimates, **without any camera**:

1. **Occupancy** — how many people are in the room.
2. **Localisation** — the approximate `(x, y)` centroid of those people.

CSI describes how the wireless channel distorts each OFDM subcarrier between a
transmitter and each receive antenna. Human bodies absorb, reflect and scatter
2.4/5 GHz signals, so the *amplitude pattern across subcarriers and antennas*
changes measurably as people enter, move and leave a room. WiSense learns the
mapping from those patterns to occupancy and location.

## Data flow

```
                 ┌──────────────┐
  Wi-Fi NIC ───► │ Ingestion    │  CSIKit (.pcap/.dat)  OR  synthetic generator
  (CSI frames)   └──────┬───────┘  → (n_frames, n_channels) amplitude matrix
                        │
                 ┌──────▼───────┐
                 │ Preprocessing│  Hampel outlier removal → Butterworth low-pass
                 └──────┬───────┘  → (optional DC removal)
                        │
                 ┌──────▼───────┐
                 │ Windowing &  │  sliding window (default 32 frames, hop 8)
                 │ Feature ext. │  → 36 features/window (stats, spectral, spatial)
                 └──────┬───────┘
              ┌─────────┴──────────┐
        ┌─────▼──────┐      ┌──────▼───────┐
        │ Occupancy  │      │ Localisation │
        │ classifier │      │ regressor    │   (gated by occupancy > 0)
        └─────┬──────┘      └──────┬───────┘
              └─────────┬──────────┘
                 ┌──────▼───────┐
                 │ Pipeline     │  temporal smoothing (median count, mean x/y)
                 └──────┬───────┘
              ┌─────────┴──────────┐
        ┌─────▼──────┐      ┌──────▼───────┐
        │ REST API   │      │ Streamlit    │
        │ (FastAPI)  │      │ dashboard    │
        └────────────┘      └──────────────┘
```

## Module responsibilities

| Module | Responsibility |
|--------|----------------|
| `src/config.py` | Central dataclass-based settings, env-overridable. |
| `src/data_ingestion.py` | CSIKit loader + physically-inspired synthetic generator. |
| `src/preprocessing.py` | Hampel filter, Butterworth low-pass, DC removal. |
| `src/feature_extraction.py` | Window-level statistical / spectral / **spatial** features. |
| `src/occupancy_model.py` | RandomForest classifier + scaler (people counting). |
| `src/localization_model.py` | RandomForest multi-output regressor for `(x, y)`. |
| `src/pipeline.py` | Real-time CSI → prediction with temporal smoothing. |
| `src/train.py` | Dataset build, scene-aware split, train, evaluate, persist. |
| `app/api.py` | FastAPI REST service exporting predictions. |
| `app/dashboard.py` | Streamlit UI: live demo, CSV upload, model report. |

## Feature design

Each window yields a **fixed-length 36-D vector** independent of channel count:

* **Time-domain stats** (mean, std, var, range, median, MAD, RMS, skew, kurtosis)
  reduced to (mean, std) across channels.
* **Dynamics**: mean/std of `|Δ|` per channel — proxy for motion energy.
* **Spectral**: dominant frequency, spectral energy & entropy (Doppler-like
  signatures of human motion).
* **Cross-channel correlation** & **total variance**.
* **Spatial regions** (6 contiguous channel blocks): per-region mean & motion.
  Because CSI channels are laid out *anchor-by-anchor*, these regional aggregates
  preserve the spatial information that localisation needs — this is the single
  most impactful feature group for `(x, y)` accuracy.

## Why scene-aware evaluation?

Consecutive CSI windows from the same physical configuration are highly
correlated. A naive random train/test split leaks information and reports
over-optimistic accuracy. WiSense uses `GroupShuffleSplit` keyed on `scene_id`
so no configuration appears in both train and test — the reported metrics reflect
generalisation to **unseen** room states.

## Real hardware vs. synthetic

The synthetic generator (Rician multipath + distance-based human attenuation +
per-frame micro-motion) lets the entire stack run, train, test and demo without
special NICs — ideal for CI and onboarding. To use real captures, point the
loader at CSIKit-readable files (`load_csi_file`) and train with `--csv` on an
exported, labelled dataset. The feature/model layers are identical.
