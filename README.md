# 📡 WiSense AI

**Estimate room occupancy and track approximate human locations using only Wi-Fi
Channel State Information (CSI) — no cameras, no wearables.**

WiSense AI ingests CSI from commodity Wi-Fi hardware, cleans the signal, extracts
motion/spatial features, and runs two models:

- **Occupancy detection** — how many people are in the room (0–N).
- **Indoor localisation** — the approximate `(x, y)` centroid of occupants.

It ships with a **real-time pipeline**, an **interactive Streamlit dashboard**
(live occupancy + location heatmap), a **REST API** for exporting predictions,
full **training/evaluation** modules, and a **physically-inspired synthetic data
generator** so the entire stack runs end-to-end *without any special hardware*.

---

## ✨ Features

| # | Feature | Where |
|---|---------|-------|
| 1 | Wi-Fi CSI data ingestion (CSIKit + synthetic) | `src/data_ingestion.py` |
| 2 | Signal preprocessing & noise removal | `src/preprocessing.py` |
| 3 | Feature extraction from CSI signals | `src/feature_extraction.py` |
| 4 | Occupancy detection model | `src/occupancy_model.py` |
| 5 | Indoor location estimation model | `src/localization_model.py` |
| 6 | Real-time prediction pipeline | `src/pipeline.py` |
| 7 | Interactive Streamlit dashboard | `app/dashboard.py` |
| 8 | Occupancy count + location heatmap viz | `app/dashboard.py` |
| 9 | Model training & evaluation modules | `src/train.py` |
| 10 | Export predictions via REST API | `app/api.py` |

---

## 🗂 Project structure

```
wisense-ai/
├── data/
│   ├── raw/            # real CSI captures (.pcap/.dat)
│   ├── processed/      # cleaned / feature datasets
│   └── synthetic/      # generated demo datasets
├── src/                # core library
│   ├── config.py
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── occupancy_model.py
│   ├── localization_model.py
│   ├── pipeline.py
│   └── train.py
├── models/             # trained artefacts (.joblib + metadata.json)
├── app/
│   ├── api.py          # FastAPI REST service
│   └── dashboard.py    # Streamlit dashboard
├── notebooks/          # exploration & training notebooks
├── tests/              # pytest suite
├── docs/               # architecture & API docs
├── scripts/run_all.sh  # convenience launcher
├── requirements.txt
├── Dockerfile
├── Makefile
└── README.md
```

---

## 🚀 Quickstart

### 1. Install

```bash
cd wisense-ai
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

> `CSIKit` is only needed to read **real** capture files. The synthetic
> generator (used for the demo/dashboard/API) works without it.

### 2. Train the models

```bash
python -m src.train --scenes 1200 --frames-per-scene 48 --window 32 --step 8 --report
# or simply:  make train
```

This generates a synthetic dataset, preprocesses it, extracts features, trains
both models with a **scene-aware** train/test split, prints metrics, and saves
artefacts to `models/`.

### 3. Launch the dashboard

```bash
streamlit run app/dashboard.py        # or: make dashboard
```

Open http://localhost:8501 — run the **Live demo** to watch occupancy and
location update in real time, build a dwell **heatmap**, upload your own CSI CSV,
or inspect the **model report** (confusion matrix + feature importances).

### 4. Start the REST API

```bash
uvicorn app.api:app --port 8000       # or: make api
```

Try it:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/demo?seed=1
```

Swagger UI: http://localhost:8000/docs · full reference: [`docs/api.md`](docs/api.md).

---

## 🧠 How it works

CSI captures per-subcarrier, per-antenna channel response. Human bodies absorb
and scatter Wi-Fi, perturbing this response. WiSense:

1. **Cleans** CSI with a Hampel outlier filter + Butterworth low-pass.
2. **Windows** the stream and extracts a fixed 36-D feature vector blending
   statistical, spectral (Doppler-like) and **spatial (per-anchor region)**
   descriptors.
3. **Classifies** occupancy with a RandomForest, and **regresses** `(x, y)` with
   a multi-output RandomForest (gated to run only when the room is occupied).
4. **Smooths** predictions over a short temporal window for stability.

See [`docs/architecture.md`](docs/architecture.md) for the full design, including
why we use scene-aware evaluation to avoid leakage.

---

## 📊 Using real CSI hardware

1. Capture CSI with a supported NIC (Intel 5300, Atheros, Nexmon, ESP32) into a
   CSIKit-readable file.
2. Load & export it:

   ```python
   from src.data_ingestion import load_csi_file
   csi = load_csi_file("data/raw/capture.pcap")   # (n_frames, n_channels)
   ```

3. Build a labelled CSV (`csi_*` columns + `n_people`, `x`, `y`) and train:

   ```bash
   python -m src.train --csv data/processed/labelled_capture.csv --report
   ```

The preprocessing, feature, model and serving layers are identical for real and
synthetic data.

---

## 🧪 Testing

```bash
pytest -q          # or: make test
```

The suite (21 tests) covers data generation, preprocessing, feature extraction,
model save/load round-trips, training metrics, and the inference pipeline.

---

## ⚙️ Configuration

All tunables live in `src/config.py` and can be overridden via environment
variables prefixed with `WISENSE_`, e.g.:

```bash
export WISENSE_MAX_PEOPLE=8
export WISENSE_ROOM_WIDTH_M=8
export WISENSE_WINDOW_SIZE=64
```

---

## 🐳 Docker

```bash
docker build -t wisense .
docker run -p 8000:8000 wisense                       # REST API
docker run -p 8501:8501 wisense \
  streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0
```

---

## 🛠 Tech stack

Python · NumPy · Pandas · scikit-learn · SciPy · CSIKit · Streamlit · Plotly ·
FastAPI · joblib · pytest.

## 📄 License

MIT. Synthetic data is for demonstration; validate on real captures before any
production deployment.

> **Privacy note:** WiSense is camera-free by design. CSI sensing still observes
> human presence/movement — deploy responsibly and in line with local regulations.
