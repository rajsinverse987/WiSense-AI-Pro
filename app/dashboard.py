"""Interactive Streamlit dashboard for WiSense AI.

Features
--------
* Live (simulated) CSI stream with real-time occupancy count.
* Indoor location estimate plotted on a room map.
* Occupancy-over-time chart.
* Location heatmap accumulated across the session.
* Model metrics & feature-importance panels.
* Upload your own CSI CSV for batch inference.

Run with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import settings
from src.data_ingestion import generate_synthetic_dataset, stream_frames
from src.pipeline import WiSensePipeline

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="WiSense AI",
    page_icon="📡",
    layout="wide",
)

ROOM = settings.room


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models…")
def load_pipeline():
    """Load the trained pipeline once per session."""
    try:
        return WiSensePipeline.load(smoothing=5)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def load_metadata():
    meta_path = settings.MODELS_DIR / settings.model.metadata_file
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return None


def make_room_figure(location, count, heatmap_points):
    """Render the room map with the current estimate + accumulated heatmap."""
    fig = go.Figure()

    # Accumulated heatmap (2-D histogram of past locations).
    if heatmap_points:
        pts = np.array(heatmap_points)
        fig.add_trace(
            go.Histogram2d(
                x=pts[:, 0],
                y=pts[:, 1],
                colorscale="YlOrRd",
                nbinsx=20,
                nbinsy=18,
                opacity=0.75,
                showscale=True,
                colorbar=dict(title="Dwell"),
            )
        )

    # Anchors (access points / receivers).
    anchors = np.array(ROOM.anchors)
    fig.add_trace(
        go.Scatter(
            x=anchors[:, 0],
            y=anchors[:, 1],
            mode="markers+text",
            marker=dict(symbol="diamond", size=14, color="royalblue"),
            text=[f"AP{i}" for i in range(len(anchors))],
            textposition="top center",
            name="Access Points",
        )
    )

    # Current occupant centroid estimate.
    if location is not None and count > 0:
        fig.add_trace(
            go.Scatter(
                x=[location["x"]],
                y=[location["y"]],
                mode="markers",
                marker=dict(size=26, color="crimson", symbol="circle",
                            line=dict(width=2, color="white")),
                name=f"{count} person(s)",
            )
        )

    # Multiple people visualization

    people_x = []
    people_y = []

    if location is not None and count > 0:

       for i in range(count):
        
          people_x.append(
              max(0, min(ROOM.width_m,
                        location["x"] + np.random.uniform(-1, 1)))
        )

          people_y.append(
              max(0, min(ROOM.length_m,
                       location["y"] + np.random.uniform(-1, 1)))
        )

    fig.add_trace(
        go.Scatter(
            x=people_x,
            y=people_y,
            mode="markers+text",
            marker=dict(
                size=20,
                color="lime"
            ),
            text=[f"P{i+1}" for i in range(count)],
            textposition="top center",
            name="Detected People"
        )
    )    

    fig.update_layout(
        xaxis=dict(range=[-0.5, ROOM.width_m + 0.5], title="x (m)", constrain="domain"),
        yaxis=dict(range=[-0.5, ROOM.length_m + 0.5], title="y (m)",
                   scaleanchor="x", scaleratio=1),
        height=480,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        plot_bgcolor="rgba(245,245,250,1)",
    )
    return fig


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("📡 WiSense AI")
st.sidebar.caption("Wi-Fi CSI occupancy & localisation — camera-free sensing.")

mode = st.sidebar.radio(
    "Mode",
    ["Live demo (simulated)", "Upload CSI CSV", "Model report"],
)

pipeline = load_pipeline()
metadata = load_metadata()

if pipeline is None:
    st.sidebar.error("No trained models found.\nRun `python -m src.train` first.")
    st.title("WiSense AI")
    st.warning(
        "Models are not trained yet. Open a terminal in the project root and run:\n\n"
        "```bash\npython -m src.train --scenes 1200 --report\n```\n\n"
        "Then refresh this page."
    )
    st.stop()


# --------------------------------------------------------------------------- #
# Session state for the heatmap / history
# --------------------------------------------------------------------------- #
if "heatmap" not in st.session_state:
    st.session_state.heatmap = []
if "history" not in st.session_state:
    st.session_state.history = []


# =========================================================================== #
# MODE 1 — Live demo
# =========================================================================== #
if mode == "Live demo (simulated)":
    st.title("Live Occupancy & Location")
    st.caption(
        "A synthetic CSI stream is generated and fed through the real-time "
        "pipeline frame-by-frame — exactly as a live Wi-Fi feed would be."
    )

    c1, c2, c3 = st.sidebar.columns(3)
    n_scenes = st.sidebar.slider("Scenes", 1, 10, 4)
    frames = st.sidebar.slider("Frames / scene", 20, 100, 50)
    seed = st.sidebar.number_input("Random seed", value=int(time.time()) % 1000)
    speed = st.sidebar.slider("Playback delay (s)", 0.0, 0.5, 0.05, 0.01)
    run = st.sidebar.button("▶ Run stream", type="primary")
    if st.sidebar.button("🗑 Clear heatmap"):
        st.session_state.heatmap = []
        st.session_state.history = []

    # Layout placeholders.
    top = st.columns(4)
    count_box = top[0].empty()
    conf_box = top[1].empty()
    loc_box = top[2].empty()
    gt_box = top[3].empty()

    left, right = st.columns([3, 2])
    room_ph = left.empty()
    trend_ph = right.empty()

    if run:
        df = generate_synthetic_dataset(
            n_scenes=int(n_scenes), frames_per_scene=int(frames),
            seed=int(seed), save=False,
        )
        feat_cols = [c for c in df.columns if c.startswith("csi_")]
        win = settings.window.window_size
        step = max(1, win // 4)
        pipeline.reset()

        for start in range(0, len(df) - win + 1, step):
            chunk = df.iloc[start : start + win]
            window = chunk[feat_cols].to_numpy(dtype=float)
            result = pipeline.predict_window(window)

            gt_count = int(chunk["n_people"].round().mean())
            gt_x = chunk["x"].mean()
            gt_y = chunk["y"].mean()

            # Update metrics.
            count_box.metric("Estimated occupancy", result.n_people)
            conf_box.metric("Confidence", f"{result.confidence:.0%}")
            if result.location:
                loc_box.metric(
                    "Location (x, y)",
                    f"{result.location['x']:.1f}, {result.location['y']:.1f} m",
                )
                st.session_state.heatmap.append(
                    [result.location["x"], result.location["y"]]
                )
            else:
                loc_box.metric("Location (x, y)", "—")
            gt_box.metric("Ground truth", gt_count)

            st.session_state.history.append(
                {"t": start, "pred": result.n_people, "true": gt_count}
            )

            # Room figure.
            room_ph.plotly_chart(
                make_room_figure(result.location, result.n_people,
                                 st.session_state.heatmap),
                use_container_width=True,
            )

            # Trend chart.
            hist = pd.DataFrame(st.session_state.history).tail(60)
            trend = go.Figure()
            trend.add_trace(go.Scatter(y=hist["pred"], name="Predicted",
                                       line=dict(color="crimson")))
            trend.add_trace(go.Scatter(y=hist["true"], name="Ground truth",
                                       line=dict(color="seagreen", dash="dot")))
            trend.update_layout(height=480, title="Occupancy over time",
                                yaxis=dict(title="people",
                                           range=[-0.5, ROOM.max_people + 0.5]),
                                margin=dict(l=10, r=10, t=40, b=10),
                                legend=dict(orientation="h"))
            trend_ph.plotly_chart(trend, use_container_width=True)

            if speed:
                time.sleep(speed)
        st.success("Stream finished.")
    else:
        room_ph.plotly_chart(
            make_room_figure(None, 0, st.session_state.heatmap),
            use_container_width=True,
        )
        right.info("Press **▶ Run stream** in the sidebar to start.")


# =========================================================================== #
# MODE 2 — Upload CSV
# =========================================================================== #
elif mode == "Upload CSI CSV":
    st.title("Batch Prediction from CSI CSV")
    st.caption("Upload a CSV with `csi_*` amplitude columns (and optional labels).")

    up = st.file_uploader("CSI CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        feat_cols = [c for c in df.columns if c.startswith("csi_")]
        if not feat_cols:
            st.error("No `csi_*` columns found in the uploaded file.")
        else:
            st.write(f"Loaded **{len(df)}** frames × **{len(feat_cols)}** channels.")
            results = pipeline.predict_batch(df[feat_cols].to_numpy(dtype=float))
            out = pd.DataFrame(
                [
                    {
                        "window": i,
                        "n_people": r.n_people,
                        "x": None if not r.location else round(r.location["x"], 2),
                        "y": None if not r.location else round(r.location["y"], 2),
                        "confidence": round(r.confidence, 3),
                    }
                    for i, r in enumerate(results)
                ]
            )
            c1, c2 = st.columns(2)
            c1.metric("Avg occupancy", f"{out.n_people.mean():.1f}")
            c2.metric("Max occupancy", int(out.n_people.max()))

            pts = out.dropna(subset=["x", "y"])[["x", "y"]].values.tolist()
            st.plotly_chart(
                make_room_figure(None, 0, pts), use_container_width=True
            )
            st.dataframe(out, use_container_width=True, height=300)
            st.download_button(
                "⬇ Download predictions CSV",
                out.to_csv(index=False).encode(),
                "wisense_predictions.csv",
                "text/csv",
            )


# =========================================================================== #
# MODE 3 — Model report
# =========================================================================== #
else:
    st.title("Model Report")
    if metadata is None:
        st.warning("No metadata found. Train the models to populate this page.")
    else:
        st.caption(f"Trained at **{metadata.get('trained_at', 'unknown')}** · "
                   f"{metadata['n_train']} train / {metadata['n_test']} test windows.")

        occ = metadata["occupancy"]
        loc = metadata["localization"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Occupancy accuracy", f"{occ['accuracy']:.1%}")
        c2.metric("Occupancy F1 (macro)", f"{occ['f1_macro']:.2f}")
        c3.metric("Localisation error", f"{loc['mean_euclidean_error_m']:.2f} m")
        c4.metric("Localisation R²", f"{loc['r2']:.2f}")

        st.subheader("Occupancy confusion matrix")
        cm = np.array(occ["confusion_matrix"])
        labels = [str(i) for i in range(cm.shape[0])]
        fig = go.Figure(
            data=go.Heatmap(z=cm, x=labels, y=labels, colorscale="Blues",
                            text=cm, texttemplate="%{text}")
        )
        fig.update_layout(xaxis_title="Predicted", yaxis_title="True", height=420)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top feature importances (occupancy model)")
        try:
            imp = pipeline.occupancy.feature_importances().head(15)
            bar = go.Figure(go.Bar(x=imp.values[::-1], y=imp.index[::-1],
                                   orientation="h", marker_color="indianred"))
            bar.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(bar, use_container_width=True)
        except Exception as exc:
            st.info(f"Feature importances unavailable: {exc}")

        with st.expander("Raw metadata JSON"):
            st.json(metadata)
