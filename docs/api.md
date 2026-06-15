# WiSense AI — REST API Reference

Base URL (default): `http://localhost:8000`

Start the server:

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Interactive docs (Swagger UI) are auto-generated at `/docs`.

---

## `GET /health`
Liveness probe.

**Response**
```json
{ "status": "ok", "models_ready": true, "version": "1.0.0" }
```

---

## `GET /metadata`
Returns the training metrics & config saved at train time (404 if untrained).

---

## `POST /predict`
Predict occupancy & location for a **single** CSI window.

**Body**
```json
{
  "csi": [[12.3, 11.8, ...], [12.1, 11.9, ...]],
  "smooth": true
}
```
`csi` is a 2-D array of shape `(n_frames, n_channels)`.

**Response**
```json
{
  "n_people": 3,
  "location": { "x": 2.7, "y": 2.1 },
  "confidence": 0.81,
  "timestamp": 1718352000.0
}
```
`location` is `null` when the room is predicted empty.

---

## `POST /predict/batch`
Same body as `/predict`, but slides windows across a long capture and returns a
**list** of predictions (one per window).

---

## `POST /predict/file`
Multipart upload of a CSI **CSV** with `csi_*` columns. Returns a list of
predictions (batched).

```bash
curl -F "file=@capture.csv" http://localhost:8000/predict/file
```

---

## `GET /demo?seed=0`
Generates a synthetic scene and runs a prediction (no hardware needed). The
response additionally includes `_ground_truth` for comparison.

---

## Error codes
| Code | Meaning |
|------|---------|
| 400 | Malformed input (wrong shape / no `csi_*` columns). |
| 404 | Metadata requested but models not trained. |
| 503 | Models not found — run `python -m src.train` first. |
