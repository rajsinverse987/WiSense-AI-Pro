#!/usr/bin/env bash
# Convenience launcher for WiSense AI.
# Usage:
#   ./scripts/run_all.sh train      # generate data + train models
#   ./scripts/run_all.sh api        # start the REST API on :8000
#   ./scripts/run_all.sh dashboard  # start the Streamlit dashboard on :8501
#   ./scripts/run_all.sh test       # run the test suite
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-help}" in
  train)
    python -m src.train --scenes "${SCENES:-1200}" --frames-per-scene 48 \
      --window 32 --step 8 --report
    ;;
  api)
    uvicorn app.api:app --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  dashboard)
    streamlit run app/dashboard.py --server.port "${PORT:-8501}"
    ;;
  test)
    pytest -q
    ;;
  *)
    echo "Usage: $0 {train|api|dashboard|test}"
    exit 1
    ;;
esac
