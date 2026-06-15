# WiSense AI — container image (API + dashboard)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# System deps for scipy / matplotlib wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train models at build time so the image is self-contained for demos.
RUN python -m src.train --scenes 800 --frames-per-scene 48 --window 32 --step 8 || true

EXPOSE 8000 8501

# Default: launch the REST API. Override CMD to run the dashboard instead:
#   docker run -p 8501:8501 wisense streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
