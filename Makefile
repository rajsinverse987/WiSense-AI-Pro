# WiSense AI — common developer tasks
.PHONY: help install train api dashboard test clean

help:
	@echo "make install    - install dependencies"
	@echo "make train      - generate synthetic data and train models"
	@echo "make api        - run the FastAPI REST server (:8000)"
	@echo "make dashboard  - run the Streamlit dashboard (:8501)"
	@echo "make test       - run the test suite"
	@echo "make clean      - remove trained models & caches"

install:
	pip install -r requirements.txt

train:
	python -m src.train --scenes 1200 --frames-per-scene 48 --window 32 --step 8 --report

api:
	uvicorn app.api:app --host 0.0.0.0 --port 8000

dashboard:
	streamlit run app/dashboard.py --server.port 8501

test:
	pytest -q

clean:
	rm -f models/*.joblib models/*.json
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
