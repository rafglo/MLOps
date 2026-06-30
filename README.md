# MLOps Pipeline

Production-oriented MLOps project for a scikit-learn classification model, with
data preparation, model training, experiment tracking, DVC pipeline orchestration,
FastAPI serving, Docker packaging, and lightweight prediction monitoring.

The project uses the scikit-learn breast cancer dataset as a reproducible example.
It trains a configurable classifier, persists the trained model, evaluates it with
standard classification metrics, exposes prediction endpoints, and logs inference
traffic for basic monitoring and drift checks.

## Architecture

```text
.
|-- api/
|   `-- main.py                  # FastAPI application and prediction endpoints
|-- data/
|   |-- raw/                     # Reserved for raw data inputs
|   |-- processed/               # Generated train.csv and test.csv
|   `-- reference/               # Feature names and reference statistics
|-- logs/
|   `-- predictions.jsonl        # Prediction request logs
|-- models/
|   `-- model.joblib             # Trained model artifact
|-- reports/
|   `-- metrics.json             # DVC-compatible evaluation metrics
|-- src/mlops_pipeline/
|   |-- data.py                  # Dataset loading and train/test split
|   |-- train.py                 # Training, MLflow logging, model persistence
|   |-- evaluate.py              # Evaluation metrics generation
|   |-- monitoring.py            # Metrics, prediction summary, drift checks
|   `-- predict.py               # Reusable model prediction helpers
|-- tests/                       # Pytest test suite
|-- params.yaml                  # Pipeline and model parameters
|-- dvc.yaml                     # DVC pipeline definition
|-- Dockerfile                   # API container image
`-- docker-compose.yml           # Local API service
```

## Setup

Create a virtual environment and install the project dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If you only want the API runtime dependencies, install:

```powershell
pip install -r requirements.txt
```

## DVC Pipeline

The DVC pipeline has three stages:

- `prepare`: creates `data/processed/train.csv`, `data/processed/test.csv`, and `data/reference/feature_names.json`
- `train`: creates `models/model.joblib` and `data/reference/reference_stats.json`
- `evaluate`: creates `reports/metrics.json`

Run the full pipeline:

```powershell
dvc repro
```

Run individual stages:

```powershell
dvc repro prepare
dvc repro train
dvc repro evaluate
```

Inspect metrics:

```powershell
dvc metrics show
```

The main configurable parameters live in `params.yaml`, including the train/test
split, model type, model hyperparameters, model output path, and MLflow experiment
name.

## MLflow Tracking

Training and evaluation log parameters, metrics, and model artifacts to MLflow.
By default, the project writes MLflow runs to the local `mlruns/` directory.

Run training manually:

```powershell
python -m mlops_pipeline.train
```

Run evaluation manually:

```powershell
python -m mlops_pipeline.evaluate
```

Start the MLflow UI:

```powershell
mlflow ui --backend-store-uri mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` and select the `mlops-pipeline` experiment.

## FastAPI Usage

Start the API locally:

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

The application loads `models/model.joblib` at startup. Create the model first
with `dvc repro` or `python -m mlops_pipeline.train`.

Available endpoints:

- `GET /`: API name and version
- `GET /health`: service and model load status
- `POST /predict`: model prediction for a numeric feature vector
- `GET /metrics`: Prometheus-compatible HTTP and prediction metrics
- `GET /monitoring/summary`: prediction summary and simple feature drift report

## Example Prediction Request

The model expects 30 numeric features from the breast cancer dataset.

```powershell
curl -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d "{
    \"features\": [
      19.55, 28.77, 133.6, 1207.0, 0.0926, 0.2063,
      0.1784, 0.1144, 0.1893, 0.06232, 0.8426, 1.199,
      7.158, 106.4, 0.006356, 0.04765, 0.03863, 0.01519,
      0.01936, 0.005252, 25.05, 36.27, 178.6, 1926.0,
      0.1281, 0.5329, 0.4251, 0.1941, 0.2818, 0.1005
    ]
  }"
```

Example response:

```json
{
  "prediction": 0,
  "predicted_probability": 1.0,
  "model_version": "0.1.0",
  "timestamp": "2026-06-30T19:45:58.650353+00:00"
}
```

The endpoint also accepts a raw JSON list of 30 numbers.

## Monitoring

Every successful prediction is appended to `logs/predictions.jsonl` with:

- timestamp
- input features
- prediction
- predicted probability
- latency in milliseconds

Get runtime metrics:

```powershell
curl http://127.0.0.1:8000/metrics
```

Get the monitoring summary:

```powershell
curl http://127.0.0.1:8000/monitoring/summary
```

The monitoring summary includes:

- total predictions
- class distribution
- average probability
- average latency
- simple feature drift by comparing recent prediction feature means against `data/reference/reference_stats.json`

Feature drift is reported per feature using recent mean, reference mean, absolute
delta, and a simple z-score threshold.

## Docker Usage

Build and run the API with Docker Compose:

```powershell
docker compose up --build
```

The API is available at `http://127.0.0.1:8000`.

Stop the service:

```powershell
docker compose down
```

The compose service mounts `./logs` into the container so prediction logs persist
between container restarts.

## Testing

Run the test suite:

```powershell
pytest
```

The tests cover data preparation, prediction helpers, and FastAPI endpoints using
FastAPI `TestClient`.
