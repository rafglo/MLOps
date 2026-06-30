from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from joblib import load
import pandas as pd
from pydantic import BaseModel, Field

from mlops_pipeline.config import load_params, paths
from mlops_pipeline.monitoring import (
    PREDICTION_COUNT,
    REQUEST_COUNT,
    observe_latency,
    prediction_summary,
    render_metrics,
)


def _to_native(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _model_path() -> Path:
    params = load_params()
    model_params = params.get("model", {})
    return paths.root / model_params.get("output_path", "models/model.joblib")


def _model_version() -> str:
    params = load_params()
    model_params = params.get("model", {})
    return os.getenv("MODEL_VERSION", str(model_params.get("version", "0.1.0")))


def _prediction_log_path() -> Path:
    return paths.logs / "predictions.jsonl"


def _expected_feature_count(model: Any) -> int | None:
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    if hasattr(model, "feature_names_in_"):
        return len(model.feature_names_in_)
    return None


def _feature_frame(model: Any, features: list[float]) -> pd.DataFrame:
    if hasattr(model, "feature_names_in_"):
        return pd.DataFrame([features], columns=list(model.feature_names_in_))
    return pd.DataFrame([features])


def _load_model() -> Any:
    model_path = _model_path()
    try:
        return load(model_path)
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Model artifact not found at {model_path}. Run `dvc repro` or "
            "`python -m mlops_pipeline.train` before starting the API."
        ) from error


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = _load_model()
    app.state.model_version = _model_version()
    app.state.expected_features = _expected_feature_count(app.state.model)
    yield


app = FastAPI(title="MLOps Pipeline API", version="0.1.0", lifespan=lifespan)


class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    prediction: Any
    predicted_probability: float | None
    model_version: str
    timestamp: str


def _request_features(payload: PredictionRequest | list[float]) -> list[float]:
    if isinstance(payload, PredictionRequest):
        return payload.features
    return payload


def _append_prediction_log(
    *,
    timestamp: str,
    input_features: list[float],
    prediction: Any,
    probability: float | None,
    latency_ms: float,
) -> None:
    log_path = _prediction_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": timestamp,
        "input_features": input_features,
        "prediction": prediction,
        "probability": probability,
        "latency_ms": latency_ms,
    }

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


@app.middleware("http")
async def collect_metrics(request, call_next):
    with observe_latency(request.url.path):
        response = await call_next(request)

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()
    return response


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "MLOps Pipeline API",
        "version": app.version,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_version": getattr(app.state, "model_version", _model_version()),
    }


@app.post("/predict", response_model=PredictionResponse)
def make_prediction(payload: PredictionRequest | list[float]) -> PredictionResponse:
    started_at = perf_counter()
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    request_features = _request_features(payload)
    expected_features = getattr(app.state, "expected_features", None)
    if expected_features is not None and len(request_features) != expected_features:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected {expected_features} features, received "
                f"{len(request_features)} features."
            ),
        )

    features = _feature_frame(model, request_features)
    prediction = _to_native(model.predict(features)[0])
    predicted_probability: float | None = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        predicted_probability = float(probabilities.max())

    timestamp = datetime.now(UTC).isoformat()
    latency_ms = round((perf_counter() - started_at) * 1000, 3)
    _append_prediction_log(
        timestamp=timestamp,
        input_features=request_features,
        prediction=prediction,
        probability=predicted_probability,
        latency_ms=latency_ms,
    )

    PREDICTION_COUNT.inc()
    return PredictionResponse(
        prediction=prediction,
        predicted_probability=predicted_probability,
        model_version=getattr(app.state, "model_version", _model_version()),
        timestamp=timestamp,
    )


@app.get("/metrics")
def metrics() -> Response:
    content, media_type = render_metrics()
    return Response(content=content, media_type=media_type)


@app.get("/monitoring/summary")
def monitoring_summary() -> dict[str, Any]:
    return prediction_summary()
