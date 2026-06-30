import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

import api.main as api_main


class DummyApiModel:
    n_features_in_ = 3

    def predict(self, features):
        return [1]

    def predict_proba(self, features):
        return np.array([[0.2, 0.8]])


def _client(monkeypatch, prediction_log_path: Path):
    monkeypatch.setattr(api_main, "_load_model", lambda: DummyApiModel())
    monkeypatch.setattr(api_main, "_model_version", lambda: "test-version")
    monkeypatch.setattr(api_main, "_prediction_log_path", lambda: prediction_log_path)
    monkeypatch.setattr(
        api_main,
        "prediction_summary",
        lambda: {
            "total_predictions": 0,
            "class_distribution": {},
            "average_probability": None,
            "average_latency_ms": None,
            "feature_drift": {"features": {}},
        },
    )
    return TestClient(api_main.app)


def test_health_endpoint(monkeypatch, tmp_path) -> None:
    with _client(monkeypatch, tmp_path / "predictions.jsonl") as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "test-version",
    }


def test_predict_endpoint(monkeypatch, tmp_path) -> None:
    log_path = tmp_path / "predictions.jsonl"

    with _client(monkeypatch, log_path) as client:
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 1
    assert body["predicted_probability"] == 0.8
    assert body["model_version"] == "test-version"
    assert "timestamp" in body

    last_entry = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert last_entry["timestamp"] == body["timestamp"]
    assert last_entry["input_features"] == [1.0, 2.0, 3.0]
    assert last_entry["prediction"] == 1
    assert last_entry["probability"] == 0.8
    assert last_entry["latency_ms"] >= 0


def test_predict_accepts_raw_feature_list(monkeypatch, tmp_path) -> None:
    with _client(monkeypatch, tmp_path / "predictions.jsonl") as client:
        response = client.post("/predict", json=[1.0, 2.0, 3.0])

    assert response.status_code == 200


def test_predict_rejects_wrong_feature_count(monkeypatch, tmp_path) -> None:
    with _client(monkeypatch, tmp_path / "predictions.jsonl") as client:
        response = client.post("/predict", json={"features": [1.0, 2.0]})

    assert response.status_code == 422
    assert response.json()["detail"] == "Expected 3 features, received 2 features."


def test_root_endpoint(monkeypatch, tmp_path) -> None:
    with _client(monkeypatch, tmp_path / "predictions.jsonl") as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json()["name"] == "MLOps Pipeline API"


def test_metrics_endpoint(monkeypatch, tmp_path) -> None:
    with _client(monkeypatch, tmp_path / "predictions.jsonl") as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_monitoring_summary_endpoint(monkeypatch, tmp_path) -> None:
    with _client(monkeypatch, tmp_path / "predictions.jsonl") as client:
        response = client.get("/monitoring/summary")

    assert response.status_code == 200
    body = response.json()
    assert "total_predictions" in body
    assert "class_distribution" in body
    assert "average_probability" in body
    assert "average_latency_ms" in body
    assert "feature_drift" in body
