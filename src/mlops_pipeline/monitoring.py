from __future__ import annotations

import json
from collections import Counter as ClassCounter
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Iterator

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from mlops_pipeline.config import paths

REQUEST_COUNT = Counter(
    "mlops_http_requests_total",
    "Total HTTP requests served by the API.",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "mlops_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["endpoint"],
)

PREDICTION_COUNT = Counter(
    "mlops_predictions_total",
    "Total model predictions served by the API.",
)


@contextmanager
def observe_latency(endpoint: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(perf_counter() - start)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def _read_prediction_logs(
    log_path: Path,
    recent_window: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not log_path.exists():
        return [], []

    all_entries: list[dict[str, Any]] = []
    recent_entries: deque[dict[str, Any]] = deque(maxlen=recent_window)

    with log_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            all_entries.append(entry)
            recent_entries.append(entry)

    return all_entries, list(recent_entries)


def _average(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _load_reference_stats(reference_path: Path) -> dict[str, Any]:
    if not reference_path.exists():
        return {}

    with reference_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _feature_drift(
    recent_entries: list[dict[str, Any]],
    reference_stats: dict[str, Any],
) -> dict[str, Any]:
    feature_names = reference_stats.get("feature_names", [])
    reference_features = reference_stats.get("features", {})

    feature_values: dict[str, list[float]] = {name: [] for name in feature_names}
    for entry in recent_entries:
        input_features = entry.get("input_features", [])
        if len(input_features) != len(feature_names):
            continue

        for index, feature_name in enumerate(feature_names):
            feature_values[feature_name].append(float(input_features[index]))

    drift_by_feature: dict[str, dict[str, float | bool | None]] = {}
    for feature_name, values in feature_values.items():
        if not values:
            continue

        reference_mean = reference_features.get(feature_name, {}).get("mean")
        reference_std = reference_features.get(feature_name, {}).get("std")
        recent_mean = float(mean(values))

        if reference_mean is None:
            continue

        mean_delta = recent_mean - float(reference_mean)
        z_score = None
        if reference_std not in (None, 0):
            z_score = abs(mean_delta) / float(reference_std)

        drift_by_feature[feature_name] = {
            "reference_mean": float(reference_mean),
            "recent_mean": recent_mean,
            "mean_delta": mean_delta,
            "absolute_mean_delta": abs(mean_delta),
            "z_score": z_score,
            "drift_detected": bool(z_score is not None and z_score >= 2.0),
        }

    return {
        "recent_window_size": len(recent_entries),
        "drift_threshold_z_score": 2.0,
        "features": drift_by_feature,
    }


def prediction_summary(
    log_path: Path | None = None,
    reference_path: Path | None = None,
    recent_window: int = 100,
) -> dict[str, Any]:
    log_path = log_path or paths.logs / "predictions.jsonl"
    reference_path = reference_path or paths.reference_data / "reference_stats.json"
    recent_window = max(1, recent_window)

    entries, recent_entries = _read_prediction_logs(log_path, recent_window)
    class_counts = ClassCounter(
        str(entry["prediction"]) for entry in entries if "prediction" in entry
    )
    probabilities = [
        float(entry["probability"])
        for entry in entries
        if entry.get("probability") is not None
    ]
    latencies = [
        float(entry["latency_ms"])
        for entry in entries
        if entry.get("latency_ms") is not None
    ]

    reference_stats = _load_reference_stats(reference_path)

    return {
        "total_predictions": len(entries),
        "class_distribution": dict(sorted(class_counts.items())),
        "average_probability": _average(probabilities),
        "average_latency_ms": _average(latencies),
        "feature_drift": _feature_drift(recent_entries, reference_stats),
    }
