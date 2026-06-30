from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mlops_pipeline.config import load_params, mlflow_tracking_uri, paths
from mlops_pipeline.data import TARGET_COLUMN, prepare_data
from mlops_pipeline.train import train_model


def _prediction_scores(estimator, features: pd.DataFrame):
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(features)
        if probabilities.shape[1] == 2:
            return probabilities[:, 1]
        return probabilities

    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(features)

    return None


def _flatten_metrics(metrics: dict) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                flattened[f"{key}_{nested_key}"] = float(nested_value)
        else:
            flattened[key] = float(value)
    return flattened


def evaluate_model() -> Path:
    params = load_params()
    data_params = params.get("data", {})
    model_params = params.get("model", {})
    mlflow_params = params.get("mlflow", {})

    test_file = paths.root / data_params.get("test_file", "data/processed/test.csv")
    model_path = paths.root / model_params.get("output_path", "models/model.joblib")
    metrics_path = paths.reports / "metrics.json"

    if not test_file.exists():
        prepare_data()
    if not model_path.exists():
        train_model()

    test_data = pd.read_csv(test_file)
    features = test_data.drop(columns=[TARGET_COLUMN])
    target = test_data[TARGET_COLUMN]

    estimator = load(model_path)
    predictions = estimator.predict(features)
    scores = _prediction_scores(estimator, features)
    labels = sorted(target.unique())
    average = "binary" if len(labels) == 2 else "weighted"
    matrix = confusion_matrix(target, predictions, labels=labels)

    metrics: dict[str, object] = {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, average=average, zero_division=0)),
        "recall": float(recall_score(target, predictions, average=average, zero_division=0)),
        "f1": float(f1_score(target, predictions, average=average, zero_division=0)),
    }

    if scores is not None:
        metrics["roc_auc"] = float(
            roc_auc_score(
                target,
                scores,
                multi_class="ovr" if len(labels) > 2 else "raise",
                average="weighted" if len(labels) > 2 else "macro",
            )
        )

    if matrix.shape == (2, 2):
        true_negative, false_positive, false_negative, true_positive = matrix.ravel()
        metrics["confusion_matrix"] = {
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        }
    else:
        metrics["confusion_matrix"] = {
            f"actual_{actual}_predicted_{predicted}": int(matrix[row_index, column_index])
            for row_index, actual in enumerate(labels)
            for column_index, predicted in enumerate(labels)
        }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_params.get("experiment_name", "mlops-pipeline"))
    with mlflow.start_run(run_name="evaluate"):
        mlflow.log_metrics(_flatten_metrics(metrics))

    return metrics_path


if __name__ == "__main__":
    evaluate_model()
