from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from mlops_pipeline.config import load_params, mlflow_tracking_uri, paths
from mlops_pipeline.data import TARGET_COLUMN, prepare_data


def _flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_params(value, name))
        else:
            flattened[name] = value
    return flattened


def _build_estimator(train_params: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    model_type = train_params.get("model_type", "random_forest")
    random_state = train_params.get("random_state", 42)
    normalized_model_type = str(model_type).lower().replace("-", "_")

    if normalized_model_type in {"random_forest", "randomforest", "rf"}:
        random_forest_params = train_params.get("random_forest", {})
        estimator_params = {
            "n_estimators": random_forest_params.get(
                "n_estimators", train_params.get("n_estimators", 100)
            ),
            "max_depth": random_forest_params.get("max_depth", train_params.get("max_depth")),
            "random_state": random_state,
        }
        return RandomForestClassifier(**estimator_params), {
            "model_type": "random_forest",
            **estimator_params,
        }

    if normalized_model_type in {"logistic_regression", "logistic", "lr"}:
        logistic_params = train_params.get("logistic_regression", {})
        estimator_params = {
            "C": logistic_params.get("C", train_params.get("C", 1.0)),
            "max_iter": logistic_params.get("max_iter", train_params.get("max_iter", 1000)),
            "solver": logistic_params.get("solver", train_params.get("solver", "lbfgs")),
            "random_state": random_state,
        }
        return LogisticRegression(**estimator_params), {
            "model_type": "logistic_regression",
            **estimator_params,
        }

    raise ValueError(
        "Unsupported train.model_type. Use 'random_forest' or 'logistic_regression'."
    )


def _classification_metrics(
    estimator: Any,
    features: pd.DataFrame,
    target: pd.Series,
    prefix: str,
) -> dict[str, float]:
    predictions = estimator.predict(features)
    metrics = {
        f"{prefix}_accuracy": float(accuracy_score(target, predictions)),
        f"{prefix}_f1": float(f1_score(target, predictions, average="weighted")),
    }

    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(features)
        if probabilities.shape[1] == 2:
            metrics[f"{prefix}_roc_auc"] = float(roc_auc_score(target, probabilities[:, 1]))

    return metrics


def _save_reference_stats(features: pd.DataFrame, output_path: Path) -> Path:
    stats = {
        "row_count": int(len(features)),
        "feature_count": int(features.shape[1]),
        "feature_names": list(features.columns),
        "features": {},
    }

    for column in features.columns:
        series = features[column]
        stats["features"][column] = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "missing_count": int(series.isna().sum()),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return output_path


def train_model() -> Path:
    params = load_params()
    data_params = params.get("data", {})
    train_params = params.get("train", {})
    model_params = params.get("model", {})
    mlflow_params = params.get("mlflow", {})

    train_file = paths.root / data_params.get("train_file", "data/processed/train.csv")
    test_file = paths.root / data_params.get("test_file", "data/processed/test.csv")
    reference_stats_file = paths.root / data_params.get(
        "reference_stats_file", "data/reference/reference_stats.json"
    )
    model_path = paths.root / model_params.get("output_path", "models/model.joblib")

    if not train_file.exists() or not test_file.exists():
        prepare_data()

    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)
    train_features = train_data.drop(columns=[TARGET_COLUMN])
    train_target = train_data[TARGET_COLUMN]
    test_features = test_data.drop(columns=[TARGET_COLUMN])
    test_target = test_data[TARGET_COLUMN]

    estimator, estimator_params = _build_estimator(train_params)
    estimator.fit(train_features, train_target)

    metrics = {
        **_classification_metrics(estimator, train_features, train_target, "train"),
        **_classification_metrics(estimator, test_features, test_target, "test"),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(estimator, model_path)
    reference_stats_path = _save_reference_stats(train_features, reference_stats_file)

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(mlflow_params.get("experiment_name", "mlops-pipeline"))

    run_name = mlflow_params.get("run_name", f"train-{estimator_params['model_type']}")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            _flatten_params(
                {
                    "train": train_params,
                    "estimator": estimator_params,
                    "model": model_params,
                }
            )
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(estimator, name="model")
        mlflow.log_artifact(str(model_path), artifact_path="artifacts")
        mlflow.log_artifact(str(reference_stats_path), artifact_path="artifacts")

    return model_path


if __name__ == "__main__":
    train_model()
