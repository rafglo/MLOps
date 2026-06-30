from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from mlops_pipeline.config import load_params, paths

TARGET_COLUMN = "target"


def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    dataset = load_breast_cancer()
    feature_names = list(dataset.feature_names)
    frame = pd.DataFrame(dataset.data, columns=feature_names)
    frame[TARGET_COLUMN] = dataset.target
    return frame, feature_names


def prepare_data() -> tuple[Path, Path, Path]:
    params = load_params()
    data_params = params.get("data", {})

    train_file = paths.root / data_params.get("train_file", "data/processed/train.csv")
    test_file = paths.root / data_params.get("test_file", "data/processed/test.csv")
    feature_names_file = paths.root / data_params.get(
        "feature_names_file", "data/reference/feature_names.json"
    )

    dataset, feature_names = load_dataset()
    train, test = train_test_split(
        dataset,
        test_size=data_params.get("test_size", 0.2),
        random_state=data_params.get("random_state", 42),
        stratify=dataset[TARGET_COLUMN],
    )

    train_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.parent.mkdir(parents=True, exist_ok=True)
    feature_names_file.parent.mkdir(parents=True, exist_ok=True)

    train.to_csv(train_file, index=False)
    test.to_csv(test_file, index=False)
    feature_names_file.write_text(
        json.dumps({"feature_names": feature_names}, indent=2),
        encoding="utf-8",
    )

    return train_file, test_file, feature_names_file


if __name__ == "__main__":
    prepare_data()
