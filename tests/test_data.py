import json
from types import SimpleNamespace

import pandas as pd

from mlops_pipeline import data as data_module
from mlops_pipeline.data import TARGET_COLUMN


def test_prepare_data_writes_train_test_and_feature_names(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(data_module, "paths", SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(
        data_module,
        "load_params",
        lambda: {
            "data": {
                "train_file": "data/processed/train.csv",
                "test_file": "data/processed/test.csv",
                "feature_names_file": "data/reference/feature_names.json",
                "test_size": 0.2,
                "random_state": 42,
            }
        },
    )

    train_file, test_file, feature_names_file = data_module.prepare_data()

    assert train_file.exists()
    assert test_file.exists()
    assert feature_names_file.exists()

    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    feature_names = json.loads(feature_names_file.read_text(encoding="utf-8"))[
        "feature_names"
    ]

    assert TARGET_COLUMN in train.columns
    assert TARGET_COLUMN in test.columns
    assert len(train) + len(test) == 569
    assert len(feature_names) == 30
    assert set(feature_names).issubset(train.columns)
