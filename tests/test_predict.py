import numpy as np

from mlops_pipeline import predict as predict_module


class DummyPredictionModel:
    def predict(self, frame):
        assert list(frame.columns) == ["feature_a", "feature_b"]
        return np.array([1, 0])

    def predict_proba(self, frame):
        assert list(frame.columns) == ["feature_a", "feature_b"]
        return np.array([[0.2, 0.8], [0.7, 0.3]])


class DummyPredictionOnlyModel:
    def predict(self, frame):
        return np.array([1])


def test_predict_returns_native_predictions(monkeypatch) -> None:
    monkeypatch.setattr(predict_module, "get_model", lambda: DummyPredictionModel())

    records = [
        {"feature_a": 1.0, "feature_b": 2.0},
        {"feature_a": 3.0, "feature_b": 4.0},
    ]

    assert predict_module.predict(records) == [1, 0]


def test_predict_proba_returns_probability_lists(monkeypatch) -> None:
    monkeypatch.setattr(predict_module, "get_model", lambda: DummyPredictionModel())

    records = [
        {"feature_a": 1.0, "feature_b": 2.0},
        {"feature_a": 3.0, "feature_b": 4.0},
    ]

    assert predict_module.predict_proba(records) == [[0.2, 0.8], [0.7, 0.3]]


def test_predict_proba_returns_none_when_model_has_no_probability(monkeypatch) -> None:
    monkeypatch.setattr(
        predict_module,
        "get_model",
        lambda: DummyPredictionOnlyModel(),
    )

    assert predict_module.predict_proba([{"feature_a": 1.0, "feature_b": 2.0}]) is None
