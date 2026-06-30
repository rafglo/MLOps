from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from joblib import load

from mlops_pipeline.config import load_params, paths


def _model_path() -> str:
    params = load_params()
    model_params = params.get("model", {})
    return str(paths.root / model_params.get("output_path", "models/model.joblib"))


@lru_cache(maxsize=1)
def get_model() -> Any:
    model_path = _model_path()
    try:
        return load(model_path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "Model artifact not found. Run `dvc repro` or `python -m mlops_pipeline.train`."
        ) from error


def _to_native(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def predict(records: list[dict[str, float]]) -> list[Any]:
    frame = pd.DataFrame.from_records(records)
    return [_to_native(value) for value in get_model().predict(frame)]


def predict_proba(records: list[dict[str, float]]) -> list[list[float]] | None:
    model = get_model()
    if not hasattr(model, "predict_proba"):
        return None

    frame = pd.DataFrame.from_records(records)
    return model.predict_proba(frame).tolist()
