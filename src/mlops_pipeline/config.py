from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = ROOT_DIR
    raw_data: Path = ROOT_DIR / "data" / "raw"
    processed_data: Path = ROOT_DIR / "data" / "processed"
    reference_data: Path = ROOT_DIR / "data" / "reference"
    models: Path = ROOT_DIR / "models"
    reports: Path = ROOT_DIR / "reports"
    logs: Path = ROOT_DIR / "logs"


paths = ProjectPaths()


def load_params(path: Path = ROOT_DIR / "params.yaml") -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def mlflow_tracking_uri() -> str:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    configured_uri = os.getenv("MLFLOW_TRACKING_URI")
    if configured_uri:
        return configured_uri

    return (paths.root / "mlruns").resolve().as_uri()
