"""Save and load trained models with metadata describing exactly how they were made."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import sklearn
import xgboost

import petroai
from petroai.ml.pipeline import ModelResult, TrainingRun


def save_model(
    run: TrainingRun,
    result: ModelResult,
    models_dir: Path,
    dataset: dict[str, Any],
    leakage_credible: bool,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", f"{run.target}_{result.name}".lower()).strip("_")
    path = models_dir / f"{slug}_{stamp}.joblib"
    joblib.dump(result.fitted, path)
    meta = {
        "model": result.name,
        "target": run.target,
        "features": run.features,
        "split_strategy": run.strategy,
        "n_splits": run.n_splits,
        "held_out_metrics": {
            "mae": result.overall.mae,
            "rmse": result.overall.rmse,
            "r2": result.overall.r2,
        },
        "fold_r2": [m.r2 for m in result.folds],
        "leakage_checks_passed": leakage_credible,
        "dataset": dataset,
        "created_utc": stamp,
        "versions": {
            "petroai": petroai.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_model(path: Path, models_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Load a model saved by PETROAI.

    joblib files can execute code when loaded, so only files inside PETROAI's own models
    folder are accepted. Never load model files received from other people.
    """
    resolved, root = path.resolve(), models_dir.resolve()
    if root not in resolved.parents:
        raise ValueError("Models can only be loaded from PETROAI's models folder.")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return joblib.load(path), meta


def list_models(models_dir: Path) -> list[Path]:
    return sorted(models_dir.glob("*.joblib"), reverse=True)
