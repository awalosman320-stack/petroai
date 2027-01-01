"""Regression pipeline: cross-validated training and held-out evaluation.

All reported metrics come from rows the model did not train on (out-of-fold).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost.sklearn import XGBRegressor

from petroai.ml.splitting import Fold, Strategy, make_folds

logger = logging.getLogger("petroai.ml.pipeline")
SEED = 42

MODEL_FACTORIES: dict[str, Callable[[], RegressorMixin]] = {
    "Linear Regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "Decision Tree": lambda: DecisionTreeRegressor(max_depth=8, random_state=SEED),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
    ),
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=SEED),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        random_state=SEED,
        n_jobs=2,
        verbosity=0,
    ),
}


@dataclass(frozen=True)
class Metrics:
    mae: float
    rmse: float
    r2: float

    @classmethod
    def of(cls, y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
        # R2 is undefined when the target barely varies (e.g. one pressure level per block).
        spread = float(np.std(y_true))
        defined = spread > 1e-4 * max(1.0, float(np.abs(np.mean(y_true))))
        return cls(
            float(mean_absolute_error(y_true, y_pred)),
            float(np.sqrt(mean_squared_error(y_true, y_pred))),
            float(r2_score(y_true, y_pred)) if defined else float("nan"),
        )


@dataclass
class ModelResult:
    name: str
    overall: Metrics  # on all out-of-fold predictions
    folds: list[Metrics]
    predictions: np.ndarray  # out-of-fold, aligned with the input rows
    importance: pd.Series  # model-internal importance (not causal)
    fitted: RegressorMixin = field(repr=False)  # refit on all rows, for saving

    @property
    def r2_fold_std(self) -> float:
        return float(np.nanstd([m.r2 for m in self.folds]))


@dataclass
class TrainingRun:
    target: str
    features: list[str]
    strategy: Strategy
    n_splits: int
    folds: list[Fold]
    results: list[ModelResult]
    y: np.ndarray
    row_index: np.ndarray

    def table(self) -> pd.DataFrame:
        return (
            pd.DataFrame(
                [
                    {
                        "Model": r.name,
                        "MAE": r.overall.mae,
                        "RMSE": r.overall.rmse,
                        "R²": r.overall.r2,
                        "R² range across folds": _r2_range(r.folds),
                    }
                    for r in self.results
                ]
            )
            .sort_values("RMSE")
            .reset_index(drop=True)
        )


def _r2_range(folds: list[Metrics]) -> str:
    values = [m.r2 for m in folds if not np.isnan(m.r2)]
    undefined = len(folds) - len(values)
    text = f"{min(values):.2f} to {max(values):.2f}" if values else "undefined"
    return text + (f" ({undefined} fold(s) undefined: constant target)" if undefined else "")


def _importance(model: RegressorMixin, features: list[str]) -> pd.Series:
    if isinstance(model, Pipeline):
        est = model[-1]
        values = np.abs(getattr(est, "coef_", np.zeros(len(features))))
    else:
        values = getattr(model, "feature_importances_", np.zeros(len(features)))
    total = values.sum()
    return pd.Series(values / total if total else values, index=features).sort_values(
        ascending=False
    )


def cross_validate(
    frame: pd.DataFrame,
    target: str,
    features: list[str],
    model_names: list[str],
    strategy: Strategy = "block",
    n_splits: int = 5,
    groups: pd.Series | None = None,
) -> TrainingRun:
    if target in features:
        raise ValueError("The target cannot also be a feature.")
    if not features:
        raise ValueError("Select at least one feature.")
    data = frame[[*features, target]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < n_splits * 10:
        raise ValueError(f"Only {len(data)} complete rows; too few for {n_splits}-fold CV.")
    x, y = data[features].to_numpy(float), data[target].to_numpy(float)
    grp = groups.loc[data.index] if groups is not None else None
    folds = make_folds(len(data), strategy, n_splits, grp)

    results = []
    for name in model_names:
        base = MODEL_FACTORIES[name]()
        oof = np.full(len(y), np.nan)
        fold_metrics = []
        for fold in folds:
            model = clone(base).fit(x[fold.train], y[fold.train])
            oof[fold.test] = model.predict(x[fold.test])
            fold_metrics.append(Metrics.of(y[fold.test], oof[fold.test]))
        final = clone(base).fit(x, y)
        results.append(
            ModelResult(
                name, Metrics.of(y, oof), fold_metrics, oof, _importance(final, features), final
            )
        )
        logger.info(
            "CV %s | %s | target=%s | R2=%.3f", strategy, name, target, results[-1].overall.r2
        )
    return TrainingRun(
        target, features, strategy, n_splits, folds, results, y, data.index.to_numpy()
    )


@dataclass(frozen=True)
class ClassificationResult:
    precision: float
    recall: float
    f1: float
    events_detected: int
    events_total: int
    predictions: np.ndarray


def classify_cv(
    frame: pd.DataFrame,
    labels: pd.Series,
    features: list[str],
    events: list[tuple[int, int]],
    n_splits: int = 5,
) -> ClassificationResult:
    """Block-based cross-validated kick classification on verified labels."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score, precision_score, recall_score

    x = frame[features].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    y = labels.reindex(frame.index).fillna(0).to_numpy(int)
    folds = make_folds(len(y), "block", n_splits)
    oof = np.zeros(len(y), dtype=int)
    for fold in folds:
        if len(np.unique(y[fold.train])) < 2:
            continue  # cannot learn without both classes; those rows stay predicted 0
        model = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
        oof[fold.test] = model.fit(x[fold.train], y[fold.train]).predict(x[fold.test])
    detected = sum(int(oof[a : b + 1].any()) for a, b in events)
    return ClassificationResult(
        float(precision_score(y, oof, zero_division=0)),
        float(recall_score(y, oof, zero_division=0)),
        float(f1_score(y, oof, zero_division=0)),
        detected,
        len(events),
        oof,
    )
