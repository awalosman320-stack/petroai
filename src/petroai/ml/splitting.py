"""Train/test splitting strategies.

Sequential logs (rows ordered by depth or time) must not be split at random:
neighbouring rows are almost identical, so a random split lets the model "see"
the test rows during training. Use contiguous blocks, or whole wells.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

Strategy = Literal["block", "well", "random"]

STRATEGY_HELP = {
    "block": "Contiguous depth/time blocks. Each fold tests on a block the model never saw. "
    "Recommended for a single well.",
    "well": "Whole wells held out. Recommended when the data covers several wells.",
    "random": "Random rows. Shown for comparison only: on sequential data it leaks "
    "information and inflates scores.",
}


@dataclass(frozen=True)
class Fold:
    number: int
    train: np.ndarray  # positions
    test: np.ndarray


def make_folds(
    n_rows: int,
    strategy: Strategy,
    n_splits: int = 5,
    groups: pd.Series | None = None,
    seed: int = 42,
) -> list[Fold]:
    if n_rows < n_splits * 2:
        raise ValueError(f"Need at least {n_splits * 2} rows for {n_splits} folds.")
    positions = np.arange(n_rows)
    splitter: Iterator[tuple[np.ndarray, np.ndarray]]
    if strategy == "block":
        splitter = KFold(n_splits=n_splits, shuffle=False).split(positions)
    elif strategy == "random":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(positions)
    elif strategy == "well":
        if groups is None:
            raise ValueError("Well-based splitting needs a well identifier column.")
        n_groups = groups.nunique()
        if n_groups < 2:
            raise ValueError("Well-based splitting needs at least two wells.")
        splitter = GroupKFold(n_splits=min(n_splits, n_groups)).split(positions, groups=groups)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return [Fold(i + 1, train, test) for i, (train, test) in enumerate(splitter)]


def neighbour_leak_share(folds: list[Fold]) -> float:
    """Share of test rows whose immediate neighbour row is in the training set."""
    leaked, total = 0, 0
    for fold in folds:
        train = set(fold.train.tolist())
        for pos in fold.test.tolist():
            total += 1
            if pos - 1 in train or pos + 1 in train:
                leaked += 1
    return leaked / total if total else 0.0
