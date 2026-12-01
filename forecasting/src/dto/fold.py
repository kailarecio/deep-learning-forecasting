from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.dto.config import VolConfig


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold: integer row positions into the hourly market frame."""
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    @property
    def fit_idx(self) -> np.ndarray:
        """Train + validation positions (for models without early stopping)."""
        return np.concatenate([self.train_idx, self.val_idx])


def get_sample_idx(market: pd.DataFrame, config: VolConfig) -> np.ndarray:
    """Positions with a full NN look-back of HAR features and a next-hour target."""
    positions = np.arange(len(market))
    has_target = market['target_rv'].notna().to_numpy()
    return positions[(positions >= config.features.har_week + config.features.lookback) & has_target]


def make_walk_forward_folds(sample_idx: np.ndarray, config: VolConfig) -> list[Fold]:
    """
    Expanding-window walk-forward folds with a 1-bar purge and an embargo before each test block.

    Args:
        sample_idx: positions of usable samples
        config: VolConfig

    Returns:
        List of Fold objects.
    """
    split = config.split
    n = len(sample_idx)
    bounds = np.linspace(int(n * split.initial_train_frac), n, split.n_folds + 1).astype(int)

    folds = []
    for k in range(split.n_folds):
        test_idx = sample_idx[bounds[k]:bounds[k + 1]]
        train_all = sample_idx[sample_idx + 1 + split.embargo < test_idx[0]]
        n_val = max(int(len(train_all) * split.val_frac), 1)
        val_idx = train_all[-n_val:]
        train_idx = train_all[train_all + 1 < val_idx[0]]
        folds.append(Fold(fold=k, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx))
    return folds
