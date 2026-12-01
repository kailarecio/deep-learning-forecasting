"""Forest Cover Type (UCI) -> binary contexts, as in the paper: each continuous variable recoded into n_bins
equal-frequency indicators, categorical variables one-hot (10*5 + 4 wilderness + 40 soil = 94 binary inputs), 7 classes
as arms.

Every encoded row has exactly one active indicator per continuous variable, one wilderness area and one soil type, so a
context is stored as the 12 indices of its active inputs (X[i] = positions of the ones in the 94-dim binary vector)."""
import logging
import urllib.request

import numpy as np
import pandas as pd

from src.config import ROOT, DataConfig

logger = logging.getLogger(__name__)

N_CONTINUOUS, N_WILDERNESS, N_SOIL, N_CLASSES = 10, 4, 40, 7


def n_features(cfg: DataConfig) -> int:
    return N_CONTINUOUS * cfg.n_bins + N_WILDERNESS + N_SOIL


def _raw(cfg: DataConfig) -> np.ndarray:
    path = ROOT / cfg.path
    if not path.exists():
        logger.info(f'downloading {cfg.url}')
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(cfg.url, path)
    return pd.read_csv(path, header=None).to_numpy(dtype=np.int64)


def equal_frequency_bins(v: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin index in [0, n_bins) from the empirical quantiles (ties can make bins unequal)."""
    edges = np.quantile(v, np.arange(1, n_bins) / n_bins)
    return np.searchsorted(edges, v, side='right')


def load_covtype(cfg: DataConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        X: (n_rows, 12) int32 indices of the active binary inputs
        y: (n_rows,) int8 class in [0, 7)
    """
    cache = ROOT / 'data' / f'covtype_encoded_{cfg.n_bins}bins.npz'
    if cache.exists():
        z = np.load(cache)
        return z['X'], z['y']
    raw = _raw(cfg)
    cont, wild, soil = raw[:, :10], raw[:, 10:14], raw[:, 14:54]
    if not ((wild.sum(1) == 1).all() and (soil.sum(1) == 1).all()):
        raise ValueError('expected exactly one wilderness area and one soil type per row')
    X = np.empty((len(raw), N_CONTINUOUS + 2), dtype=np.int32)
    for j in range(N_CONTINUOUS):
        X[:, j] = j * cfg.n_bins + equal_frequency_bins(cont[:, j], cfg.n_bins)
    X[:, 10] = N_CONTINUOUS * cfg.n_bins + wild.argmax(1)
    X[:, 11] = N_CONTINUOUS * cfg.n_bins + N_WILDERNESS + soil.argmax(1)
    y = (raw[:, 54] - 1).astype(np.int8)
    np.savez_compressed(cache, X=X, y=y)
    return X, y


def dense(X: np.ndarray, d: int) -> np.ndarray:
    """Binary design matrix from active indices (for checks and offline baselines)."""
    out = np.zeros((len(X), d), dtype=np.float32)
    np.put_along_axis(out, X.astype(np.int64), 1.0, axis=1)
    return out
