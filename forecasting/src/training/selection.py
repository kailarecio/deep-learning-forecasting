"""
Online model selection over a mixed pool of forecasters (bandit.arms): regimes, the decision frame, and the
full-information Hedge baselines. The bandit policies themselves live in ../neuralbandit/fx_application.py.
"""
import numpy as np
import pandas as pd

from src.dto.config import VolConfig
from src.dto.enums import REGIME_INDEX, VOL_ORDER
from src.evaluation.metrics import qlike
from src.models.bandits.exp3 import to_unit_reward
from src.models.bandits.hedge import run_hedge


def vol_cutoffs(market: pd.DataFrame, end_pos: int) -> np.ndarray:
    """Tercile cut-offs of 24-hour realized variance, from data before the first test block."""
    return market['rv24'].iloc[:end_pos].quantile([1 / 3, 2 / 3]).to_numpy()


def build_decision_frame(market: pd.DataFrame, oos: pd.DataFrame, cutoffs: np.ndarray, config: VolConfig) -> pd.DataFrame:
    """
    OOS frame with context inputs, regime labels and each arm's recent QLIKE.

    Args:
        market: output of build_hourly_frame()
        oos: walk-forward forecasts (+ ensemble)
        cutoffs: vol tercile cut-offs
        config: VolConfig

    Returns:
        One row per decision hour.
    """
    dec = oos.join(market[['mid', 'rv', 'rv24', 'shock', 'rel_spread', 'trend', 'tod_sin', 'tod_cos', 'session']])
    dec['session'] = dec['session'].astype(str)
    dec['vol_level'] = np.array(VOL_ORDER, dtype=object)[np.digitize(dec['rv24'].to_numpy(), cutoffs)]
    dec['regime'] = dec['session'] + '|' + dec['vol_level']

    # recent QLIKE of each arm - the loss of the forecast made at t is only known at the end of t+1
    err_names = config.bandit.arms
    for m in err_names:
        q = qlike(dec['rv_true'], dec[m])
        dec[f'err_{m}'] = q.shift(1).rolling(config.bandit.err_window, min_periods=1).mean()
    err_cols = [f'err_{m}' for m in err_names]
    dec[err_cols] = dec[err_cols].fillna(dec[err_cols].stack().median())
    return dec


def hedge_weights(dec: pd.DataFrame, rewards: np.ndarray, reward_clip: float, eta: float | None) -> dict[str, np.ndarray]:
    """
    Full-information baselines: Hedge over the arms, and Regime-Hedge (one Hedge per session x vol-level cell).

    Args:
        dec: output of build_decision_frame()
        rewards: decisions x arms QLIKE gain over HAR, clipped to [-reward_clip, reward_clip]
        reward_clip: clip level c
        eta: Hedge learning rate (None = theory value)

    Returns:
        name -> decisions x arms weight matrix.
    """
    gains = to_unit_reward(rewards, reward_clip)
    regime_ids = dec['regime'].map(REGIME_INDEX).to_numpy(dtype=int)
    return {'Hedge': run_hedge(gains, eta), 'Regime-Hedge': run_hedge(gains, eta, cells=regime_ids)}


def log_mix(W: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Weighted geometric mean of variance forecasts (QLIKE is convex in log f)."""
    return np.exp((W * np.log(F)).sum(axis=1))
