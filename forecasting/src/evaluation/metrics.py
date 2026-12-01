import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from src.dto.config import VolConfig
from src.dto.enums import BENCH, ModelName


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """QLIKE loss per observation (Patton, 2011 normalisation: >= 0, zero at f = rv)."""
    ratio = rv / f
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_model: np.ndarray, loss_bench: np.ndarray, lags: int) -> tuple[float, float]:
    """
    One-sided Diebold-Mariano test on loss differentials with a Newey-West (Bartlett) long-run variance.

    Args:
        loss_model: per-observation loss of the candidate
        loss_bench: per-observation loss of the benchmark
        lags: Bartlett lags

    Returns:
        (DM statistic, p-value for H1: the model's expected loss is smaller).
    """
    d = loss_model - loss_bench
    T = len(d)
    d_c = d - d.mean()
    lags = min(lags, T - 1)
    lrv = d_c @ d_c / T + 2 * sum((1 - k / (lags + 1)) * (d_c[k:] @ d_c[:T - k]) / T for k in range(1, lags + 1))
    if lrv <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(lrv / T)
    return stat, stats.t.cdf(stat, df=T - 1)


def forecast_table(rv: np.ndarray, forecasts: dict[str, np.ndarray], config: VolConfig) -> pd.DataFrame:
    """
    Accuracy of every variance forecast vs HAR (and RW for context).

    Args:
        rv: realized variance
        forecasts: name -> variance forecast aligned with rv (must contain HAR and RW)
        config: VolConfig

    Returns:
        One row per forecast.
    """
    lags = config.eval.dm_lags
    q_bench, se_bench = qlike(rv, forecasts[BENCH]), (rv - forecasts[BENCH]) ** 2
    q_rw = qlike(rv, forecasts[ModelName.RW.value])
    rows = []
    for name, f in forecasts.items():
        q, se = qlike(rv, f), (rv - f) ** 2
        is_bench = name == BENCH
        dm_q = (np.nan, np.nan) if is_bench else diebold_mariano(q, q_bench, lags)
        rows.append({
            'model': name,
            'qlike': q.mean(),
            'qlike_ratio_vs_HAR': q.mean() / q_bench.mean(),
            'mse_ratio_vs_HAR': se.mean() / se_bench.mean(),
            'qlike_ratio_vs_RW': q.mean() / q_rw.mean(),
            'mz_r2_log': np.corrcoef(np.log(rv), np.log(f))[0, 1] ** 2,
            'dm_qlike_stat': dm_q[0],
            'dm_qlike_p': dm_q[1],
            'dm_mse_p': np.nan if is_bench else diebold_mariano(se, se_bench, lags)[1],
        })
    return pd.DataFrame(rows).set_index('model')


def mcs_table(losses: pd.DataFrame, config: VolConfig) -> pd.DataFrame:
    """Model Confidence Set (range statistic, stationary block bootstrap) on per-hour losses."""
    mcs_cfg = config.eval.mcs
    mcs = MCS(losses, size=mcs_cfg.size, reps=mcs_cfg.reps, block_size=mcs_cfg.block_size,
              method='R', bootstrap='stationary', seed=config.seed)
    mcs.compute()
    out = mcs.pvalues.rename(columns={'Pvalue': 'mcs_pvalue'})
    out['in_mcs'] = out.index.isin(mcs.included)
    out['mean_loss'] = losses.mean().reindex(out.index)
    return out.sort_values('mean_loss').rename_axis('model')


def qlike_losses(rv: np.ndarray, forecasts: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-hour QLIKE of every forecast (input to mcs_table)."""
    return pd.DataFrame({name: qlike(rv, f) for name, f in forecasts.items()})


def qlike_gain(frame: pd.DataFrame, name: str) -> pd.Series:
    """Per-hour QLIKE(HAR) - QLIKE(model) (positive = the model beat HAR that hour)."""
    rv = frame['rv_true']
    return qlike(rv, frame[BENCH]) - qlike(rv, frame[name])


def cumulative_daily(s: pd.Series) -> pd.Series:
    """Cumulative sum of a per-hour series, sampled at each day's last hour."""
    return s.cumsum().resample('D').last().dropna()
