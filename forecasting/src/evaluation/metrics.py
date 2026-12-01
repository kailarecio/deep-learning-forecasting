import numpy as np
from scipy import stats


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
