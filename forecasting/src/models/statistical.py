import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from src.data.features import HAR_FEATURES
from src.dto.config import GarchConfig
from src.dto.fold import Fold


def smearing_factor(residuals: np.ndarray) -> float:
    """Duan (1983) smearing: E[exp(residual)], turns an exp(log forecast) into an unbiased variance forecast."""
    return float(np.mean(np.exp(residuals)))


def fit_predict_rw(market: pd.DataFrame, fold: Fold) -> np.ndarray:
    """Persistence: next hour's variance = this hour's realized variance."""
    return market['rv'].to_numpy()[fold.test_idx]


def fit_predict_har(feats: pd.DataFrame, fold: Fold, features: list[str] = HAR_FEATURES) -> np.ndarray:
    """
    HAR on deseasonalized log RV, OLS on train + validation rows.
    features = HAR_FEATURES (hour / day / week components) gives HAR; HARX_FEATURES gives HAR-X; HARX2_FEATURES HAR-X2.
    """
    X = np.column_stack([np.ones(len(feats)), feats[features].to_numpy()])
    y = feats['y'].to_numpy()
    beta, *_ = np.linalg.lstsq(X[fold.fit_idx], y[fold.fit_idx], rcond=None)
    smear = smearing_factor(y[fold.fit_idx] - X[fold.fit_idx] @ beta)
    return np.exp(X[fold.test_idx] @ beta) * smear * feats['s_next'].to_numpy()[fold.test_idx]


def fit_predict_garch(market: pd.DataFrame, feats: pd.DataFrame, fold: Fold, garch: GarchConfig) -> np.ndarray:
    """
    GARCH(p=1, q=1) on deseasonalized hourly returns (in bp), fitted on train + validation rows.
    The variance recursion then runs over the whole series with the fitted parameters, so the forecast
    for t+1 only uses returns up to t.
    """
    r = market['ret'].to_numpy() / np.sqrt(feats['s_now'].to_numpy()) * 1e4
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = arch_model(r[fold.fit_idx], mean='Zero', vol='GARCH', p=garch.p, q=garch.q,
                         dist=garch.dist, rescale=False).fit(disp='off')
    omega, alpha, beta = res.params['omega'], res.params['alpha[1]'], res.params['beta[1]']

    sig2_next = np.empty(len(r))              # sig2_next[t] = forecast for t+1 made at the end of t
    sig2 = np.var(r[fold.fit_idx])
    for t in range(len(r)):
        sig2 = omega + alpha * r[t] ** 2 + beta * sig2
        sig2_next[t] = sig2
    return sig2_next[fold.test_idx] / 1e8 * feats['s_next'].to_numpy()[fold.test_idx]
