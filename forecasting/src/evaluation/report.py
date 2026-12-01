"""Cross-pair result tables for vol_bandits.ipynb."""
import numpy as np
import pandas as pd

from src.data.features import to_ann_vol_pct
from src.dto.config import VolConfig
from src.dto.enums import ARM_NAMES, BENCH, HAR_X, HAR_X2, REGIMES, SESSION_ORDER, VOL_ORDER, PolicyName, rv_twin
from src.evaluation.metrics import diebold_mariano, forecast_table, mcs_table, qlike, qlike_losses
from src.training.selection import Selection, hindsight_forecasts, log_mix, seed_ratios, vol_cutoffs
from src.training.walk_forward import Forecasts, PairData

ECONOMETRIC: list[str] = ['HAR', 'GARCH']


def stars(p: float) -> str:
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


# ---------- data ----------

def data_summary(data: dict[str, PairData], config: VolConfig) -> pd.DataFrame:
    """One row per pair: sample, out-of-sample hours, typical volatility and spread."""
    rows = []
    for pair, d in data.items():
        m = d.market
        rows.append({'pair': pair, 'first hour': f'{m.index[0]:%Y-%m-%d}', 'last hour': f'{m.index[-1]:%Y-%m-%d}',
                     'hours': len(m), 'test hours': sum(len(f.test_idx) for f in d.folds),
                     'median hourly vol (ann. %)': float(to_ann_vol_pct(m['rv'].median(), config)),
                     'median spread (bp)': m['rel_spread'].median() * 1e4})
    return pd.DataFrame(rows).set_index('pair')


# ---------- accuracy ----------

def accuracy_by_pair(forecasts: dict[str, Forecasts], models: list[str], config: VolConfig) -> dict[str, pd.DataFrame]:
    """
    Accuracy of every model in every pair.

    Returns:
        metric -> DataFrame (rows = models, columns = pairs). Metrics: qlike_ratio / mse_ratio (vs HAR), qlike_p / mse_p
        (one-sided DM p-value, H1: more accurate than HAR), mz_r2_log, in_mcs (90% Model Confidence Set on QLIKE).
    """
    out: dict[str, dict[str, pd.Series]] = {}
    for pair, fc in forecasts.items():
        rv = fc.oos['rv_true'].to_numpy()
        f = {m: fc.oos[m].to_numpy() for m in dict.fromkeys(['RW', BENCH, *models])}
        t = forecast_table(rv, f, config).loc[models]
        mcs = mcs_table(qlike_losses(rv, {m: f[m] for m in models}), config)
        for col, metric in [('qlike_ratio_vs_HAR', 'qlike_ratio'), ('mse_ratio_vs_HAR', 'mse_ratio'),
                            ('dm_qlike_p', 'qlike_p'), ('dm_mse_p', 'mse_p'), ('mz_r2_log', 'mz_r2_log')]:
            out.setdefault(metric, {})[pair] = t[col]
        out.setdefault('in_mcs', {})[pair] = mcs['in_mcs'].reindex(models)
    return {k: pd.DataFrame(v).rename_axis('model') for k, v in out.items()}


def accuracy_summary(acc: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Display table: per pair, QLIKE and MSE ratio vs HAR with DM stars, and Model Confidence Set membership."""
    cols = {}
    for pair in acc['qlike_ratio'].columns:
        for metric, ratio, p in [('QLIKE', 'qlike_ratio', 'qlike_p'), ('MSE', 'mse_ratio', 'mse_p')]:
            cols[(pair, metric)] = [f'{r:.3f}{stars(pv) if pv == pv else ""}'
                                    for r, pv in zip(acc[ratio][pair], acc[p][pair])]
        cols[(pair, 'MCS')] = ['✓' if v else '' for v in acc['in_mcs'][pair]]
    return pd.DataFrame(cols, index=acc['qlike_ratio'].index)


def dm_matrix(oos: pd.DataFrame, models: list[str], lags: int, loss: str = 'qlike') -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pairwise Diebold-Mariano tests. stat[row, col] < 0 = the row model has the lower loss.

    Returns:
        (DM statistics, two-sided p-values), models x models.
    """
    rv = oos['rv_true'].to_numpy()
    L = {m: qlike(rv, oos[m].to_numpy()) if loss == 'qlike' else (rv - oos[m].to_numpy()) ** 2 for m in models}
    stat = pd.DataFrame(np.nan, index=models, columns=models)
    p2 = stat.copy()
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            s, p = diebold_mariano(L[a], L[b], lags)
            stat.loc[a, b], stat.loc[b, a] = s, -s
            p2.loc[a, b] = p2.loc[b, a] = 2 * min(p, 1 - p)
    return stat, p2


# ---------- error size ----------

def vol_error_table(forecasts: dict[str, Forecasts], models: list[str], config: VolConfig) -> pd.DataFrame:
    """
    Forecast errors in volatility units (annualised %): what an hourly miss looks like.

    Returns:
        Rows (pair, model): realized-vol median, median / mean absolute error in vol points, median % error,
        share of hours within +-20% of realized vol, mean bias (forecast - realized, vol points).
    """
    rows = []
    for pair, fc in forecasts.items():
        vol = to_ann_vol_pct(fc.oos['rv_true'].to_numpy(), config)
        for m in models:
            vf = to_ann_vol_pct(fc.oos[m].to_numpy(), config)
            err, rel = vf - vol, vf / vol - 1
            rows.append({'pair': pair, 'model': m, 'median realized vol': np.median(vol),
                         'median abs err (pts)': np.median(np.abs(err)), 'mean abs err (pts)': np.mean(np.abs(err)),
                         'median % err': np.median(np.abs(rel)) * 100,
                         'within 20% (% hours)': np.mean(np.abs(rel) < 0.2) * 100, 'bias (pts)': np.mean(err)})
    return pd.DataFrame(rows).set_index(['pair', 'model'])


def perfect_forecast_error(n_returns: int = 12, n_sim: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """
    Error of a forecast that knows the true variance exactly, measured against an hour's realized vol from n_returns
    5-minute returns: the floor set by measurement noise in RV alone (normal and fat-tailed t(5) returns).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for label, r in [('normal returns', rng.standard_normal((n_sim, n_returns))),
                     ('t(5) returns', rng.standard_t(5, (n_sim, n_returns)) / np.sqrt(5 / 3))]:
        realized_vol = np.sqrt((r ** 2).mean(axis=1))          # true vol = 1
        rel = 1 / realized_vol - 1
        rows.append({'perfect forecast': label, 'median % err': np.median(np.abs(rel)) * 100,
                     'within 20% (% hours)': np.mean(np.abs(rel) < 0.2) * 100})
    return pd.DataFrame(rows).set_index('perfect forecast')


def ratio_by_vol_level(data: dict[str, PairData], forecasts: dict[str, Forecasts], models: list[str]) -> pd.DataFrame:
    """
    QLIKE ratio vs HAR by volatility level known at forecast time (terciles of trailing 24h RV, pre-test cut-offs).

    Returns:
        Rows (pair, vol level), columns models.
    """
    parts = []
    for pair, fc in forecasts.items():
        d = data[pair]
        rv24 = d.market['rv24'].reindex(fc.oos.index).to_numpy()
        level = pd.Series(np.array(VOL_ORDER, dtype=object)[np.digitize(rv24, vol_cutoffs(d.market, d.oos_start))],
                          index=fc.oos.index)
        rv = fc.oos['rv_true']
        q_har = qlike(rv, fc.oos[BENCH]).groupby(level).mean()
        t = pd.DataFrame({m: qlike(rv, fc.oos[m]).groupby(level).mean() / q_har for m in models}).reindex(VOL_ORDER)
        parts.append(t.assign(pair=pair).rename_axis('vol level').reset_index())
    return pd.concat(parts).set_index(['pair', 'vol level'])


# ---------- ablation ----------

def ablation_by_pair(forecasts: dict[str, Forecasts], config: VolConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The 2x2 ablation {linear, network} x {RV lags only, all inputs}, for every network, in every pair. A network and
    its linear counterpart see the same inputs: {arm}_RV and HAR the RV lags, {arm} and HAR-X all inputs.
    HAR-X2 (HAR-X + hand-made nonlinear terms) checks whether a linear model can close the gap on its own.

    Returns:
        (grid: QLIKE ratio vs HAR, rows = models, columns = pairs;
         effects: rows (effect, comparison), columns (pair, 'ratio' | 'p'): QLIKE ratio and two-sided DM p-value)
    """
    grid_models = [BENCH, HAR_X, HAR_X2] + [m for arm in ARM_NAMES for m in (rv_twin(arm), arm)]
    effects = [('extra inputs, linear', HAR_X, BENCH)]
    effects += [('extra inputs, network', arm, rv_twin(arm)) for arm in ARM_NAMES]
    effects += [('network vs linear, RV lags only', rv_twin(arm), BENCH) for arm in ARM_NAMES]
    effects += [('network vs linear, all inputs', arm, HAR_X) for arm in ARM_NAMES]
    effects += [('network vs linear + nonlinear terms', arm, HAR_X2) for arm in ARM_NAMES]

    grid, eff = {}, {}
    for pair, fc in forecasts.items():
        rv = fc.oos['rv_true'].to_numpy()
        q = {m: qlike(rv, fc.oos[m].to_numpy()) for m in grid_models}
        grid[pair] = pd.Series({m: q[m].mean() / q[BENCH].mean() for m in grid_models})
        ratio, p2 = {}, {}
        for effect, a, b in effects:
            _, p = diebold_mariano(q[a], q[b], config.eval.dm_lags)
            ratio[(effect, f'{a} vs {b}')], p2[(effect, f'{a} vs {b}')] = q[a].mean() / q[b].mean(), 2 * min(p, 1 - p)
        eff[(pair, 'ratio')], eff[(pair, 'p')] = ratio, p2
    effects_table = pd.DataFrame(eff)
    effects_table.index.names = ['effect', 'comparison']
    return pd.DataFrame(grid).rename_axis('model'), effects_table


# ---------- model selection ----------

POLICY_KIND: dict[str, str] = {
    PolicyName.NB2.value: 'NeuralBandit (paper): bandit feedback, context',
    PolicyName.NB3.value: 'NeuralBandit (paper): bandit feedback, context',
    PolicyName.EXP3.value: 'bandit feedback, no context',
    PolicyName.HEDGE_DRAW.value: 'full information, picks one',
    PolicyName.HEDGE.value: 'full information, combines',
    PolicyName.REGIME_HEDGE.value: 'full information, combines per regime',
}


def _ratio(rv: np.ndarray, f: np.ndarray, q_har: float) -> float:
    return qlike(rv, f).mean() / q_har


def selection_table(selection: dict[str, Selection], config: VolConfig) -> pd.DataFrame:
    """
    QLIKE ratio vs HAR of every policy (mean over seeds) next to the fixed forecasts of the pool and the hindsight bounds.

    Returns:
        Rows = forecasts / policies in ladder order, columns (pair, 'ratio' | 'seed sd'), plus a 'kind' column.
    """
    arms = config.bandit.arms
    cols, kinds = {}, {}
    for pair, sel in selection.items():
        dec = sel.dec
        rv, F, f_har = dec['rv_true'].to_numpy(), dec[arms].to_numpy(), dec[BENCH].to_numpy()
        q_har = qlike(rv, f_har).mean()
        ratio, sd = {}, {}
        for a in arms:
            ratio[a], sd[a], kinds[a] = _ratio(rv, dec[a].to_numpy(), q_har), np.nan, 'fixed forecast'
        for policy in PolicyName:
            name = policy.value
            if name in sel.choices:
                r = seed_ratios(sel.choices[name], rv, F, f_har)
                ratio[name], sd[name] = r.mean(), r.std(ddof=1) if len(r) > 1 else np.nan
            else:
                ratio[name], sd[name] = _ratio(rv, log_mix(sel.weights[name], F), q_har), np.nan
            kinds[name] = POLICY_KIND[name]
        for name, f in hindsight_forecasts(dec, rv, F).items():
            ratio[name], sd[name], kinds[name] = _ratio(rv, f, q_har), np.nan, 'hindsight (unreachable)'
        cols[(pair, 'ratio')], cols[(pair, 'seed sd')] = ratio, sd
    out = pd.DataFrame(cols)
    out.insert(0, 'kind', [kinds[n] for n in out.index])
    return out.rename_axis('forecast')


def econometric_weight_by_regime(selection: dict[str, Selection], config: VolConfig) -> dict[str, pd.DataFrame]:
    """
    regime_hedge: mean weight on the econometric models (HAR + GARCH) per regime cell, over the
    second half of the out-of-sample period (after the weights have had time to learn).

    Returns:
        pair -> sessions x vol-level grid of weights in [0, 1].
    """
    arms = config.bandit.arms
    econ = [arms.index(m) for m in ECONOMETRIC if m in arms]
    out = {}
    for pair, sel in selection.items():
        W, ids = sel.weights[PolicyName.REGIME_HEDGE.value], sel.regime_ids
        late = np.arange(len(ids)) >= len(ids) // 2
        grid = pd.DataFrame(np.nan, index=SESSION_ORDER, columns=VOL_ORDER)
        for i, r in enumerate(REGIMES):
            mask = (ids == i) & late
            if mask.any():
                s, v = r.split('|')
                grid.loc[s, v] = W[mask][:, econ].sum(axis=1).mean()
        out[pair] = grid
    return out


def ratio_grid_by_regime(data: dict[str, PairData], forecasts: dict[str, Forecasts], model: str) -> dict[str, pd.DataFrame]:
    """QLIKE ratio of one model vs HAR per regime cell (session x vol level known at forecast time), per pair."""
    out = {}
    for pair, fc in forecasts.items():
        d = data[pair]
        idx = fc.oos.index
        level = np.array(VOL_ORDER, dtype=object)[np.digitize(d.market['rv24'].reindex(idx).to_numpy(),
                                                              vol_cutoffs(d.market, d.oos_start))]
        keys = [d.market['session'].reindex(idx).astype(str).to_numpy(), level]
        rv = fc.oos['rv_true']
        ratio = (qlike(rv, fc.oos[model]).groupby(keys).mean() / qlike(rv, fc.oos[BENCH]).groupby(keys).mean())
        out[pair] = ratio.unstack().reindex(index=SESSION_ORDER, columns=VOL_ORDER)
    return out
