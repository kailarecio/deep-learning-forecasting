"""
Online model selection over a mixed pool of forecasters (bandit.arms): regimes, bandit context and rewards, every
policy's run, scoring.

Policies, in ladder order (PolicyName): NeuralBandit2 / NeuralBandit3 (the paper, bandit feedback, context), EXP3
(bandit feedback, no context), hedge_draw (full information, picks one), hedge (full information, combines) and
regime_hedge (one Hedge per regime cell).
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config.logging_config import get_logger
from src.dto.config import VolConfig
from src.dto.enums import BANDITS, BENCH, REGIME_INDEX, VOL_ORDER, PolicyName, Session
from src.evaluation.metrics import qlike
from src.models.bandits.exp3 import Exp3Policy, to_unit_reward
from src.models.bandits.hedge import draw_from_weights, run_hedge
from src.models.bandits.neural import NeuralBandit2, NeuralBandit3
from src.models.bandits.play import play_bandit
from src.training.parallel import run_parallel

logger = get_logger(__name__)


# ---------- regimes ----------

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
    dec = oos.join(market[['mid', 'rv', 'rv24', 'shock', 'rel_spread', 'trend', 'tod_sin', 'tod_cos',
                           'session', 'trade_dow']])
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


# ---------- the bandit problem ----------

def build_context(dec: pd.DataFrame, market: pd.DataFrame, end_pos: int, config: VolConfig) -> np.ndarray:
    """
    Context matrix for NeuralBandit.

    Args:
        dec: output of build_decision_frame()
        market: output of build_hourly_frame()
        end_pos: standardization uses market rows before this position (pre-test data)
        config: VolConfig

    Returns:
        decisions x features array: constant, trailing vol, shock, spread, trend, time of day, session and weekday
        dummies, and each arm's recent QLIKE.
    """
    reference = market.iloc[:end_pos]

    def standardize(col: str, log: bool) -> np.ndarray:
        ref, x = reference[col], dec[col]
        if log:
            ref, x = np.log(ref.clip(lower=1e-12)), np.log(x.clip(lower=1e-12))
        return ((x - ref.mean()) / ref.std()).to_numpy()

    arms = config.bandit.arms
    sessions = [s.value for s in Session if s != Session.ASIA]
    err_ref = dec[[f'err_{m}' for m in arms]].iloc[:config.bandit.err_window].stack().median()
    columns = {
        'const': np.ones(len(dec)),
        'vol_z': standardize('rv24', log=True),
        'shock_z': standardize('shock', log=False),
        'spread_z': standardize('rel_spread', log=True),
        'trend_z': standardize('trend', log=False),
        'tod_sin': dec['tod_sin'].to_numpy(), 'tod_cos': dec['tod_cos'].to_numpy(),
        **{f'session_{s}': (dec['session'] == s).to_numpy(dtype=float) for s in sessions},
        'monday': (dec['trade_dow'] == 0).to_numpy(dtype=float),
        'friday': (dec['trade_dow'] == 4).to_numpy(dtype=float),
        **{f'err_{m}': (dec[f'err_{m}'] / err_ref).clip(upper=5.0).to_numpy() for m in arms},
    }
    return np.column_stack(list(columns.values()))


def reward_matrix(dec: pd.DataFrame, config: VolConfig) -> np.ndarray:
    """Clipped QLIKE gain over HAR of every arm at every decision (decisions x arms)."""
    rv = dec['rv_true'].to_numpy()
    q_bench = qlike(rv, dec[BENCH].to_numpy())[:, None]
    q_arms = qlike(rv[:, None], dec[config.bandit.arms].to_numpy())
    c = config.bandit.reward_clip
    return np.clip(q_bench - q_arms, -c, c)


# ---------- running the policies ----------

def policy_rng(config: VolConfig, name: PolicyName, seed: int) -> np.random.Generator:
    """Independent, reproducible RNG per (policy, seed)."""
    return np.random.default_rng([config.seed, list(PolicyName).index(name), seed])


def make_bandit(name: PolicyName, n_arms: int, n_features: int, config: VolConfig, rng: np.random.Generator):
    """Instantiate one bandit-feedback policy by name."""
    b = config.bandit
    match name:
        case PolicyName.NB2 | PolicyName.NB3:
            committee = NeuralBandit2 if name == PolicyName.NB2 else NeuralBandit3
            return committee(n_arms, n_features, hidden_sizes=b.neural.hidden_sizes,
                             learning_rates=b.neural.learning_rates, gamma=b.neural.gamma,
                             gamma_model=b.neural.gamma_model, reward_clip=b.reward_clip, rng=rng)
        case PolicyName.EXP3:
            return Exp3Policy(n_arms, b.exp3.gamma, b.reward_clip, rng)
        case _:
            raise ValueError(f'{name} is not a bandit-feedback policy')


def _bandit_worker(name: str, x: np.ndarray, rewards: np.ndarray, config: VolConfig, seed: int) -> np.ndarray:
    """One bandit x seed over all decisions (runs in a worker process) -> chosen arm per decision."""
    policy = PolicyName(name)
    bandit = make_bandit(policy, rewards.shape[1], x.shape[1], config, policy_rng(config, policy, seed))
    return play_bandit(bandit, x, rewards)


@dataclass
class Selection:
    """One pair's model-selection problem and results (arms = config.bandit.arms)."""
    dec: pd.DataFrame                       # decision frame: forecasts, context inputs, regime labels
    choices: dict[str, np.ndarray]          # NB2, NB3, EXP3, hedge_draw -> seeds x decisions arm indices
    weights: dict[str, np.ndarray]          # hedge, regime_hedge -> decisions x arms weights

    @property
    def regime_ids(self) -> np.ndarray:
        return self.dec['regime'].map(REGIME_INDEX).to_numpy(dtype=int)


SELECTION_SECTIONS: tuple[str, ...] = ('seed', 'data', 'features', 'split', 'garch', 'nn', 'bandit')


def run_selection(data: dict, forecasts: dict, config: VolConfig) -> dict[str, Selection]:
    """
    Every policy for every pair. The bandits (bandit.n_seeds seeds each) run compute.n_workers at a time and are cached
    per pair; the Hedge policies are deterministic given their inputs and are recomputed (seconds).

    Args:
        data: pair -> PairData (walk_forward.load_pair_data)
        forecasts: pair -> Forecasts (walk_forward.load_or_run_forecasts)
        config: VolConfig
    """
    b = config.bandit
    problems, paths, cached = {}, {}, {}
    for pair, d in data.items():
        dec = build_decision_frame(d.market, forecasts[pair].oos, vol_cutoffs(d.market, d.oos_start), d.config)
        problems[pair] = dict(dec=dec, context=build_context(dec, d.market, d.oos_start, d.config),
                              rewards=reward_matrix(dec, d.config))
        paths[pair] = d.config.cache_path(f'vol_selection_{pair.lower()}', SELECTION_SECTIONS)
        if paths[pair].exists():
            cached[pair] = pd.read_pickle(paths[pair])

    jobs = {(pair, name, seed): (name, pr['context'], pr['rewards'], config, seed)
            for pair, pr in problems.items() if pair not in cached
            for name in BANDITS for seed in range(b.n_seeds)}
    if jobs:
        todo_pairs = sorted({k[0] for k in jobs})
        logger.info(f'model selection: {len(jobs)} bandit runs for {len(todo_pairs)} pair(s), '
                    f'{config.compute.n_workers} at a time')
        t0, results = time.perf_counter(), {}
        for i, (key, arms) in enumerate(run_parallel(_bandit_worker, jobs, config.compute.n_workers), start=1):
            results[key] = arms
            if i % 10 == 0 or i == len(jobs):
                logger.info(f'  {i}/{len(jobs)} runs done ({(time.perf_counter() - t0) / 60:.1f} min)')
        for pair in todo_pairs:
            cached[pair] = {name: np.array([results[(pair, name, s)] for s in range(b.n_seeds)]) for name in BANDITS}
            pd.to_pickle(cached[pair], paths[pair])

    out = {}
    for pair, pr in problems.items():
        dec = pr['dec']
        regime_ids = dec['regime'].map(REGIME_INDEX).to_numpy(dtype=int)
        gains = to_unit_reward(pr['rewards'], b.reward_clip)
        weights = {PolicyName.HEDGE.value: run_hedge(gains, b.hedge.eta),
                   PolicyName.REGIME_HEDGE.value: run_hedge(gains, b.hedge.eta, cells=regime_ids)}
        draws = np.array([draw_from_weights(weights[PolicyName.HEDGE.value], policy_rng(config, PolicyName.HEDGE_DRAW, s))
                          for s in range(b.n_seeds)])
        out[pair] = Selection(dec, dict(cached[pair]) | {PolicyName.HEDGE_DRAW.value: draws}, weights)
    return out


# ---------- scoring the selections ----------

def selected_forecast(arms: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Forecast of the chosen arm at every decision."""
    return F[np.arange(len(arms)), arms]


def log_mix(W: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Weighted geometric mean of variance forecasts (QLIKE is convex in log f)."""
    return np.exp((W * np.log(F)).sum(axis=1))


def seed_ratios(runs: np.ndarray, rv: np.ndarray, F: np.ndarray, f_bench: np.ndarray) -> np.ndarray:
    """QLIKE ratio vs the benchmark of every seed's selected forecast."""
    q_bench = qlike(rv, f_bench).mean()
    return np.array([qlike(rv, selected_forecast(r, F)).mean() / q_bench for r in runs])


def hindsight_regime_arms(frame: pd.DataFrame, rv: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per decision, the arm with the lowest total QLIKE in its regime cell over the whole OOS period."""
    regimes = frame['regime'].to_numpy()
    arms = np.empty(len(rv), dtype=int)
    for r in np.unique(regimes):
        mask = regimes == r
        arms[mask] = np.argmin(qlike(rv[mask, None], F[mask]).sum(axis=0))
    return arms


def hindsight_forecasts(frame: pd.DataFrame, rv: np.ndarray, F: np.ndarray, suffix: str = '') -> dict[str, np.ndarray]:
    """The two unreachable references: best arm per regime cell and best arm every hour, chosen with hindsight."""
    return {
        f'hindsight: best arm per regime{suffix}': selected_forecast(hindsight_regime_arms(frame, rv, F), F),
        f'hindsight: best arm every hour{suffix}': selected_forecast(np.argmin(qlike(rv[:, None], F), axis=1), F),
    }
