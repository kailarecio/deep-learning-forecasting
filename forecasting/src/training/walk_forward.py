"""
Walk-forward forecasts for every pair.

- Statistical models (RW, HAR, GARCH, and the linear ablation models HAR-X / HAR-X2) are fitted fold by fold in this
  process and cached per pair.
- Networks are trained as independent jobs (one job = one network x input set x pair, over all folds) in
  parallel single-thread processes, each cached in its own file. An interrupted run resumes where it stopped.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config.logging_config import get_logger
from src.data.features import HARX2_FEATURES, HARX_FEATURES, seasonal_factors, vol_features
from src.data.market_data import build_hourly_frame, fetch_bars
from src.dto.config import VolConfig
from src.dto.enums import ARM_NAMES, ENSEMBLE, HAR_X, HAR_X2, ModelName, rv_twin
from src.dto.fold import Fold, get_sample_idx, make_walk_forward_folds
from src.models.rnn import fit_predict_nn
from src.models.statistical import fit_predict_garch, fit_predict_har, fit_predict_rw
from src.training.parallel import run_parallel

logger = get_logger(__name__)

STAT_SECTIONS: tuple[str, ...] = ('seed', 'data', 'features', 'split', 'garch')
NN_SECTIONS: tuple[str, ...] = ('seed', 'data', 'features', 'split', 'nn')


@dataclass
class PairData:
    """One pair's hourly frame and walk-forward folds."""
    pair: str
    config: VolConfig            # config.for_pair(pair)
    market: pd.DataFrame
    folds: list[Fold]

    @property
    def oos_start(self) -> int:
        """First out-of-sample row position: everything before it is pre-test data."""
        return self.folds[0].test_idx[0]

    @property
    def fold_starts(self) -> list[pd.Timestamp]:
        return [self.market.index[f.test_idx[0]] for f in self.folds]


def load_pair_data(config: VolConfig, pairs: list[str] | None = None) -> dict[str, PairData]:
    """Bars (downloaded once, ~9 min per pair, then cached) -> hourly frame and folds for every pair."""
    out = {}
    for pair in pairs or config.pairs:
        pc = config.for_pair(pair)
        t0 = time.perf_counter()
        market = build_hourly_frame(fetch_bars('bid', pc), fetch_bars('ask', pc), pc)
        out[pair] = PairData(pair, pc, market, make_walk_forward_folds(get_sample_idx(market, pc), pc))
        logger.info(f'{pair}: {len(market):,} hours ({time.perf_counter() - t0:.0f}s)')
    return out


def fold_features(market: pd.DataFrame, fold: Fold, config: VolConfig) -> pd.DataFrame:
    """Model inputs for one fold (diurnal factors estimated on that fold's training rows only)."""
    return vol_features(market, seasonal_factors(market, fold.train_idx.max()), config)


# ---------- statistical models ----------

def run_stat_forecasts(pd_: PairData) -> pd.DataFrame:
    """
    RW, HAR, GARCH, HAR-X and HAR-X2 on every fold.

    Returns:
        DataFrame indexed by timestamp with columns pos, fold, rv_true (= RV_{t+1}), ret_next and one column per model.
    """
    market, config = pd_.market, pd_.config
    floor = config.features.rv_floor
    records = []
    for fold in pd_.folds:
        feats = fold_features(market, fold, config)
        preds = {ModelName.RW.value: fit_predict_rw(market, fold),
                 ModelName.HAR.value: fit_predict_har(feats, fold),
                 ModelName.GARCH.value: fit_predict_garch(market, feats, fold, config.garch),
                 HAR_X: fit_predict_har(feats, fold, features=HARX_FEATURES),
                 HAR_X2: fit_predict_har(feats, fold, features=HARX2_FEATURES)}
        records.append(pd.DataFrame({
            'pos': fold.test_idx, 'fold': fold.fold,
            'rv_true': market['target_rv'].to_numpy()[fold.test_idx],
            'ret_next': market['target_ret'].to_numpy()[fold.test_idx],
            **{k: np.maximum(v, floor) for k, v in preds.items()},
        }, index=market.index[fold.test_idx]))
    return pd.concat(records)


def load_or_run_stat_forecasts(pd_: PairData) -> pd.DataFrame:
    path = pd_.config.cache_path(f'vol_stat_{pd_.pair.lower()}', STAT_SECTIONS)
    if path.exists():
        return pd.read_pickle(path)
    t0 = time.perf_counter()
    out = run_stat_forecasts(pd_)
    out.to_pickle(path)
    logger.info(f'{pd_.pair}: statistical models fitted in {time.perf_counter() - t0:.0f}s')
    return out


# ---------- networks ----------

@dataclass(frozen=True)
class NNJob:
    """One network trained walk-forward: a forecast column (label) of one pair, with given inputs."""
    pair: str
    label: str                              # column name, e.g. 'LSTM' or 'LSTM_RV'
    cell: str                               # RNN / LSTM / GRU
    features: tuple[str, ...]

    def cache_path(self, config: VolConfig) -> Path:
        extra = {'model': self.cell, 'features': list(self.features)}
        return config.for_pair(self.pair).cache_path(f'vol_nn_{self.pair.lower()}_{self.label}', NN_SECTIONS, extra)


def run_nn(market: pd.DataFrame, folds: list[Fold], config: VolConfig, cell: ModelName, features: list[str]) -> pd.Series:
    """Walk-forward variance forecasts of one network (torch seed = config.seed)."""
    floor = config.features.rv_floor
    parts = []
    for fold in folds:
        pred, _ = fit_predict_nn(cell, fold_features(market, fold, config), fold, config.nn,
                                 config.features.lookback, config.seed, features=features)
        parts.append(pd.Series(np.maximum(pred, floor), index=market.index[fold.test_idx]))
    return pd.concat(parts)


def _nn_worker(job: NNJob, market: pd.DataFrame, folds: list[Fold], config: VolConfig, path: Path) -> float:
    """Train one job, cache it (written atomically), return the minutes taken."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    series = run_nn(market, folds, config, ModelName(job.cell), list(job.features))
    tmp = path.with_suffix('.tmp')
    series.to_pickle(tmp)
    tmp.replace(path)
    return (time.perf_counter() - t0) / 60


def train_networks(jobs: list[NNJob], data: dict[str, PairData], config: VolConfig) -> dict[NNJob, pd.Series]:
    """Load every job's forecasts from the cache; train the missing ones compute.n_workers at a time."""
    paths = {job: job.cache_path(config) for job in jobs}
    todo = [job for job in jobs if not paths[job].exists()]
    if todo:
        n = config.compute.n_workers
        logger.info(f'training {len(todo)} of {len(jobs)} networks, {n} at a time '
                    f'(~10-15 min each on all 12 folds; progress below)')
        t0 = time.perf_counter()
        args = {job: (job, data[job.pair].market, data[job.pair].folds, data[job.pair].config, paths[job]) for job in todo}
        for i, (job, minutes) in enumerate(run_parallel(_nn_worker, args, n), start=1):
            logger.info(f'  [{i}/{len(todo)}] {job.pair} {job.label}: {minutes:.1f} min '
                        f'(elapsed {(time.perf_counter() - t0) / 60:.0f} min)')
    return {job: pd.read_pickle(paths[job]) for job in jobs}


def forecast_jobs(pair: str, config: VolConfig) -> list[NNJob]:
    """The three arms (all inputs) and, for the ablation, each arm's twin trained on the RV lags only."""
    inputs, rv_inputs = tuple(config.features.nn_inputs), tuple(config.ablation.rv_only_inputs)
    return [job for arm in ARM_NAMES
            for job in (NNJob(pair, arm, arm, inputs), NNJob(pair, rv_twin(arm), arm, rv_inputs))]


@dataclass
class Forecasts:
    """One pair's out-of-sample forecasts."""
    oos: pd.DataFrame       # rv_true, ret_next, fold, every model's variance forecast (incl. RV-only twins), dl_mean


def load_or_run_forecasts(data: dict[str, PairData], config: VolConfig) -> dict[str, Forecasts]:
    """Every pair's statistical and network forecasts (cached; networks for all pairs trained in one parallel queue)."""
    stat = {pair: load_or_run_stat_forecasts(d) for pair, d in data.items()}
    jobs = [job for pair in data for job in forecast_jobs(pair, config)]
    nets = train_networks(jobs, data, config)

    out = {}
    for pair in data:
        oos = stat[pair].copy()
        for job in (j for j in jobs if j.pair == pair):
            oos[job.label] = nets[job].reindex(oos.index)
        oos[ENSEMBLE] = oos[ARM_NAMES].mean(axis=1)
        out[pair] = Forecasts(oos)
    return out
