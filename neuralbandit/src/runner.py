"""Runs (setting x algorithm x seed) jobs in parallel processes, caching each run's rewards in results/."""
import json
import logging
import multiprocessing as mp
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np

from src import kernels
from src.config import ROOT, Config
from src.data import N_CLASSES, load_covtype, n_features

logger = logging.getLogger(__name__)
RESULTS = ROOT / 'results'


@dataclass(frozen=True)
class Stream:
    """The data stream of one seed: shuffled rows played in a loop from a random start (shared by all algorithms)."""
    X: np.ndarray
    y: np.ndarray
    perm: np.ndarray
    start: int
    T: int
    drift_period: int


def make_stream(cfg: Config, setting: str, seed: int, horizon: int | None = None) -> Stream:
    X, y = load_covtype(cfg.data)
    perm = np.random.default_rng(cfg.data.shuffle_seed).permutation(len(y)).astype(np.int64)
    start = int(np.random.default_rng([cfg.seed, seed]).integers(len(y)))
    return Stream(X, y, perm, start, horizon or cfg.stream.horizon, cfg.drift_period(setting))


def _committee(spec: dict, D: int, rng: np.random.Generator):
    """Padded weights for every (hidden size, learning rate) member, initialized in ]-0.5, 0.5[ (Algorithm 1)."""
    hs = np.array([h for h in spec['hidden_sizes'] for _ in spec['learning_rates']], dtype=np.int64)
    lrs = np.array([lr for _ in spec['hidden_sizes'] for lr in spec['learning_rates']], dtype=np.float64)
    M, H = len(hs), int(hs.max())
    return rng.uniform(-0.5, 0.5, (M, N_CLASSES, H, D)), rng.uniform(-0.5, 0.5, (M, N_CLASSES, H)), hs, lrs


def play(spec: dict, s: Stream, D: int, seed: int) -> np.ndarray:
    """Run one algorithm spec ({kind, params}) over a stream -> 0/1 reward per round."""
    a = (s.X, s.y, s.perm, s.start, s.T, s.drift_period, N_CLASSES)
    p = {k: v for k, v in spec.items() if k not in ('kind', 'n_seeds')}
    match spec['kind']:
        case 'random':
            return kernels.run_random(*a, seed)
        case 'banditron':
            return kernels.run_banditron(*a, D, float(p['gamma']), seed)
        case 'linucb' | 'lints':
            width = p['alpha'] if spec['kind'] == 'linucb' else p['v']
            return kernels.run_linear(*a, D, float(p['ridge']), float(width), spec['kind'] == 'lints', seed)
        case 'neural_bandit2' | 'neural_bandit3':
            W1, w2, hs, lrs = _committee(p, D, np.random.default_rng(seed))
            if spec['kind'] == 'neural_bandit2':
                iw = {'marginal': True, 'member': False}[p['importance_weight']]
                return kernels.run_neural_bandit2(*a, W1, w2, hs, lrs, float(p['gamma']), float(p['gamma_model']),
                                                  iw, seed)
            upd = {'all': True, 'played': False}[p['exp3_update']]
            return kernels.run_neural_bandit3(*a, W1, w2, hs, lrs, float(p['gamma']), float(p['gamma_model']),
                                              upd, seed)
        case 'committee':
            W1, w2, hs, lrs = _committee(p, D, np.random.default_rng(seed))
            iw_mode = {'inverse': 0, 'clipped': 1, 'none': 2}[p['importance_weight']]
            return kernels.run_committee(*a, W1, w2, hs, lrs, float(p['gamma']), float(p['gamma_model']),
                                         {'exp3': False, 'exp4': True}[p['selector']], float(p.get('eta', 0.0)),
                                         float(p.get('fixed_share', 0.0)), iw_mode, float(p.get('iw_cap', 1.0)),
                                         bool(p.get('bootstrap', False)), float(p.get('nu', 0.0)),
                                         float(p.get('lam', 1.0)), seed)
        case 'neural_ucb' | 'neural_ts':
            rng = np.random.default_rng(seed)
            H = int(p['hidden_size'])
            W1, w2 = rng.uniform(-0.5, 0.5, (1, N_CLASSES, H, D)), rng.uniform(-0.5, 0.5, (1, N_CLASSES, H))
            return kernels.run_neural_ucb(*a, W1, w2, float(p['lr']), float(p['nu']), float(p['lam']),
                                          spec['kind'] == 'neural_ts', seed)
        case kind:
            raise ValueError(f'unknown algorithm kind {kind!r}')


def algo_seed(cfg: Config, name: str, seed: int) -> int:
    """Seed of an algorithm's own randomness (exploration, initialization); the stream is shared across algorithms."""
    return int(np.random.default_rng([cfg.seed, seed, zlib.crc32(name.encode())]).integers(2**31))


def run_path(cfg: Config, setting: str, name: str, seed: int):
    return RESULTS / setting / f'{name}_{cfg.run_key(setting, name, seed)}_s{seed}.npz'


def _job(cfg: Config, setting: str, name: str, seed: int) -> tuple[float, np.ndarray]:
    s = make_stream(cfg, setting, seed)
    t0 = time.perf_counter()
    rewards = play(cfg.algorithms[name], s, n_features(cfg.data), algo_seed(cfg, name, seed))
    return time.perf_counter() - t0, rewards


def _save(cfg: Config, setting: str, name: str, seed: int, seconds: float, rewards: np.ndarray) -> None:
    path = run_path(cfg, setting, name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(setting=setting, name=name, seed=seed, seconds=seconds, spec=cfg.algorithms[name])
    np.savez_compressed(path, rewards=np.packbits(rewards.astype(bool)), T=len(rewards), meta=json.dumps(meta))


def load_rewards(cfg: Config, setting: str, name: str, seed: int) -> np.ndarray:
    z = np.load(run_path(cfg, setting, name, seed))
    return np.unpackbits(z['rewards'])[:int(z['T'])]


def _warmup(cfg: Config) -> None:
    """Compile every kernel once in this process so workers load them from numba's on-disk cache."""
    for name in cfg.algorithms:
        play(cfg.algorithms[name], make_stream(cfg, 'stationary', 0, horizon=10), n_features(cfg.data), 0)


def run_all(cfg: Config, settings: list[str] | None = None, names: list[str] | None = None) -> None:
    """Run every missing (setting, algorithm, seed), n_workers at a time."""
    settings, names = settings or cfg.settings, names or list(cfg.algorithms)
    jobs = [(st, n, s) for st in settings for n in names for s in range(cfg.seeds_of(n))
            if not run_path(cfg, st, n, s).exists()]
    if not jobs:
        logger.info('all runs cached')
        return
    load_covtype(cfg.data)
    _warmup(cfg)
    logger.info(f'{len(jobs)} runs, {cfg.n_workers} at a time')
    t0 = time.perf_counter()
    with ProcessPoolExecutor(cfg.n_workers, mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(_job, cfg, *job): job for job in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            seconds, rewards = f.result()
            _save(cfg, *futures[f], seconds, rewards)
            st, n, s = futures[f]
            logger.info(f'[{i}/{len(jobs)}] {st} {n} seed {s}: acc {rewards.mean():.3f}, '
                        f'last-window acc {rewards[-cfg.stream.eval_window:].mean():.3f} '
                        f'({seconds / 60:.1f} min; elapsed {(time.perf_counter() - t0) / 60:.1f} min)')
