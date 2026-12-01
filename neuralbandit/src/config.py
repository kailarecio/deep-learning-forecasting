"""Typed view of config.yaml (unknown or missing keys raise)."""
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ('stationary', 'drift')


@dataclass
class DataConfig:
    path: str
    url: str
    n_bins: int
    shuffle_seed: int


@dataclass
class StreamConfig:
    horizon: int
    drift_period: int
    reference_accuracy: float
    eval_window: int
    checkpoint: int


@dataclass
class Config:
    seed: int
    n_seeds: int
    n_workers: int
    settings: list[str]
    data: DataConfig
    stream: StreamConfig
    algorithms: dict[str, dict]

    def drift_period(self, setting: str) -> int:
        """Rounds between label rotations (0 = stationary)."""
        if setting not in SETTINGS:
            raise ValueError(f'unknown setting {setting!r}, expected one of {SETTINGS}')
        return self.stream.drift_period if setting == 'drift' else 0

    def seeds_of(self, name: str) -> int:
        """Seeds for one algorithm (an algorithm may set its own n_seeds, e.g. ablations with fewer runs)."""
        return int(self.algorithms[name].get('n_seeds', self.n_seeds))

    def run_key(self, setting: str, name: str, seed: int) -> str:
        """Hash of everything a single run depends on (cache file name)."""
        spec = dict(seed=self.seed, run_seed=seed, data=asdict(self.data), horizon=self.stream.horizon,
                    drift=self.drift_period(setting),
                    algorithm={k: v for k, v in self.algorithms[name].items() if k != 'n_seeds'})
        return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


def _build(cls, raw: dict):
    names = {f.name for f in fields(cls)}
    if unknown := set(raw) - names:
        raise ValueError(f'{cls.__name__}: unknown keys {sorted(unknown)}')
    if missing := names - set(raw):
        raise ValueError(f'{cls.__name__}: missing keys {sorted(missing)}')
    return cls(**raw)


def load_config(path: str | Path = ROOT / 'config.yaml') -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    raw['data'] = _build(DataConfig, raw['data'])
    raw['stream'] = _build(StreamConfig, raw['stream'])
    cfg = _build(Config, raw)
    for s in cfg.settings:
        cfg.drift_period(s)
    return cfg
