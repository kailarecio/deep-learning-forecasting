import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, get_type_hints

import yaml

# Dukascopy interval codes per bar size in minutes (the values of dukascopy_python's INTERVAL_* constants)
DUKA_INTERVALS: dict[int, str] = {1: '1MIN', 5: '5MIN', 15: '15MIN', 30: '30MIN', 60: '1HOUR'}
HOURS_PER_YEAR: int = 260 * 24          # hourly decisions, ~260 trading days a year


@dataclass
class DataConfig:
    base_minutes: int
    start: datetime
    end: datetime
    cache_dir: str
    min_obs_per_hour: int
    max_gap_minutes: int
    pair: str = field(default='USDJPY', init=False)     # set per pair by VolConfig.for_pair()

    def __post_init__(self):
        # YAML dates -> tz-aware UTC datetimes
        for name in ('start', 'end'):
            value = getattr(self, name)
            if not isinstance(value, datetime):
                value = datetime.fromisoformat(str(value))
            setattr(self, name, value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value)

    @property
    def interval(self) -> str:
        return DUKA_INTERVALS[self.base_minutes]

    @property
    def bars_per_hour(self) -> int:
        return 60 // self.base_minutes


@dataclass
class FeaturesConfig:
    nn_inputs: list[str]
    lookback: int
    har_day: int
    har_week: int
    trend_window: int
    rv_floor: float


@dataclass
class SplitConfig:
    n_folds: int
    initial_train_frac: float
    embargo: int
    val_frac: float


@dataclass
class GarchConfig:
    p: int
    q: int
    dist: str


@dataclass
class NNConfig:
    hidden_size: int
    num_layers: int
    dropout: float
    lr: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int


@dataclass
class AblationConfig:
    rv_only_inputs: list[str]


@dataclass
class ComputeConfig:
    n_workers: int


@dataclass
class NeuralBanditConfig:
    gamma: float
    gamma_model: float
    hidden_sizes: list[int]
    learning_rates: list[float]


@dataclass
class Exp3Config:
    gamma: float


@dataclass
class HedgeConfig:
    eta: float | None


@dataclass
class BanditConfig:
    arms: list[str]
    n_seeds: int
    err_window: int
    reward_clip: float
    neural: NeuralBanditConfig
    exp3: Exp3Config
    hedge: HedgeConfig


@dataclass
class MCSConfig:
    size: float
    reps: int
    block_size: int


@dataclass
class EvalConfig:
    dm_lags: int
    mcs: MCSConfig


def build_dataclass(cls: type, values: dict[str, Any]):
    """Instantiate a (nested) config dataclass from a YAML dict; unknown or missing keys raise."""
    hints = get_type_hints(cls)
    kwargs = {}
    init_fields = [f for f in fields(cls) if f.init]
    for f in init_fields:
        if f.name not in values:
            raise KeyError(f'{cls.__name__}: missing key "{f.name}" in the config file')
        value, hint = values[f.name], hints[f.name]
        kwargs[f.name] = build_dataclass(hint, value) if is_dataclass(hint) else value
    unknown = set(values) - {f.name for f in init_fields}
    if unknown:
        raise KeyError(f'{cls.__name__}: unknown key(s) {sorted(unknown)} in the config file')
    return cls(**kwargs)


@dataclass
class VolConfig:
    """Every hyperparameter of vol_bandits.ipynb, read from src/config/vol_config.yaml."""
    seed: int
    pairs: list[str]
    compute: ComputeConfig
    data: DataConfig
    features: FeaturesConfig
    split: SplitConfig
    garch: GarchConfig
    nn: NNConfig
    ablation: AblationConfig
    bandit: BanditConfig
    eval: EvalConfig
    hours_per_year: int = field(default=HOURS_PER_YEAR, init=False)

    @classmethod
    def from_path(cls, path: Path) -> 'VolConfig':
        with open(path) as f:
            return build_dataclass(cls, yaml.safe_load(f))

    def for_pair(self, pair: str) -> 'VolConfig':
        """A copy of the config for one currency pair (sets data.pair, which every cache hash includes)."""
        out = copy.deepcopy(self)
        out.data.pair = pair
        return out

    def _section(self, name: str) -> Any:
        """One config section as plain JSON-able values, in the layout the cache hashes were first built with."""
        if name == 'seed':
            return self.seed
        section = asdict(getattr(self, name))
        if name == 'data':
            section |= {'interval': self.data.interval, 'bars_per_hour': self.data.bars_per_hour}
        return section

    def cache_path(self, prefix: str, sections: tuple[str, ...], extra: dict | None = None) -> Path:
        """
        Cache file in data.cache_dir whose name carries a hash of the given config sections.

        Args:
            prefix: file name prefix, e.g. 'vol_forecasts'
            sections: config sections the cached result depends on
            extra: additional key/values that distinguish the cached result

        Returns:
            Path <data.cache_dir>/<prefix>_<hash>.pkl
        """
        keys = {name: self._section(name) for name in sections} | (extra or {})
        digest = hashlib.md5(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]
        return Path(self.data.cache_dir) / f'{prefix}_{digest}.pkl'
