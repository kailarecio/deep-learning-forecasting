from enum import StrEnum


class ModelName(StrEnum):
    HAR = 'HAR'
    GARCH = 'GARCH'
    RNN = 'RNN'
    LSTM = 'LSTM'
    GRU = 'GRU'


class Session(StrEnum):
    ASIA = 'asia'
    LONDON = 'london'
    LDN_NY = 'ldn_ny'
    NEW_YORK = 'new_york'
    ROLLOVER = 'rollover'


class VolLevel(StrEnum):
    LOW = 'low'
    MID = 'mid'
    HIGH = 'high'


# dict keys and DataFrame columns are always plain strings (.value)
ARMS: list[ModelName] = [ModelName.RNN, ModelName.LSTM, ModelName.GRU]
ARM_NAMES: list[str] = [m.value for m in ARMS]
BENCH: str = ModelName.HAR.value                                  # the benchmark every ratio is taken against
ENSEMBLE: str = 'dl_mean'                                         # equal-weight mean of the three arms' variance forecasts

SESSION_ORDER: list[str] = [s.value for s in Session]
VOL_ORDER: list[str] = [v.value for v in VolLevel]
REGIMES: list[str] = [f'{s}|{v}' for s in SESSION_ORDER for v in VOL_ORDER]     # 15 regime cells (Regime-Hedge)
REGIME_INDEX: dict[str, int] = {r: i for i, r in enumerate(REGIMES)}

# time zones (DST handled by tz_convert)
TZ_NEW_YORK: str = 'America/New_York'
TZ_LONDON: str = 'Europe/London'
