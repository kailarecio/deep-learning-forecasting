from enum import StrEnum


class ModelName(StrEnum):
    RW = 'RW'
    HAR = 'HAR'
    GARCH = 'GARCH'
    HAR_X = 'HAR_X'        # ablation: HAR + the networks' extra inputs, still linear
    HAR_X2 = 'HAR_X2'      # ablation: HAR-X + nonlinear transformations of the same inputs (LHAR terms, interactions)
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


class PolicyName(StrEnum):
    """Online model-selection policies over the mixed pool, in the order of the comparison ladder."""
    NB2 = 'neural_bandit2'           # NeuralBandit committee (paper, Algorithm 2): bandit feedback, context
    NB3 = 'neural_bandit3'           # NeuralBandit committee (paper, Algorithm 3): bandit feedback, context
    EXP3 = 'exp3'                    # bandit feedback, no context
    HEDGE_DRAW = 'hedge_draw'        # full information, picks one arm (drawn with Hedge's weights)
    HEDGE = 'hedge'                  # full information, combines the arms (one set of weights)
    REGIME_HEDGE = 'regime_hedge'    # full information, combines, one set of weights per regime cell


# dict keys and DataFrame columns are always plain strings (.value)
ARMS: list[ModelName] = [ModelName.RNN, ModelName.LSTM, ModelName.GRU]
ARM_NAMES: list[str] = [m.value for m in ARMS]
BENCH: str = ModelName.HAR.value                                  # the benchmark every ratio is taken against
ENSEMBLE: str = 'dl_mean'                                         # equal-weight mean of the three arms' variance forecasts
BUY_HOLD: str = 'buy_hold'                                        # unmanaged position, vol-targeting appendix only
HAR_X: str = ModelName.HAR_X.value
HAR_X2: str = ModelName.HAR_X2.value

BANDITS: list[str] = [PolicyName.NB2.value, PolicyName.NB3.value, PolicyName.EXP3.value]   # bandit feedback: run per seed
COMBINATIONS: list[str] = [PolicyName.HEDGE.value, PolicyName.REGIME_HEDGE.value]           # deterministic weights

SESSION_ORDER: list[str] = [s.value for s in Session]
VOL_ORDER: list[str] = [v.value for v in VolLevel]
REGIMES: list[str] = [f'{s}|{v}' for s in SESSION_ORDER for v in VOL_ORDER]     # 15 regime cells
REGIME_INDEX: dict[str, int] = {r: i for i, r in enumerate(REGIMES)}

# time zones (DST handled by tz_convert)
TZ_NEW_YORK: str = 'America/New_York'
TZ_LONDON: str = 'Europe/London'
TZ_TOKYO: str = 'Asia/Tokyo'          # display only: the Asia session is whatever is left outside London / New York


def rv_twin(arm: str) -> str:
    """Column name of a network's ablation twin trained on the RV lags only, e.g. 'LSTM' -> 'LSTM_RV'."""
    return f'{arm}_RV'
