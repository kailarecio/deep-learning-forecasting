"""Colours follow the entity everywhere (categorical slots in fixed order); benchmarks are greys, RV-only twins dashed."""
from src.dto.enums import BUY_HOLD, ENSEMBLE, HAR_X, HAR_X2

COLORS: dict[str, str] = {
    'RNN': '#2a78d6', 'LSTM': '#eb6834', 'GRU': '#1baf7a',             # arms: slots 1-3
    ENSEMBLE: '#e34948',                                                # slot 4
    'HAR': '#52514e', 'GARCH': '#898781', 'RW': '#b4b2a9', BUY_HOLD: '#898781',
    HAR_X: '#52514e', HAR_X2: '#52514e',                                # ablation variants share HAR's colour
    'actual': '#0b0b0b',
}
DASHES: dict[str, str] = {'RW': 'dot', 'HAR': 'dashdot', 'GARCH': 'dot', BUY_HOLD: 'dot', HAR_X2: 'dash'}
DIVERGING: list[list] = [[0.0, '#2a78d6'], [0.5, '#f0efec'], [1.0, '#e34948']]   # blue = beats HAR, red = worse
GRID_COLOR: str = '#e1e0d9'
ACCENT: str = '#2a78d6'          # single-series charts
ALERT: str = '#e34948'           # flagged points / thresholds
TEMPLATE: str = 'plotly_white'


def color_of(name: str) -> str:
    """Entity colour; an RV-only ablation network (e.g. LSTM_RV) takes its parent's colour."""
    if name in COLORS:
        return COLORS[name]
    if name.endswith('_RV'):
        return COLORS[name.removesuffix('_RV')]
    raise KeyError(f'No colour for {name}')


def line_style(name: str, width: float = 2.0) -> dict:
    """Plotly line style for an entity (fixed colour, dashed if benchmark / RV-only twin)."""
    dash = DASHES.get(name, 'dash' if name.endswith('_RV') else 'solid')
    return dict(color=color_of(name), width=width, dash=dash)
