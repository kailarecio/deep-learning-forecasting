"""Charts for vol_bandits.ipynb: daily vol, cumulative gains, Diebold-Mariano matrices, regime grids."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dto.enums import SESSION_ORDER, VOL_ORDER
from src.evaluation.report import stars
from src.plotting.style import COLORS, DIVERGING, GRID_COLOR, TEMPLATE, line_style

PAIR_COLORS: list[str] = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#eda100', '#e87ba4']
SEQUENTIAL: list[list] = [[0.0, '#f0efec'], [1.0, '#52514e']]      # 0 -> light, 1 -> HAR's grey


def _grid(n: int, cols: int) -> tuple[int, int]:
    cols = min(cols, n)
    return -(-n // cols), cols


def plot_daily_vol(data: dict, fold_starts: list[pd.Timestamp]) -> go.Figure:
    """Daily realized volatility (annualised %, from 5-min returns) of every pair; thin lines = refit dates."""
    fig = go.Figure()
    for i, (pair, d) in enumerate(data.items()):
        daily = d.market['rv'].resample('D').sum()
        vol = np.sqrt(daily[daily > 0] * 260) * 100
        fig.add_trace(go.Scatter(x=vol.index, y=vol.rolling(5).mean(), mode='lines', name=pair,
                                 line=dict(color=PAIR_COLORS[i % len(PAIR_COLORS)], width=1.2),
                                 hovertemplate='%{x|%Y-%m-%d}<br>%{y:.1f}%<extra>' + pair + '</extra>'))
    for ts in fold_starts:
        fig.add_vline(x=ts, line=dict(color=GRID_COLOR, width=1))
    fig.update_layout(template=TEMPLATE, height=400, hovermode='x unified', yaxis_title='annualised vol, %',
                      title='Daily realized volatility (5-day average); thin lines = refit dates, first = start of test period')
    return fig


def plot_dm_matrices(mats: dict[str, tuple[pd.DataFrame, pd.DataFrame]], title: str, cols: int = 2,
                     clip: float = 10.0) -> go.Figure:
    """
    Pairwise Diebold-Mariano statistics, one heatmap per pair. Cell = row vs column; blue (negative) = the row model
    is more accurate. Text: statistic with stars for the two-sided p-value.
    """
    rows, cols = _grid(len(mats), cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=list(mats), horizontal_spacing=0.08, vertical_spacing=0.12)
    for i, (pair, (stat, p)) in enumerate(mats.items()):
        models = list(stat.index)
        text = [['' if a == b else f'{stat.loc[a, b]:.1f}{stars(p.loc[a, b])}' for b in models] for a in models]
        fig.add_trace(go.Heatmap(z=stat.clip(-clip, clip).to_numpy(), x=models, y=models, text=text,
                                 texttemplate='%{text}', textfont=dict(size=11, color='#0b0b0b'),
                                 coloraxis='coloraxis', xgap=2, ygap=2, customdata=p.to_numpy(),
                                 hovertemplate='%{y} vs %{x}<br>DM %{text}<br>p = %{customdata:.4f}<extra>'
                                               + pair + '</extra>'),
                      row=i // cols + 1, col=i % cols + 1)
    fig.update_layout(template=TEMPLATE, height=80 + 420 * rows, title=title,
                      coloraxis=dict(colorscale=DIVERGING, cmin=-clip, cmax=clip,
                                     colorbar=dict(title='DM stat<br>(row vs col)')))
    fig.update_yaxes(autorange='reversed')
    return fig


def plot_regime_grids(grids: dict[str, pd.DataFrame], title: str, colorbar: str, cols: int = 4,
                      diverging_at: float | None = None, fmt: str = '.2f') -> go.Figure:
    """Sessions x vol-level grids, one panel per pair (sequential 0-1 scale, or diverging around a reference value)."""
    rows, cols = _grid(len(grids), cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=list(grids), shared_yaxes=True,
                        horizontal_spacing=0.03, vertical_spacing=0.14)
    for i, (pair, g) in enumerate(grids.items()):
        g = g.reindex(index=SESSION_ORDER, columns=VOL_ORDER)
        fig.add_trace(go.Heatmap(z=g.to_numpy(dtype=float), x=VOL_ORDER, y=SESSION_ORDER, coloraxis='coloraxis',
                                 text=g.map(lambda v: f'{v:{fmt}}').to_numpy(), texttemplate='%{text}',
                                 textfont=dict(color='#0b0b0b'), xgap=2, ygap=2,
                                 hovertemplate='%{y} · %{x} vol<br>%{text}<extra>' + pair + '</extra>'),
                      row=i // cols + 1, col=i % cols + 1)
    if diverging_at is None:
        axis = dict(colorscale=SEQUENTIAL, cmin=0, cmax=1)
    else:
        span = max(0.02, max(float(np.nanmax(np.abs(g.to_numpy(dtype=float) - diverging_at))) for g in grids.values()))
        axis = dict(colorscale=DIVERGING, cmin=diverging_at - span, cmax=diverging_at + span)
    fig.update_layout(template=TEMPLATE, height=90 + 300 * rows, title=title,
                      coloraxis=axis | dict(colorbar=dict(title=colorbar)))
    fig.update_yaxes(autorange='reversed')
    return fig


def plot_panels(panels: dict[str, dict[str, pd.Series]], title: str, y_title: str,
                fold_starts: list[pd.Timestamp], ref: float = 0.0, hover_fmt: str = ',.1f') -> go.Figure:
    """
    Daily-sampled series, one panel per group, shared y axis, dotted reference line.

    Args:
        panels: panel title -> {entity name -> daily series}
        title: figure title
        y_title: y-axis title
        fold_starts: refit dates (thin vertical lines)
        ref: y value of the dotted reference line
        hover_fmt: d3 format of hover values

    Returns:
        Plotly figure.
    """
    fig = make_subplots(rows=1, cols=len(panels), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=list(panels))
    shown = set()
    for col, series in enumerate(panels.values(), start=1):
        for name, s in series.items():
            fig.add_trace(go.Scatter(x=s.index, y=s, mode='lines', name=name, legendgroup=name,
                                     showlegend=name not in shown, line=line_style(name, 1.5),
                                     hovertemplate='%{x|%Y-%m-%d}<br>%{y:' + hover_fmt + '}<extra>' + name + '</extra>'),
                          row=1, col=col)
            shown.add(name)
    fig.add_hline(y=ref, line=dict(color=COLORS['actual'], width=1, dash='dot'), row='all', col='all')
    for ts in fold_starts[1:]:
        fig.add_vline(x=ts, line=dict(color=GRID_COLOR, width=1), row='all', col='all')
    fig.update_layout(template=TEMPLATE, height=440, title=title, hovermode='x unified', legend_title_text='')
    fig.update_yaxes(title_text=y_title, row=1, col=1)
    return fig
