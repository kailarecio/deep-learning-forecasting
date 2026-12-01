"""Summary tables (accuracy, regret, drift recovery) and figures from the cached runs."""
import logging

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from src.config import ROOT, Config  # noqa: E402
from src.runner import load_rewards, run_path  # noqa: E402

logger = logging.getLogger(__name__)
FIGURES = ROOT / 'figures'

# Colour follows the algorithm in every figure (categorical slots in fixed order); baselines dashed, Random grey dotted.
STYLE: dict[str, dict] = {
    'NB2': dict(color='#2a78d6', ls='-'), 'NB3': dict(color='#eb6834', ls='-'),
    'LinUCB': dict(color='#1baf7a', ls='--'), 'CTS': dict(color='#eda100', ls='--'),
    'Banditron': dict(color='#e87ba4', ls='--'), 'Random': dict(color='#898781', ls=':'),
    'NeuralUCB': dict(color='#008300', ls='--'), 'NeuralTS': dict(color='#6250d6', ls='--'),
    'CEXP4': dict(color='#e34948', ls='-', lw=2.2),
}
EXTRA_COLORS = ['#52514e', '#b4b2a9']                  # greys for any other (ablation) variant plotted
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'


def style_of(name: str, names: list[str]) -> dict:
    if name in STYLE:
        return STYLE[name]
    extra = [n for n in names if n not in STYLE]
    return dict(color=EXTRA_COLORS[extra.index(name) % len(EXTRA_COLORS)], ls='-')


def rewards_matrix(cfg: Config, setting: str, name: str) -> np.ndarray:
    """seeds x rounds 0/1 rewards (seeds that have been run)."""
    runs = [load_rewards(cfg, setting, name, s) for s in range(cfg.seeds_of(name)) if run_path(cfg, setting, name, s).exists()]
    return np.array(runs, dtype=np.int8)


def drift_recovery(r: np.ndarray, period: int, window: int = 20_000, tol: float = 0.02) -> list[int]:
    """
    Rounds after each drift until the trailing-`window` accuracy is back within `tol` of the accuracy over the 100k rounds
    before that drift (= period if it never recovers within the segment).
    """
    cs = np.concatenate([[0], np.cumsum(r, dtype=np.int64)])
    out = []
    for d in range(period, len(r), period):
        target = (cs[d] - cs[d - 100_000]) / 100_000 - tol
        end = min(d + period, len(r))
        ts = np.arange(d + window, end + 1, 1000)
        acc = (cs[ts] - cs[ts - window]) / window
        hit = np.nonzero(acc >= target)[0]
        out.append(int(ts[hit[0]] - d) if len(hit) else end - d)
    return out


def summarize(cfg: Config, setting: str, names: list[str]) -> pd.DataFrame:
    rows, w = [], cfg.stream.eval_window
    period = cfg.drift_period(setting)
    for name in names:
        R = rewards_matrix(cfg, setting, name)
        if not len(R):
            continue
        T = R.shape[1]
        regret = cfg.stream.reference_accuracy * T - R.sum(1)
        row = {'algorithm': name, 'seeds': len(R),
               'acc_last_100k': R[:, -w:].mean(1).mean(), 'acc_last_100k_sd': R[:, -w:].mean(1).std(ddof=1),
               'acc_overall': R.mean(), 'regret_final': regret.mean(), 'regret_final_sd': regret.std(ddof=1)}
        if period:
            rec = np.array([drift_recovery(r, period) for r in R])            # seeds x drifts
            row['recovery_rounds_median'] = float(np.median(rec))
            row['acc_first_100k_after_drift'] = np.mean([[r[d:d + w].mean() for d in range(period, T, period)]
                                                         for r in R])
        rows.append(row)
    return pd.DataFrame(rows).set_index('algorithm')


def _axes_style(ax) -> None:
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_regret(cfg: Config, names: list[str], fname: str = 'regret') -> None:
    """Paper Figure 1: cumulative regret vs the 93% offline reference, stationary | drift; mean over seeds, +-1 sd band."""
    settings = [s for s in ('stationary', 'drift') if s in cfg.settings]
    fig, axes = plt.subplots(1, len(settings), figsize=(7.0, 2.8), sharey=True, squeeze=False)
    step = cfg.stream.checkpoint
    for ax, setting in zip(axes[0], settings):
        for name in names:
            R = rewards_matrix(cfg, setting, name)
            if not len(R):
                continue
            t = np.arange(step, R.shape[1] + 1, step)
            reg = cfg.stream.reference_accuracy * t - np.cumsum(R, axis=1, dtype=np.int64)[:, t - 1]
            mu, sd = reg.mean(0), reg.std(0)
            st = style_of(name, names)
            ax.plot(t, mu, lw=st.get('lw', 1.6), label=name, color=st['color'], ls=st['ls'])
            ax.fill_between(t, mu - sd, mu + sd, color=st['color'], alpha=0.15, lw=0)
        if setting == 'drift':
            for d in range(cfg.stream.drift_period, cfg.stream.horizon, cfg.stream.drift_period):
                ax.axvline(d, color=MUTED, lw=0.6, ls=':')
        ax.set_title(f'{setting.capitalize()} stream', fontsize=9, color=INK, loc='left')
        ax.set_xlabel('round', fontsize=8, color=MUTED)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1e6:g}M'))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1e3:g}k'))
        _axes_style(ax)
    axes[0][0].set_ylabel('cumulative regret', fontsize=8, color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, fname)


def plot_rolling_accuracy(cfg: Config, names: list[str], setting: str = 'drift', window: int = 20_000,
                          fname: str = 'rolling_accuracy_drift') -> None:
    """Trailing-window accuracy over time (mean over seeds): shows the dip and recovery at each drift."""
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for name in names:
        R = rewards_matrix(cfg, setting, name)
        if not len(R):
            continue
        cs = np.concatenate([np.zeros((len(R), 1), np.int64), np.cumsum(R, axis=1, dtype=np.int64)], axis=1)
        t = np.arange(window, R.shape[1] + 1, 2000)
        acc = ((cs[:, t] - cs[:, t - window]) / window).mean(0)
        st = style_of(name, names)
        ax.plot(t, acc, lw=st.get('lw', 1.4), label=name, color=st['color'], ls=st['ls'])
    for d in range(cfg.drift_period(setting) or cfg.stream.horizon, cfg.stream.horizon, cfg.stream.drift_period):
        ax.axvline(d, color=MUTED, lw=0.6, ls=':')
    ax.set_ylabel(f'accuracy (trailing {window // 1000}k)', fontsize=8, color=MUTED)
    ax.set_xlabel('round', fontsize=8, color=MUTED)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1e6:g}M'))
    ax.set_ylim(0, 1)
    _axes_style(ax)
    ax.legend(loc='upper center', ncol=len(names), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    _save(fig, fname)


def _save(fig, fname: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURES / f'{fname}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def write_report(cfg: Config, names: list[str] | None = None, tag: str = '') -> dict[str, pd.DataFrame]:
    names = names or list(cfg.algorithms)
    tables = {}
    for setting in cfg.settings:
        df = summarize(cfg, setting, names)
        df.to_csv(ROOT / 'results' / f'summary_{setting}{tag}.csv')
        tables[setting] = df
        print(f'\n=== {setting} ===')
        print(df.round(4).to_string())
    plot_regret(cfg, names, fname=f'regret{tag}')
    if 'drift' in cfg.settings:
        plot_rolling_accuracy(cfg, names, fname=f'rolling_accuracy_drift{tag}')
    logger.info(f'figures in {FIGURES}')
    return tables
