"""
Application: online selection among FX volatility forecasters (RNN, LSTM, GRU, HAR, GARCH, dl_mean) for four currency
pairs. The forecasts come from the sibling ../forecasting project (walk-forward, out-of-sample).

Two settings, every policy with 5 seeds:
1. Bandit feedback (Table 4, panel B): each hour a policy picks ONE forecaster and only sees that forecaster's loss.
   The policies are the ones of the Forest Cover comparison (Table 2), with the same settings (config.yaml), no retuning:
   Banditron, LinUCB, CTS, NeuralUCB, NeuralTS, NB2, NB3, CEXP4. Reward = QLIKE gain over HAR, clipped to [-0.5, 0.5]
   and mapped to [0, 1].
2. Full information (Table 4, panel C): every forecaster's loss is observed each hour, so the forecasts can be combined.
   Hedge and Regime-Hedge (from the forecasting project) against Neural Hedge (fx_gating.py).

Outputs in results/fx/tables/: table4 / table5 as .csv, .md, .tex and one tables.html to copy into a document.

Usage: python fx_application.py   (needs ../forecasting/data_cache from a run of vol_bandits.ipynb)
"""
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
FORECASTING = HERE.parent / 'forecasting'
OUT = HERE / 'results' / 'fx'
TABLES = OUT / 'tables'
# both projects call their package `src`: put the forecasting one first (also in spawned workers, which re-import this
# module), so `src` is forecasting/src here; fx_policies.py sits next to this file
sys.path[:0] = [str(FORECASTING)]

ALGOS = yaml.safe_load((HERE / 'config.yaml').read_text())['algorithms']     # Forest Cover settings
BANDITS = ['Banditron', 'LinUCB', 'CTS', 'NeuralUCB', 'NeuralTS', 'NB2', 'NB3', 'CEXP4']    # Table 2 order
FORECASTERS = ['HAR', 'GARCH', 'RNN', 'LSTM', 'GRU', 'dl_mean']
NEURAL_HEDGE = dict(hidden_sizes=[1, 5, 25, 50, 100], learning_rates=[0.01, 0.1, 1.0], fixed_share=1e-4, grad_clip=10.0)
CONTEXT_VERSION = 'v2-no-weekday'


def context(dec: pd.DataFrame, market: pd.DataFrame, end_pos: int, err_window: int, arms: list[str]) -> np.ndarray:
    """
    Context of every decision hour (17 inputs): a constant; trailing 24h variance, latest return shock, relative spread
    and trend, standardized on pre-test data; time of day (sin, cos); trading-session dummies (Asia = baseline); and each
    forecaster's QLIKE over the past 24 hours (lagged, so known at decision time), relative to its early median.
    """
    from src.dto.enums import Session
    ref = market.iloc[:end_pos]

    def z(col: str, log: bool) -> np.ndarray:
        r, x = ref[col], dec[col]
        if log:
            r, x = np.log(r.clip(lower=1e-12)), np.log(x.clip(lower=1e-12))
        return ((x - r.mean()) / r.std()).to_numpy()

    err_ref = dec[[f'err_{m}' for m in arms]].iloc[:err_window].stack().median()
    cols = [np.ones(len(dec)), z('rv24', True), z('shock', False), z('rel_spread', True), z('trend', False),
            dec['tod_sin'].to_numpy(), dec['tod_cos'].to_numpy()]
    cols += [(dec['session'] == s.value).to_numpy(dtype=float) for s in Session if s != Session.ASIA]
    cols += [(dec[f'err_{m}'] / err_ref).clip(upper=5.0).to_numpy() for m in arms]
    return np.column_stack(cols)


def make_policy(name: str, K: int, D: int, reward_clip: float, rng: np.random.Generator):
    from fx_policies import (BanditronPolicy, CommitteePolicy, LinearPolicy, NeuralBandit3Policy, NeuralUCBPolicy)
    from src.models.bandits.neural import NeuralBandit2
    p = ALGOS[name]
    committee = dict(hidden_sizes=p.get('hidden_sizes'), learning_rates=p.get('learning_rates'), gamma=p.get('gamma'),
                     gamma_model=p.get('gamma_model'), reward_clip=reward_clip, rng=rng)
    match p['kind']:
        case 'banditron':
            return BanditronPolicy(K, D, p['gamma'], reward_clip, rng)
        case 'linucb' | 'lints':
            return LinearPolicy(K, D, p.get('alpha', p.get('v')), p['ridge'], p['kind'] == 'lints', reward_clip, rng)
        case 'neural_ucb' | 'neural_ts':
            return NeuralUCBPolicy(K, D, p['hidden_size'], p['lr'], p['nu'], p['lam'], p['kind'] == 'neural_ts',
                                   reward_clip, rng)
        case 'neural_bandit2':          # paper: 1/P(played arm) importance weights, EXP3 over members
            return NeuralBandit2(K, D, **committee)
        case 'neural_bandit3':
            return NeuralBandit3Policy(K, D, **committee)
        case 'committee':               # CEXP4
            return CommitteePolicy(K, D, **committee, selector=p['selector'], eta=p['eta'],
                                   fixed_share=p['fixed_share'], importance_weight=p['importance_weight'])
    raise ValueError(name)


def _bandit_worker(name: str, x: np.ndarray, rewards: np.ndarray, reward_clip: float, seed: int, base_seed: int):
    from src.models.bandits.play import play_bandit
    rng = np.random.default_rng([base_seed, 3000 + BANDITS.index(name), seed])
    return play_bandit(make_policy(name, rewards.shape[1], x.shape[1], reward_clip, rng), x, rewards)


def _hedge_worker(x, log_F, rv, q_bench, reward_clip, seed, base_seed):
    from fx_gating import run_neural_hedge
    from src.models.bandits.hedge import hedge_eta
    o = NEURAL_HEDGE
    M = len(o['hidden_sizes']) * len(o['learning_rates'])
    W, _ = run_neural_hedge(x, log_F, rv, q_bench, reward_clip, o['hidden_sizes'], o['learning_rates'],
                            eta=hedge_eta(M, len(rv)), fixed_share=o['fixed_share'], combine='hedge',
                            grad_clip=o['grad_clip'], rng=np.random.default_rng([base_seed, 2000, seed]))
    return W


def cached_runs(tag: str, spec, jobs: dict, fn, n_workers: int) -> dict:
    from src.training.parallel import run_parallel
    key = hashlib.md5(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:10]
    path = OUT / f'{tag}_{key}.pkl'
    if path.exists():
        return pd.read_pickle(path)
    logging.info(f'{tag}: {len(jobs)} runs')
    runs = {}
    for k, v in run_parallel(fn, jobs, n_workers):
        runs[k] = v
        logging.info(f'{tag}: {len(runs)}/{len(jobs)} {k}')
    pd.to_pickle(runs, path)
    return runs


# ---------- tables ----------

def fmt(mean: float, sd: float | None, star: bool, bold: bool) -> str:
    s = f'{mean:.3f}' + ('*' if star else '') + (f' ({sd:.3f})' if sd is not None else '')
    return f'<<{s}>>' if bold else s      # << >> = bold, rendered per format in write_table


def write_table(name: str, title: str, rows: list[tuple], pairs: list[str], notes: str) -> str:
    """rows: (panel or None, label, {pair: cell text}). Writes csv / md / tex; returns html."""
    plain = lambda c: c.replace('<<', '').replace('>>', '')
    flat = [dict(panel=p or '', method=l, **{c: plain(v) for c, v in cells.items()}) for p, l, cells in rows]
    pd.DataFrame(flat).to_csv(TABLES / f'{name}.csv', index=False)
    md = [f'**{title}**', '', '| Method | ' + ' | '.join(pairs) + ' |', '|---|' + '---:|' * len(pairs)]
    tex = [r'\begin{table}[t]', rf'\caption{{{title}}}', rf'\label{{tab:{name}}}', r'\resizebox{\linewidth}{!}{%',
           r'\begin{tabular}{l' + 'r' * len(pairs) + '}', r'\toprule', 'Method & ' + ' & '.join(pairs) + r' \\']
    html = [f'<p><b>{title}</b></p>', '<table border="1" cellpadding="4" style="border-collapse:collapse">',
            '<tr><th>Method</th>' + ''.join(f'<th>{p}</th>' for p in pairs) + '</tr>']
    last = None
    for panel, label, cells in rows:
        if panel != last and panel:
            md.append(f'| *{panel}* |' + ' |' * len(pairs))
            tex += [r'\midrule', rf'\multicolumn{{{len(pairs) + 1}}}{{l}}{{\textit{{{panel}}}}} \\']
            html.append(f'<tr><td colspan="{len(pairs) + 1}"><i>{panel}</i></td></tr>')
            last = panel
        md.append(f'| {label} | ' + ' | '.join(cells[p].replace('*', r'\*').replace('<<', '**').replace('>>', '**') for p in pairs) + ' |')
        texcells = [cells[p].replace('*', '$^{*}$').replace('<<', r'\textbf{').replace('>>', '}') for p in pairs]
        tex.append(label.replace('_', r'\_') + ' & ' + ' & '.join(texcells) + r' \\')
        htmlcells = [cells[p].replace('<<', '<b>').replace('>>', '</b>') for p in pairs]
        html.append(f'<tr><td>{label}</td>' + ''.join(f'<td align="right">{c}</td>' for c in htmlcells) + '</tr>')
    md += ['', 'Notes: ' + notes.replace('*', r'\*')]
    tex += [r'\bottomrule', r'\end{tabular}}', r'\par\smallskip\footnotesize Notes: ' + notes.replace('*', '$^{*}$'), r'\end{table}']
    html += ['</table>', f'<p><small>Notes: {notes}</small></p>']
    (TABLES / f'{name}.md').write_text('\n'.join(md) + '\n')
    (TABLES / f'{name}.tex').write_text('\n'.join(tex) + '\n')
    return '\n'.join(html)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    os.chdir(FORECASTING)                       # the forecasting config's cache_dir is relative to that project
    from src.dto.config import VolConfig
    from src.dto.enums import BENCH
    from src.evaluation.metrics import diebold_mariano, qlike
    from src.training.selection import build_decision_frame, log_mix, run_selection, vol_cutoffs
    from src.training.walk_forward import load_or_run_forecasts, load_pair_data

    config = VolConfig.from_path(Path('src/config/vol_config.yaml'))
    b = config.bandit
    data = load_pair_data(config)
    forecasts = load_or_run_forecasts(data, config)
    selection = run_selection(data, forecasts, config)          # Hedge / Regime-Hedge weights (cached)
    pairs = list(data)
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 4) - 2)

    problems = {}
    for pair, d in data.items():
        dec = build_decision_frame(d.market, forecasts[pair].oos, vol_cutoffs(d.market, d.oos_start), d.config)
        x = context(dec, d.market, d.oos_start, b.err_window, b.arms)
        rv, F = dec['rv_true'].to_numpy(), dec[b.arms].to_numpy()
        q_har = qlike(rv, dec[BENCH].to_numpy())
        rewards = np.clip(q_har[:, None] - qlike(rv[:, None], F), -b.reward_clip, b.reward_clip)
        problems[pair] = dict(dec=dec, x=x, rv=rv, F=F, q_har=q_har, rewards=rewards)
    logging.info(f'context: {problems[pairs[0]]["x"].shape[1]} inputs, '
                 f'{ {p: len(v["rv"]) for p, v in problems.items()} } decision hours')

    spec = [CONTEXT_VERSION, {n: ALGOS[n] for n in BANDITS}, b.reward_clip, b.n_seeds, config.seed]
    jobs = {(pair, n, s): (n, pr['x'], pr['rewards'], b.reward_clip, s, config.seed)
            for pair, pr in problems.items() for n in BANDITS for s in range(b.n_seeds)}
    choices = cached_runs('fx_bandit', spec, jobs, _bandit_worker, n_workers)

    spec = [CONTEXT_VERSION, NEURAL_HEDGE, b.reward_clip, b.n_seeds, config.seed]
    jobs = {(pair, s): (pr['x'], np.log(pr['F']), pr['rv'], pr['q_har'], b.reward_clip, s, config.seed)
            for pair, pr in problems.items() for s in range(b.n_seeds)}
    hedge_W = cached_runs('fx_neural_hedge', spec, jobs, _hedge_worker, n_workers)

    # per pair: per-hour QLIKE (seeds x hours) of every method
    losses = {}
    for pair, pr in problems.items():
        rv, F, dec = pr['rv'], pr['F'], pr['dec']
        L = {f: qlike(rv, dec[f].to_numpy())[None] for f in FORECASTERS}
        for n in BANDITS:
            L[n] = np.array([qlike(rv, F[np.arange(len(rv)), choices[(pair, n, s)]]) for s in range(b.n_seeds)])
        sel = selection[pair]
        L['Hedge'] = qlike(rv, log_mix(sel.weights['hedge'], F))[None]
        L['Regime-Hedge'] = qlike(rv, log_mix(sel.weights['regime_hedge'], F))[None]
        L['Neural Hedge'] = np.array([qlike(rv, log_mix(hedge_W[(pair, s)], F)) for s in range(b.n_seeds)])
        losses[pair] = L

    def ratio(pair, m):
        r = losses[pair][m].mean(1) / losses[pair]['HAR'].mean()
        return r.mean(), (r.std(ddof=1) if len(r) > 1 else None)

    def dm(pair, a, c):     # one-sided DM on the seed-averaged hourly loss: H1 = a has lower expected loss than c
        return diebold_mariano(losses[pair][a].mean(0), losses[pair][c].mean(0), config.eval.dm_lags)

    panels = [('A. Single forecasters (no selection)', FORECASTERS),
              ('B. Bandit feedback: pick one forecaster per hour', BANDITS),
              ('C. Full information: combine all forecasters', ['Hedge', 'Regime-Hedge', 'Neural Hedge'])]
    rows, raw = [], []
    for panel, methods in panels:
        best = {p: min(ratio(p, m)[0] for m in methods) for p in pairs}
        for m in methods:
            cells = {}
            for p in pairs:
                mean, sd = ratio(p, m)
                star = m != 'HAR' and dm(p, m, 'HAR')[1] < 0.05
                cells[p] = fmt(mean, sd, star, np.isclose(mean, best[p]))
                raw.append(dict(panel=panel[0], method=m, pair=p, ratio=mean, sd=sd, dm_vs_har=dm(p, m, 'HAR')[0]
                                if m != 'HAR' else np.nan))
            rows.append((panel, m, cells))
    pd.DataFrame(raw).to_csv(TABLES / 'table4_raw.csv', index=False)
    html = [write_table(
        'table4', 'Table 4: QLIKE relative to HAR, mean (sd) over 5 seeds', rows, pairs,
        'Lower is better; below 1 beats HAR. Bold = best within each panel. * = significantly lower QLIKE than HAR '
        '(one-sided Diebold-Mariano test, Newey-West variance with 48 lags, p < 0.05). Deterministic methods have no sd. '
        'Panel B policies use their Forest Cover settings without retuning.')]

    tests = [('CEXP4', 'NB2'), ('CEXP4', 'NB3'), ('CEXP4', 'NeuralUCB'), ('CEXP4', 'LinUCB'), ('CEXP4', 'dl_mean'),
             ('Neural Hedge', 'Regime-Hedge'), ('Neural Hedge', 'Hedge'), ('Neural Hedge', 'dl_mean')]
    rows5 = []
    for a, c in tests:
        cells = {}
        for p in pairs:
            stat, pv = dm(p, a, c)
            cells[p] = f'{stat:.2f}' + ('*' if pv < 0.05 else '')
        rows5.append((None, f'{a} vs {c}', cells))
    html.append(write_table(
        'table5', 'Table 5: Diebold-Mariano statistics of pairwise comparisons', rows5, pairs,
        'Negative = the first method has lower QLIKE. * = one-sided p < 0.05 (Newey-West variance, 48 lags). '
        'Losses of randomized policies are averaged over the 5 seeds before testing.'))

    # bandit table: QLIKE ratio (as Table 4 panel B) next to regret = cumulative QLIKE of the policy minus that of the
    # best single forecaster in hindsight (unclipped). Hit rate = share of hours the policy picked that hour's best
    # forecaster (reported in the text only)
    best_fixed = {p: min(FORECASTERS, key=lambda f: losses[p][f].sum()) for p in pairs}
    cols = [f'{p} {k}' for p in pairs for k in ('QLIKE', 'Regret')]
    best_ratio = {p: min(ratio(p, n)[0] for n in BANDITS) for p in pairs}
    rows6, hits = [], []
    for n in BANDITS:
        cells = {}
        for p in pairs:
            mean, sd = ratio(p, n)
            cells[f'{p} QLIKE'] = fmt(mean, sd, dm(p, n, 'HAR')[1] < 0.05, np.isclose(mean, best_ratio[p]))
            reg = losses[p][n].sum(1) - losses[p][best_fixed[p]].sum()
            cells[f'{p} Regret'] = f'{reg.mean():.0f} ({reg.std(ddof=1):.0f})'
            best_hour = problems[p]['rewards'].argmax(1)
            hits.append(dict(policy=n, pair=p, hit_rate=np.mean([np.mean(choices[(p, n, s)] == best_hour)
                                                                for s in range(b.n_seeds)])))
        rows6.append((None, n, cells))
    pd.DataFrame(hits).to_csv(TABLES / 'hit_rates.csv', index=False)
    html.append(write_table(
        'table6', 'QLIKE and cumulative regret of bandit policies, mean (sd) over 5 seeds', rows6, cols,
        'Lower is better. QLIKE is relative to HAR, as in Table 4. Regret = cumulative QLIKE of the policy minus that '
        'of the best single forecaster in hindsight (' + ', '.join(f'{p} {best_fixed[p]}' for p in pairs) +
        '), over about 37,000 out-of-sample hours. Bold = best policy per pair. * = significantly lower QLIKE than '
        'HAR (one-sided Diebold-Mariano test, Newey-West variance with 48 lags, p < 0.05).'))

    # what the bandits pick: share of hours each forecaster is chosen (all seeds), for the discussion
    share = []
    for pair in pairs:
        for n in ['NB2', 'NB3', 'CEXP4', 'LinUCB', 'NeuralUCB']:
            c = np.concatenate([choices[(pair, n, s)] for s in range(b.n_seeds)])
            share.append(dict(pair=pair, policy=n, **{a: np.mean(c == i) for i, a in enumerate(b.arms)}))
    share = pd.DataFrame(share)
    share.to_csv(TABLES / 'choice_shares.csv', index=False)
    (TABLES / 'tables.html').write_text('<html><body style="font-family:Arial">\n' + '\n<br>\n'.join(html) +
                                        '\n</body></html>\n')
    for name in ('table4', 'table5', 'table6'):
        print((TABLES / f'{name}.md').read_text())
    print(share.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
