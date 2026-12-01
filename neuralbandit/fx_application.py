"""
Application: online selection among FX volatility forecasters (RNN, LSTM, GRU, HAR, GARCH, dl_mean) for four currency
pairs. The forecasts come from the sibling ../forecasting project (walk-forward, out-of-sample).

Two settings, every randomized policy with FX['n_seeds'] seeds (10, as on Forest Cover):
1. Bandit feedback (Table 5): each hour a policy picks ONE forecaster and only sees that forecaster's loss.
   The policies are the ones of the Forest Cover comparison, with the same settings (config.yaml), no retuning:
   Banditron, LinUCB, CTS, NeuralUCB, NeuralTS, NB2, NB3, CEXP4. Reward = QLIKE gain over HAR, clipped to [-0.5, 0.5]
   and mapped to [0, 1].
2. Full information (Table 6): every forecaster's loss is observed each hour, so the forecasts can be combined.
   Hedge and Regime-Hedge against Neural Hedge (fx_gating.py).

Outputs in results/fx/tables/: table4 (single forecasters), table5 (bandits), table6 (combinations) and dm_tests
(pairwise Diebold-Mariano) as .csv, .md, .tex, plus one tables.html to copy into a document.

Usage: python fx_application.py   (downloads the data and trains the forecasters in ../forecasting if not cached)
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
# module), so `src` is forecasting/src here; fx_policies.py and fx_gating.py sit next to this file
sys.path[:0] = [str(FORECASTING)]

ALGOS = yaml.safe_load((HERE / 'config.yaml').read_text())['algorithms']     # Forest Cover settings
BANDITS = ['Banditron', 'LinUCB', 'CTS', 'NeuralUCB', 'NeuralTS', 'NB2', 'NB3', 'CEXP4']    # Forest Cover table order
FORECASTERS = ['HAR', 'GARCH', 'RNN', 'LSTM', 'GRU', 'dl_mean']
COMBINED = ['dl_mean', 'Hedge', 'Regime-Hedge', 'Neural Hedge']
FX = dict(arms=['RNN', 'LSTM', 'GRU', 'HAR', 'GARCH', 'dl_mean'],    # arm order of the cached runs
          n_seeds=10,             # seeds per randomized policy, as on Forest Cover
          err_window=24,          # hours in each forecaster's recent-QLIKE context input
          reward_clip=0.5,        # reward = QLIKE(HAR) - QLIKE(arm), clipped to [-c, c], then mapped to [0, 1]
          hedge_eta=None,         # None = theory value sqrt(8 ln K / T) (per cell for Regime-Hedge)
          dm_lags=48)             # Newey-West lags for Diebold-Mariano: vol loss differentials are persistent
NEURAL_HEDGE = dict(hidden_sizes=[1, 5, 25, 50, 100], learning_rates=[0.01, 0.1, 1.0], fixed_share=1e-4, grad_clip=10.0)
CONTEXT_VERSION = 'v2-no-weekday'
VOL_LEVELS = np.array(['low', 'mid', 'high'], dtype=object)


# ---------- the decision problem ----------

def decision_frame(market: pd.DataFrame, oos: pd.DataFrame, end_pos: int) -> pd.DataFrame:
    """
    Out-of-sample hours with the context inputs, the regime label (session x vol tercile, for Regime-Hedge) and each
    forecaster's QLIKE over the past err_window hours. The loss of the forecast made at t is only known at the end of
    t+1, hence the shift.
    """
    from src.evaluation.metrics import qlike
    dec = oos.join(market[['rv24', 'shock', 'rel_spread', 'trend', 'tod_sin', 'tod_cos', 'session']])
    dec['session'] = dec['session'].astype(str)
    cutoffs = market['rv24'].iloc[:end_pos].quantile([1 / 3, 2 / 3]).to_numpy()     # terciles of pre-test data
    dec['regime'] = dec['session'] + '|' + VOL_LEVELS[np.digitize(dec['rv24'].to_numpy(), cutoffs)]
    err_cols = [f'err_{m}' for m in FX['arms']]
    for m in FX['arms']:
        dec[f'err_{m}'] = qlike(dec['rv_true'], dec[m]).shift(1).rolling(FX['err_window'], min_periods=1).mean()
    dec[err_cols] = dec[err_cols].fillna(dec[err_cols].stack().median())
    return dec


def context(dec: pd.DataFrame, market: pd.DataFrame, end_pos: int) -> np.ndarray:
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

    arms = FX['arms']
    err_ref = dec[[f'err_{m}' for m in arms]].iloc[:FX['err_window']].stack().median()
    cols = [np.ones(len(dec)), z('rv24', True), z('shock', False), z('rel_spread', True), z('trend', False),
            dec['tod_sin'].to_numpy(), dec['tod_cos'].to_numpy()]
    cols += [(dec['session'] == s.value).to_numpy(dtype=float) for s in Session if s != Session.ASIA]
    cols += [(dec[f'err_{m}'] / err_ref).clip(upper=5.0).to_numpy() for m in arms]
    return np.column_stack(cols)


# ---------- policies ----------

def make_policy(name: str, K: int, D: int, reward_clip: float, rng: np.random.Generator):
    from fx_policies import (BanditronPolicy, CommitteePolicy, LinearPolicy, NeuralBandit2, NeuralBandit3Policy,
                             NeuralUCBPolicy)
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
    from fx_policies import play_bandit
    rng = np.random.default_rng([base_seed, 3000 + BANDITS.index(name), seed])
    return play_bandit(make_policy(name, rewards.shape[1], x.shape[1], reward_clip, rng), x, rewards)


def _hedge_worker(x, log_F, rv, q_bench, reward_clip, seed, base_seed):
    from fx_gating import hedge_eta, run_neural_hedge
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

def fmt(mean: float, sd: float | None, marks: str, bold: bool, digits: int = 3) -> str:
    s = f'{mean:.{digits}f}' + marks + (f' ({sd:.{digits}f})' if sd is not None else '')
    return f'<<{s}>>' if bold else s      # << >> = bold, rendered per format in write_table


def write_table(name: str, title: str, rows: list[tuple[str, dict]], cols: list[str], notes: str) -> str:
    """rows: (label, {column: cell text}). Writes csv / md / tex; returns html."""
    plain = lambda c: c.replace('<<', '').replace('>>', '')
    pd.DataFrame([dict(method=l, **{c: plain(v) for c, v in cells.items()}) for l, cells in rows]) \
        .to_csv(TABLES / f'{name}.csv', index=False)
    md = [f'**{title}**', '', '| Method | ' + ' | '.join(cols) + ' |', '|---|' + '---:|' * len(cols)]
    tex = [r'\begin{table}[t]', rf'\caption{{{title}}}', rf'\label{{tab:{name}}}', r'\resizebox{\linewidth}{!}{%',
           r'\begin{tabular}{l' + 'r' * len(cols) + '}', r'\toprule', 'Method & ' + ' & '.join(cols) + r' \\',
           r'\midrule']
    html = [f'<p><b>{title}</b></p>', '<table border="1" cellpadding="4" style="border-collapse:collapse">',
            '<tr><th>Method</th>' + ''.join(f'<th>{c}</th>' for c in cols) + '</tr>']
    for label, cells in rows:
        md.append(f'| {label} | ' + ' | '.join(cells[c].replace('*', r'\*').replace('<<', '**').replace('>>', '**')
                                                for c in cols) + ' |')
        texcells = [cells[c].replace('*', '$^{*}$').replace('†', r'$^{\dagger}$').replace('<<', r'\textbf{')
                    .replace('>>', '}') for c in cols]
        tex.append(label.replace('_', r'\_') + ' & ' + ' & '.join(texcells) + r' \\')
        html.append(f'<tr><td>{label}</td>' + ''.join(
            f'<td align="right">{cells[c].replace("<<", "<b>").replace(">>", "</b>")}</td>' for c in cols) + '</tr>')
    md += ['', 'Notes: ' + notes.replace('*', r'\*')]
    tex += [r'\bottomrule', r'\end{tabular}}',
            r'\par\smallskip\footnotesize Notes: ' + notes.replace('*', '$^{*}$').replace('†', r'$^{\dagger}$'),
            r'\end{table}']
    html += ['</table>', f'<p><small>Notes: {notes}</small></p>']
    (TABLES / f'{name}.md').write_text('\n'.join(md) + '\n')
    (TABLES / f'{name}.tex').write_text('\n'.join(tex) + '\n')
    return '\n'.join(html)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    os.chdir(FORECASTING)                       # the forecasting config's cache_dir is relative to that project
    from fx_gating import hedge_weights, log_mix
    from fx_policies import to_unit_reward
    from src.dto.config import VolConfig
    from src.dto.enums import BENCH
    from src.evaluation.metrics import diebold_mariano, qlike
    from src.training.walk_forward import load_or_run_forecasts, load_pair_data

    config = VolConfig.from_path(Path('src/config/vol_config.yaml'))
    n_seeds, clip = FX['n_seeds'], FX['reward_clip']
    data = load_pair_data(config)
    forecasts = load_or_run_forecasts(data, config)
    pairs = list(data)
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 4) - 2)

    problems = {}
    for pair, d in data.items():
        dec = decision_frame(d.market, forecasts[pair].oos, d.oos_start)
        x = context(dec, d.market, d.oos_start)
        rv, F = dec['rv_true'].to_numpy(), dec[FX['arms']].to_numpy()
        q_har = qlike(rv, dec[BENCH].to_numpy())
        rewards = np.clip(q_har[:, None] - qlike(rv[:, None], F), -clip, clip)
        problems[pair] = dict(dec=dec, x=x, rv=rv, F=F, q_har=q_har, rewards=rewards,
                              hedge=hedge_weights(dec['regime'].to_numpy(), to_unit_reward(rewards, clip),
                                                  FX['hedge_eta']))
    logging.info(f'context: {problems[pairs[0]]["x"].shape[1]} inputs, '
                 f'{len(problems[pairs[0]]["x"]):,} hours per pair')

    spec = [CONTEXT_VERSION, {n: ALGOS[n] for n in BANDITS}, clip, n_seeds, config.seed]
    jobs = {(pair, n, s): (n, pr['x'], pr['rewards'], clip, s, config.seed)
            for pair, pr in problems.items() for n in BANDITS for s in range(n_seeds)}
    choices = cached_runs('fx_bandit', spec, jobs, _bandit_worker, n_workers)
    spec = [CONTEXT_VERSION, NEURAL_HEDGE, clip, n_seeds, config.seed]
    jobs = {(pair, s): (pr['x'], np.log(pr['F']), pr['rv'], pr['q_har'], clip, s, config.seed)
            for pair, pr in problems.items() for s in range(n_seeds)}
    hedge_W = cached_runs('fx_neural_hedge', spec, jobs, _hedge_worker, n_workers)

    # per pair: per-hour QLIKE (seeds x hours) of every method
    losses = {}
    for pair, pr in problems.items():
        rv, F, dec = pr['rv'], pr['F'], pr['dec']
        L = {f: qlike(rv, dec[f].to_numpy())[None] for f in FORECASTERS}
        for n in BANDITS:
            L[n] = np.array([qlike(rv, F[np.arange(len(rv)), choices[(pair, n, s)]]) for s in range(n_seeds)])
        L['Hedge'] = qlike(rv, log_mix(pr['hedge']['Hedge'], F))[None]
        L['Regime-Hedge'] = qlike(rv, log_mix(pr['hedge']['Regime-Hedge'], F))[None]
        L['Neural Hedge'] = np.array([qlike(rv, log_mix(hedge_W[(pair, s)], F)) for s in range(n_seeds)])
        losses[pair] = L

    def ratio(pair, m):
        r = losses[pair][m].mean(1) / losses[pair]['HAR'].mean()
        return r.mean(), (r.std(ddof=1) if len(r) > 1 else None)

    def dm(pair, a, c):     # one-sided DM on the seed-averaged hourly loss: H1 = a has lower expected loss than c
        return diebold_mariano(losses[pair][a].mean(0), losses[pair][c].mean(0), FX['dm_lags'])

    def beats(pair, a, c):
        return dm(pair, a, c)[1] < 0.05

    star_note = ('* = significantly lower QLIKE than HAR (one-sided Diebold-Mariano test, Newey-West variance with '
                 f'{FX["dm_lags"]} lags, p < 0.05)')
    html, raw = [], []

    # Table 4: single forecasters (deterministic: no sd)
    best = {p: min(ratio(p, f)[0] for f in FORECASTERS) for p in pairs}
    rows = []
    for f in FORECASTERS:
        rows.append((f, {p: fmt(ratio(p, f)[0], None, '*' if f != 'HAR' and beats(p, f, 'HAR') else '',
                                np.isclose(ratio(p, f)[0], best[p])) for p in pairs}))
    html.append(write_table(
        'table4', 'Table 4: QLIKE of single forecasters relative to HAR', rows, pairs,
        f'Lower is better, and below 1 beats HAR. Bold marks the best forecaster per pair. {star_note}. '
        'Forecasters are deterministic and have no sd.'))

    # Table 5: bandit policies, QLIKE ratio and regret against the best single forecaster in hindsight
    best_fixed = {p: min(FORECASTERS, key=lambda f: losses[p][f].sum()) for p in pairs}
    regret = {(p, n): losses[p][n].sum(1) - losses[p][best_fixed[p]].sum() for p in pairs for n in BANDITS}
    best_q = {p: min(ratio(p, n)[0] for n in BANDITS) for p in pairs}
    best_r = {p: min(regret[(p, n)].mean() for n in BANDITS) for p in pairs}
    cols = [f'{p} {k}' for p in pairs for k in ('QLIKE', 'Regret')]
    rows = []
    for n in BANDITS:
        cells = {}
        for p in pairs:
            mean, sd = ratio(p, n)
            cells[f'{p} QLIKE'] = fmt(mean, sd, '*' if beats(p, n, 'HAR') else '', np.isclose(mean, best_q[p]))
            r = regret[(p, n)]
            cells[f'{p} Regret'] = fmt(r.mean(), r.std(ddof=1), '', np.isclose(r.mean(), best_r[p]), digits=0)
            raw.append(dict(table=5, method=n, pair=p, qlike_ratio=mean, sd=sd, regret=r.mean(), regret_sd=r.std(ddof=1),
                            dm_vs_har=dm(p, n, 'HAR')[0]))
        rows.append((n, cells))
    html.append(write_table(
        'table5', f'Table 5: QLIKE and cumulative regret of bandit policies, mean (sd) over {n_seeds} seeds', rows, cols,
        'Lower is better. QLIKE is relative to HAR. Regret = cumulative QLIKE of the policy minus that of the best single '
        'forecaster in hindsight (' + ', '.join(f'{best_fixed[p]} for {p}' for p in pairs) + '), over about 37,000 '
        f'out-of-sample hours. Bold marks the best policy per pair. {star_note}.'))

    # Table 6: combined forecasts (full information)
    best = {p: min(ratio(p, m)[0] for m in COMBINED) for p in pairs}
    rows = []
    for m in COMBINED:
        cells = {}
        for p in pairs:
            mean, sd = ratio(p, m)
            marks = ('*' if beats(p, m, 'HAR') else '') + ('†' if m == 'Neural Hedge' and beats(p, m, 'Regime-Hedge') else '')
            cells[p] = fmt(mean, sd, marks, np.isclose(mean, best[p]))
            raw.append(dict(table=6, method=m, pair=p, qlike_ratio=mean, sd=sd, dm_vs_har=dm(p, m, 'HAR')[0]))
        rows.append(('dl_mean (Table 4)' if m == 'dl_mean' else m, cells))
    html.append(write_table(
        'table6', f'Table 6: QLIKE of combined forecasts relative to HAR, mean (sd) over {n_seeds} seeds', rows, pairs,
        f'Lower is better. Bold marks the best method per pair. {star_note}; † = Neural Hedge has significantly lower '
        'QLIKE than Regime-Hedge (same test). dl_mean, Hedge and Regime-Hedge are deterministic, so they have no sd.'))
    pd.DataFrame(raw).to_csv(TABLES / 'tables_raw.csv', index=False)

    # pairwise Diebold-Mariano statistics, for the discussion
    tests = [('CEXP4', 'NB2'), ('CEXP4', 'NB3'), ('CEXP4', 'NeuralUCB'), ('CEXP4', 'LinUCB'), ('CEXP4', 'dl_mean'),
             ('Neural Hedge', 'Regime-Hedge'), ('Neural Hedge', 'Hedge'), ('Neural Hedge', 'dl_mean')]
    rows = [(f'{a} vs {c}', {p: f'{dm(p, a, c)[0]:.2f}' + ('*' if beats(p, a, c) else '') for p in pairs})
            for a, c in tests]
    html.append(write_table(
        'dm_tests', 'Diebold-Mariano statistics of pairwise comparisons', rows, pairs,
        f'Negative = the first method has lower QLIKE. * = one-sided p < 0.05 (Newey-West variance, {FX["dm_lags"]} lags). '
        f'Losses of randomized policies are averaged over the {n_seeds} seeds before testing.'))

    # what the bandits pick, and how often they pick that hour's best forecaster (for the discussion)
    hits, share = [], []
    for p in pairs:
        best_hour = problems[p]['rewards'].argmax(1)
        for n in BANDITS:
            c = np.stack([choices[(p, n, s)] for s in range(n_seeds)])
            hits.append(dict(policy=n, pair=p, hit_rate=np.mean(c == best_hour)))
            share.append(dict(pair=p, policy=n, **{a: np.mean(c == i) for i, a in enumerate(FX['arms'])}))
    pd.DataFrame(hits).to_csv(TABLES / 'hit_rates.csv', index=False)
    pd.DataFrame(share).to_csv(TABLES / 'choice_shares.csv', index=False)

    (TABLES / 'tables.html').write_text('<html><body style="font-family:Arial">\n' + '\n<br>\n'.join(html) +
                                        '\n</body></html>\n')
    for name in ('table4', 'table5', 'table6', 'dm_tests'):
        print((TABLES / f'{name}.md').read_text())


if __name__ == '__main__':
    main()
