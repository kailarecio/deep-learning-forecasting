"""
Pick the baseline hyperparameters the paper does not report (Banditron gamma, LinUCB alpha, CTS v, NeuralUCB/TS lr, nu): each value is played
on a 200k-round stationary prefix for 2 tuning seeds (100, 101; the reported runs use seeds 0..n_seeds-1), and the value
with the highest mean accuracy goes into config.yaml. Usage: python tune.py [algorithm ...]
"""
import sys

import numpy as np

from src.config import load_config
from src.data import n_features
from src.runner import algo_seed, make_stream, play

GRID = {   # algorithm -> list of parameter overrides
    'Banditron': [dict(gamma=g) for g in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)],
    'LinUCB': [dict(alpha=a) for a in (0.01, 0.03, 0.1, 0.3, 1.0)],
    'CTS': [dict(v=v) for v in (0.01, 0.03, 0.1, 0.3, 1.0)],
    'NeuralUCB': [dict(lr=lr, nu=nu) for lr in (0.1, 1.0, 3.0) for nu in (0.01, 0.1, 1.0)],
    'NeuralTS': [dict(lr=lr, nu=nu) for lr in (0.1, 1.0, 3.0) for nu in (0.01, 0.1, 1.0)],
}
HORIZON, TUNE_SEEDS = 200_000, (100, 101)


def main() -> None:
    cfg = load_config()
    D = n_features(cfg.data)
    names = sys.argv[1:] or list(GRID)
    for name in names:
        accs = []
        for override in GRID[name]:
            spec = cfg.algorithms[name] | override
            accs.append(np.mean([play(spec, make_stream(cfg, 'stationary', s, HORIZON), D, algo_seed(cfg, name, s)).mean()
                                 for s in TUNE_SEEDS]))
        best = GRID[name][int(np.argmax(accs))]
        print(f'{name}: ' + ', '.join(f'{o}: {a:.4f}' for o, a in zip(GRID[name], accs)) + f'  -> best {best}', flush=True)


if __name__ == '__main__':
    main()
