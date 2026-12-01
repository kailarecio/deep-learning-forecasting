# NeuralBandit

Reproduction of the NeuralBandit committee of [Allesiardo, Féraud & Bouneffouf (2014)](https://arxiv.org/abs/1409.8191) on Forest Cover Type, extended with **Committee-EXP4 (CEXP4)**, and applied to selecting FX volatility forecasters from `../forecasting`.

## Run
```bash
python run.py              # Forest Cover: every (setting, algorithm, seed), then summary tables and figures
python fx_application.py   # FX: forecasts from ../forecasting, then the bandit and full-information policies
```
Runs are cached in `results/` so only algorithms whose settings changed are re-run.

## Files
- `config.yaml`: every Forest Cover setting (algorithms, seeds, drift)
- `run.py`: runs the Forest Cover experiments, stationary + with label drift
- `tune.py`: picks the baseline hyperparameters on a held-out prefix
- `src/`: data download and encoding, the numba implementations of every policy + the runner and reports
- `fx_application.py`: builds the hourly context and rewards from the forecasts, runs every policy and writes the tables to `results/fx/tables/`
- `fx_policies.py`: the bandit policies for FX (NB2 committee, EXP3, and the Forest Cover policies adapted to the FX context)
- `fx_gating.py`: full-information combinations (Hedge, Regime-Hedge and the Neural Hedge committee)
