# Deep Learning vs Econometric FX Volatility Forecasting

## Background
Next-hour realized variance of four FX majors (USDJPY, EURUSD, GBPUSD, AUDUSD), forecast by recurrent networks
(RNN, LSTM, GRU) and econometric benchmarks (HAR-RV, GARCH(1,1), random walk). The forecasters are then used as the
arms of an online model-selection problem, starting from the NeuralBandit committee of Allesiardo, Féraud &
Bouneffouf (2014) and comparing it with full-information combination (Hedge, regime-conditioned Hedge).

* Data: Dukascopy 5-minute bid/ask bars, Nov 2016 – Oct 2026, aggregated to hourly realized variance
* Evaluation: expanding walk-forward, 12 six-month test blocks after 4 years of training, every model refit before each
  block (24-hour embargo); QLIKE and MSE, Diebold–Mariano (Newey–West) tests, Model Confidence Set
* Every setting lives in `src/config/vol_config.yaml`

## How to run
```
pip install -r ../requirements.txt
python ../neuralbandit/fx_application.py   # loads or builds every forecast, then runs the model-selection policies
```
The first run downloads the bars (~4 min per pair) and trains 24 networks (~70 min on 4 cores); everything is cached
in `data_cache/` under a hash of the config sections it depends on, so later runs take under a minute and only the parts
whose settings changed are recomputed.

## Structure
```
forecasting/
├── README.md
├── data_cache/                        # cached bars and forecasts (not committed)
└── src/
    ├── config/
    │   ├── vol_config.yaml            # every hyperparameter
    │   └── logging_config.py
    ├── dto/
    │   ├── config.py                  # VolConfig dataclasses (strict YAML loading, cache-file hashing)
    │   ├── enums.py                   # model / session / bandit names
    │   └── fold.py                    # walk-forward folds
    ├── data/
    │   ├── market_data.py             # Dukascopy download (cached), 5-min bars -> hourly realized variance, spread, sessions, targets
    │   └── features.py                # diurnal factors, deseasonalized HAR / network inputs
    ├── models/
    │   ├── rnn.py                     # RNN / LSTM / GRU forecaster and training loop
    │   ├── statistical.py             # random walk, HAR (and HAR-X ablations), GARCH(1,1)
    │   └── bandits/
    │       ├── neural.py              # NeuralBandit committee (Allesiardo et al., 2014)
    │       ├── exp3.py                # EXP3 (bandit feedback, no context)
    │       ├── hedge.py               # Hedge and per-regime Hedge (full information)
    │       └── play.py                # runs a policy over the decision sequence
    ├── training/
    │   ├── walk_forward.py            # fits every forecaster fold by fold (networks in parallel), caching
    │   ├── selection.py               # regimes, bandit context and rewards, runs every selection policy
    │   └── parallel.py                # process pool for single-threaded jobs
    ├── evaluation/
    │   ├── metrics.py                 # QLIKE, Diebold-Mariano, Model Confidence Set
    │   └── report.py                  # cross-pair result tables
    └── plotting/
        ├── style.py                   # one colour per model across every chart
        └── charts.py                  # daily vol, cumulative gains, DM matrices, regime grids
```
Diagnostics for a single pair (data quality, zoomed forecasts, volatility targeting) live in the
separate `forecasting_appendix` folder, which imports this repo.
