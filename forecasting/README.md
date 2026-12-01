# FX Volatility Forecasting

Next-hour realized variance of USDJPY, EURUSD, GBPUSD and AUDUSD, forecast by recurrent networks (RNN, LSTM, GRU) and econometric benchmarks (HAR, GARCH(1,1)).

- **Data:** Dukascopy 5-minute bid/ask bars, Nov 2016 to Oct 2026, aggregated to hourly realized variance.
- **Evaluation:** expanding walk-forward with 12 six-month test blocks after 4 years of training. Every model is refit before each block, with a 24-hour embargo. Forecasts are scored with QLIKE and Diebold–Mariano tests.

Every setting lives in `src/config/vol_config.yaml`. The forecasts are built by `../neuralbandit/fx_application.py` and cached in `data_cache/`.

## Structure
- `src/config/`: settings and logging
- `src/dto/`: typed config, model names and walk-forward folds
- `src/data/`: Dukascopy download, hourly realized variance and model inputs
- `src/models/`: the RNN, LSTM and GRU forecasters, HAR and GARCH, and the shared bandit building blocks (NeuralBandit2 committee, EXP3, Hedge)
- `src/training/`: walk-forward fitting, the decision frame and Hedge baselines for model selection, and parallel jobs
- `src/evaluation/`: QLIKE, Diebold–Mariano
