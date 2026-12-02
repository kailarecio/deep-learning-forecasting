<div align="center">
<h1 align="center"> Extending a Neural Contextual Bandits Committee with an
Application to FX Volatility Forecasting </h1>

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/downloads/release/python-3120/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-red)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/Platform-macOS%20arm64-orange)](https://support.apple.com/en-us/116943)
</div>

---

## Introduction

We reproduce the NeuralBandit committee of [Allesiardo, Féraud & Bouneffouf (2014)](https://arxiv.org/abs/1409.8191) on Forest Cover Type and extend it with **Committee-EXP4 (CEXP4)**, which credits every committee member every round. We then apply the same policies to choose among FX volatility forecasters hour by hour.

**Key Features:**
- **Reproduction:** NeuralBandit2/3 against Banditron, LinUCB, CTS, NeuralUCB and NeuralTS, with stationary and drifting labels.
- **CEXP4:** an extended committee with ablations.
- **FX application:** RNN, LSTM, GRU, HAR and GARCH forecasts of hourly realized variance for four currency pairs, used as bandit arms.

---

## Usage

### Requirements
```bash
git clone https://github.com/kailarecio/deep-learning-forecasting.git && cd deep-learning-forecasting
conda create -n env_nb python=3.12 -y
conda activate env_nb
pip install -r requirements.txt
```

### Forest Cover Type
Settings live in `neuralbandit/config.yaml`. The dataset is downloaded on the first run.
```bash
cd neuralbandit
python run.py
```
Results are saved to `neuralbandit/results/` and figures to `neuralbandit/figures/`.

### FX Application
Forecaster settings live in `forecasting/src/config/vol_config.yaml`. The first run downloads the Dukascopy data and trains the forecasters (about 1 hour).
```bash
cd neuralbandit
python fx_application.py
```
Tables are saved to `neuralbandit/results/fx/tables/`.

---
