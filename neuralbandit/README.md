# Fixing the neural networks committee for contextual bandits, with an application to FX volatility

Reproduction of Allesiardo, Féraud & Bouneffouf (2014), *A Neural Networks Committee for the Contextual Bandit Problem*
(arXiv:1409.8191), section 5. It is extended with **Committee-EXP4**, a committee that:
- credits every member every round (EXP4 instead of EXP3)
- trains each arm network by plain regression on the played arm's reward, without the paper's 1/P importance weights
- optionally uses fixed-share mixing to track drift

Three parts:
1. **Reproduction.** Forest Cover Type, stationary and drift, against Banditron, LinUCB and CTS (`run.py`).
2. **Committee-EXP4 (CEXP4).** The fixed committee, with ablations and NeuralUCB/NeuralTS baselines (`run.py`).
3. **FX application.** Hourly selection among deep-learning and econometric forecasters of FX realized variance, from the
   sibling `../forecasting` project (`fx_application.py`), with a 17-input context (no weekday dummies):
   - bandit feedback: the Forest Cover policies (Banditron, LinUCB, CTS, NeuralUCB, NeuralTS, NB2, NB3, CEXP4) with
     their Forest Cover settings, no retuning
   - full information: the *Neural Hedge* committee (`fx_gating.py`) against Hedge and Regime-Hedge
   - tables (csv / md / tex / html) in `results/fx/tables/`

## Setup (paper, section 5)
- **Data.** Forest Cover Type (UCI, 581,012 rows).
  - Each of the 10 continuous variables becomes 5 equal-frequency binary indicators. The wilderness area (4) and soil type
    (40) are one-hot, giving 94 binary inputs with exactly 12 active per row.
  - The 7 classes are the arms, with reward 1 if the chosen class is correct.
- **Stream.** The dataset is shuffled once and played in a loop for 2.5M rounds, each seed starting at a random position.
  All algorithms share the same stream per seed.
- **Drift setting.** Labels rotate 1→2→…→7→1 every 500k rounds.
- **Regret.** Measured against an offline classifier with 93% accuracy. We also report accuracy on the last 100k rounds
  and, under drift, the rounds needed to recover after each drift.
- **Algorithms.**
  - Random
  - Banditron
  - LinUCB (disjoint)
  - CTS (linear Thompson sampling)
  - NeuralBandit2 / NeuralBandit3: γ=0.005, γ_model=0.1, a committee of hidden sizes {1,5,25,50,100} × learning rates
    {0.01,0.1,1}, i.e. 15 members
- **Seeds.** 10 seeds, as in the paper.
- **Unreported hyperparameters.** The paper does not give Banditron γ, LinUCB α or CTS v. `tune.py` selects them on a
  200k-round prefix with tuning seeds (100, 101), separate from the reported seeds.

## How to run
```
pip install -r ../requirements.txt
python tune.py                # optional: re-derive the baseline hyperparameters
python run.py                 # Forest Cover: every (setting, algorithm, seed) not cached yet, then summary tables + figures
python fx_application.py      # FX application (downloads the bars and trains the forecasters in ../forecasting if not cached)
```
Each run is cached in `results/<setting>/` under a hash of everything it depends on. Changing an algorithm's settings in
`config.yaml` therefore re-runs only that algorithm. On an 8-core M1, the full grid takes about 1 h; the linear baselines
take seconds per run, and a NeuralBandit run takes 3–13 min depending on load.

## Structure
```
neuralbandit/
├── config.yaml          # every setting; algorithms = name -> {kind, parameters}
├── run.py               # run missing jobs, then report
├── tune.py              # baseline hyperparameter selection on a held-out prefix
├── fx_application.py    # FX application: bandit (CEXP4) and full-information (Neural Hedge) policies
├── fx_policies.py       # CEXP4 for continuous contexts (forecasting-project policy interface)
├── fx_gating.py         # Neural Hedge: committee of gating networks + Hedge over members
├── src/
│   ├── config.py        # typed config, run cache keys
│   ├── data.py          # download + 94-dim binary encoding (stored as active-input indices)
│   ├── kernels.py       # numba kernels: Random, Banditron, LinUCB/CTS, NeuralUCB/TS, NeuralBandit2/3, Committee-EXP4
│   ├── runner.py        # streams, seeding, parallel jobs, cache
│   └── report.py        # summary tables, regret / rolling-accuracy figures
├── results/             # cached runs + summary_*.csv (not committed)
└── figures/             # regret / rolling-accuracy figures (not committed)
```

## Implementation notes (paper ambiguities)
- **NB2 importance weight.** Eq. (1) divides by P(k). For NB2 we use the probability with which the arm was actually
  played (the mixture over committee members), since Theorem 1's unbiasedness needs it. Each member's own γ-greedy
  probability is available as `importance_weight: member`.
- **NB3 EXP3 updates.** Algorithm 3 says "update of each EXP3 weight vectors", so each arm's EXP3 credits its chosen
  member with the round's reward (`exp3_update: all`). Updating only the played arm's EXP3 is available as `played`.
- **Indicator in eq. (1).** The paper writes 1[k̂_t = k] in eq. (1). Theorem 1 only holds with the *played* arm k̃_t,
  which is what we implement.
- **CTS sampling.** Arms are scored independently, so CTS samples each arm's score from its exact marginal
  N(x·μ̂_k, v² xᵀB_k⁻¹x). That is equivalent to sampling μ_k, and costs O(nnz²) per arm.
