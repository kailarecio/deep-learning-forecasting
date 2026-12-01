import numpy as np
import pandas as pd


class Hedge:
    """Exponential weights (Freund & Schapire, 1997) over K experts on gains in [0, 1]."""

    def __init__(self, n_experts: int, eta: float):
        self.eta = eta
        self.logw = np.zeros(n_experts)

    def weights(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def update(self, gains: np.ndarray) -> None:
        self.logw += self.eta * gains


def hedge_eta(n_experts: int, horizon: int, eta: float | None = None) -> float:
    """The given learning rate, or the theory value sqrt(8 ln K / T) when eta is None."""
    return float(eta) if eta is not None else float(np.sqrt(8 * np.log(n_experts) / max(horizon, 1)))


def run_hedge(gains: np.ndarray, eta: float | None = None, cells: np.ndarray | None = None) -> np.ndarray:
    """
    Weights Hedge uses at every decision (before seeing that decision's gains).

    Args:
        gains: decisions x experts, in [0, 1]
        eta: learning rate (None = theory value per learner)
        cells: optional cell id per decision -> one independent Hedge per cell

    Returns:
        decisions x experts weight matrix.
    """
    T, K = gains.shape
    cells = np.zeros(T, dtype=int) if cells is None else cells
    counts = pd.Series(cells).value_counts()
    learners = {c: Hedge(K, hedge_eta(K, int(n), eta)) for c, n in counts.items()}
    W = np.empty((T, K))
    for t in range(T):
        learner = learners[cells[t]]
        W[t] = learner.weights()
        learner.update(gains[t])
    return W


def draw_from_weights(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random expert per decision, drawn with probabilities W[t]."""
    return np.minimum((W.cumsum(axis=1) < rng.random(len(W))[:, None]).sum(axis=1), W.shape[1] - 1)
