"""
Full-information extension for the FX application: a committee of neural gating networks combined by Hedge.

Every hour all forecasters' losses are observed, so the bandit machinery is unnecessary. Each member is a gating network
g_m: context -> softmax weights over the K forecasters, and its forecast is the weighted geometric mean
f_m = exp(sum_k w_k log F_k). That is the same combination rule as the project's Hedge and regime-Hedge. Each member is
trained online by SGD on QLIKE(rv, f_m), the evaluation loss itself. A Hedge layer over members, with fixed share,
weights the members by their realized loss. CEXP4's three changes carry over:
- no importance weights (full information)
- every member is credited every round
- fixed share for drift
"""
import numpy as np
import pandas as pd


# ---------- Hedge baselines (Freund & Schapire, 1997) ----------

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


def hedge_weights(regimes: np.ndarray, gains: np.ndarray, eta: float | None) -> dict[str, np.ndarray]:
    """Hedge over the forecasters, and Regime-Hedge (one Hedge per session x vol-level cell); gains in [0, 1]."""
    return {'Hedge': run_hedge(gains, eta), 'Regime-Hedge': run_hedge(gains, eta, cells=pd.factorize(regimes)[0])}


def log_mix(W: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Weighted geometric mean of variance forecasts (QLIKE is convex in log f)."""
    return np.exp((W * np.log(F)).sum(axis=1))


# ---------- Neural Hedge ----------

def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def qlike(rv: np.ndarray | float, f: np.ndarray | float) -> np.ndarray | float:
    r = rv / f
    return r - np.log(r) - 1.0


class GatingNet:
    """
    x -> softmax(W2 tanh(W1 x + b1)), or softmax(W2 x) when hidden=0. W2 starts at zero, so every member starts with
    equal weights on all forecasters.
    """

    def __init__(self, n_in: int, hidden: int, n_out: int, lr: float, grad_clip: float, rng: np.random.Generator):
        self.hidden, self.lr, self.grad_clip = hidden, lr, grad_clip
        if hidden:
            self.W1 = rng.normal(0.0, 1.0 / np.sqrt(n_in), (hidden, n_in))
            self.b1 = np.zeros(hidden)
        self.W2 = np.zeros((n_out, hidden or n_in))
        self._h = None

    def weights(self, x: np.ndarray) -> np.ndarray:
        self._h = np.tanh(self.W1 @ x + self.b1) if self.hidden else x
        return _softmax(self.W2 @ self._h)

    def step(self, x: np.ndarray, w: np.ndarray, log_f: np.ndarray, rv: float) -> None:
        """One SGD step on QLIKE(rv, exp(w . log_f)) (call right after weights(x))."""
        lf = w @ log_f
        g = np.clip(1.0 - rv / np.exp(lf), -self.grad_clip, self.grad_clip)    # dQLIKE / dlog f
        gz = g * w * (log_f - lf)                                              # through the softmax
        if self.hidden:
            gh = (self.W2.T @ gz) * (1.0 - self._h ** 2)
            self.W1 -= self.lr * np.outer(gh, x)
            self.b1 -= self.lr * gh
        self.W2 -= self.lr * np.outer(gz, self._h)


def run_neural_hedge(x: np.ndarray, log_F: np.ndarray, rv: np.ndarray, q_bench: np.ndarray, reward_clip: float,
                     hidden_sizes: list[int],
                     learning_rates: list[float], eta: float, fixed_share: float, combine: str, grad_clip: float,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Play the committee over all decisions (full information).

    Args:
        x: decisions x features context
        log_F: decisions x K log variance forecasts
        rv: realized variance per decision
        q_bench, reward_clip: Hedge gain of a member = its QLIKE gain over the benchmark (HAR) at that decision, clipped to
            [-c, c] and mapped to [0, 1] (the bandits' reward)
        hidden_sizes, learning_rates: committee = every pair (hidden 0 = linear gating)
        eta: Hedge learning rate over members; fixed_share: per-round mixing toward uniform
        combine: 'hedge' (Hedge over members) or 'average' (uniform over members)
        grad_clip: bound on dQLIKE/dlog f (realized-variance spikes)

    Returns:
        W: decisions x K committee weights over forecasters (before seeing that decision's outcome)
        member_loss: decisions x M per-member QLIKE (each member's own forecast)
    """
    T, K = log_F.shape
    members = [GatingNet(x.shape[1], h, K, lr, grad_clip, rng) for h in hidden_sizes for lr in learning_rates]
    M = len(members)
    logq = np.zeros(M)
    W = np.empty((T, K))
    member_loss = np.empty((T, M))
    for t in range(T):
        Wm = np.array([m.weights(x[t]) for m in members])                     # (M, K)
        q = _softmax(logq) if combine == 'hedge' else np.full(M, 1.0 / M)
        W[t] = q @ Wm
        losses = qlike(rv[t], np.exp(Wm @ log_F[t]))
        member_loss[t] = losses
        for m, wm in zip(members, Wm):
            m.step(x[t], wm, log_F[t], rv[t])
        if combine == 'hedge':
            logq += eta * (np.clip(q_bench[t] - losses, -reward_clip, reward_clip) + reward_clip) / (2 * reward_clip)
            if fixed_share > 0:
                logq = np.log((1 - fixed_share) * _softmax(logq) + fixed_share / M)
    return W, member_loss
