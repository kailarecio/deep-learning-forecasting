"""Committee-EXP4 for continuous contexts (FX application), with the select / update interface of
forecasting/src/models/bandits. Imported by fx_application.py, which puts ../forecasting first on sys.path."""
import numpy as np

from src.models.bandits.exp3 import to_unit_reward          # forecasting package (on sys.path in fx_application.py)
from src.models.bandits.neural import build_committee


def _softmax(logw: np.ndarray) -> np.ndarray:
    w = np.exp(logw - logw.max())
    return w / w.sum()


class CommitteePolicy:
    """
    NeuralBandit2 generalized as in neuralbandit/src/kernels.py::run_committee (same options, same defaults meaning):
    selector 'exp3' | 'exp4', importance_weight 'inverse' | 'none', fixed_share >= 0. selector='exp3',
    importance_weight='inverse', fixed_share=0 is NeuralBandit2.
    """

    def __init__(self, n_arms: int, n_features: int, hidden_sizes: list[int], learning_rates: list[float], gamma: float,
                 gamma_model: float, reward_clip: float, rng: np.random.Generator, selector: str = 'exp4',
                 eta: float = 0.01, fixed_share: float = 0.0, importance_weight: str = 'none'):
        if selector not in ('exp3', 'exp4') or importance_weight not in ('inverse', 'none'):
            raise ValueError(f'bad options {selector=}, {importance_weight=}')
        self.rng, self.K = rng, n_arms
        self.gamma_model, self.eta, self.fixed_share = gamma_model, eta, fixed_share
        self.exp4, self.inverse_iw = selector == 'exp4', importance_weight == 'inverse'
        self.reward_clip = reward_clip
        self.members = build_committee(n_arms, n_features, hidden_sizes, learning_rates, gamma, rng)
        self.logw = np.zeros(len(self.members))
        self._last = None

    def select(self, x: np.ndarray) -> int:
        P = np.array([m.arm_probs(x) for m in self.members])              # (M, K) members' gamma-greedy advice
        M = len(self.members)
        if self.exp4:
            q = _softmax(self.logw)
            mix = (1 - self.gamma_model) * (q @ P) + self.gamma_model / self.K
            arm = int(self.rng.choice(self.K, p=mix / mix.sum()))
            self._last = (P, q, None, mix[arm])
        else:
            q = (1 - self.gamma_model) * _softmax(self.logw) + self.gamma_model / M
            chosen = int(self.rng.choice(M, p=q))
            arm = int(self.rng.choice(self.K, p=P[chosen]))
            self._last = (P, q, chosen, q @ P[:, arm])
        return arm

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        P, q, chosen, p_arm = self._last
        target = to_unit_reward(reward, self.reward_clip)
        weight = 1.0 / p_arm if self.inverse_iw else 1.0
        for m in self.members:
            m.train(arm, x, target, weight)
        if self.exp4:
            self.logw += self.eta * P[:, arm] * target / p_arm          # every member credited (EXP4)
        else:
            self.logw[chosen] += self.gamma_model * target / (q[chosen] * len(self.members))
        if self.fixed_share > 0:
            self.logw = np.log((1 - self.fixed_share) * _softmax(self.logw) + self.fixed_share / len(self.members))


# ---------- the Forest Cover baselines (src/kernels.py) for dense contexts and rewards in [0, 1] ----------
# Same algorithms and settings as on Forest Cover; the only change is that the 0/1 "correct class" reward becomes the
# unit reward to_unit_reward(clipped QLIKE gain over HAR) in [0, 1].

def _argmax(v: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(np.flatnonzero(v == v.max())))


class BanditronPolicy:
    """Banditron (Kakade et al., 2008): W[played] += r / P(played) x, W[greedy] -= x."""

    def __init__(self, n_arms: int, n_features: int, gamma: float, reward_clip: float, rng: np.random.Generator):
        self.W, self.gamma, self.reward_clip, self.rng = np.zeros((n_arms, n_features)), gamma, reward_clip, rng

    def select(self, x: np.ndarray) -> int:
        K = len(self.W)
        self._greedy = _argmax(self.W @ x, self.rng)
        p = np.full(K, self.gamma / K)
        p[self._greedy] += 1 - self.gamma
        arm = int(self.rng.choice(K, p=p))
        self._p = p[arm]
        return arm

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.W[arm] += to_unit_reward(reward, self.reward_clip) / self._p * x
        self.W[self._greedy] -= x


class LinearPolicy:
    """Disjoint LinUCB (thompson=False, alpha = width) or linear Thompson sampling / CTS (thompson=True, alpha = v)."""

    def __init__(self, n_arms: int, n_features: int, alpha: float, ridge: float, thompson: bool, reward_clip: float,
                 rng: np.random.Generator):
        self.A_inv = np.repeat(np.eye(n_features)[None] / ridge, n_arms, axis=0)
        self.b = np.zeros((n_arms, n_features))
        self.alpha, self.thompson, self.reward_clip, self.rng = alpha, thompson, reward_clip, rng

    def select(self, x: np.ndarray) -> int:
        Ax = self.A_inv @ x                                                     # (K, D)
        mean = np.einsum('kd,kd->k', Ax, self.b)                                # x . theta_k, theta_k = A_k^-1 b_k
        width = np.sqrt(np.maximum(Ax @ x, 0.0))
        z = self.rng.standard_normal(len(mean)) if self.thompson else 1.0
        return _argmax(mean + self.alpha * width * z, self.rng)

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        u = self.A_inv[arm] @ x
        self.A_inv[arm] -= np.outer(u, u) / (1.0 + x @ u)                       # Sherman-Morrison
        self.b[arm] += to_unit_reward(reward, self.reward_clip) * x


class NeuralUCBPolicy:
    """
    NeuralUCB (thompson=False) / NeuralTS (thompson=True) with the diagonal design matrix, one sigmoid MLP per arm without
    biases (the NeuralBandit network), trained by plain SGD on the played arm's reward.
    """

    def __init__(self, n_arms: int, n_features: int, hidden_size: int, lr: float, nu: float, lam: float,
                 thompson: bool, reward_clip: float, rng: np.random.Generator):
        self.W1 = rng.uniform(-0.5, 0.5, (n_arms, hidden_size, n_features))
        self.w2 = rng.uniform(-0.5, 0.5, (n_arms, hidden_size))
        self.Z1, self.Z2 = np.full(self.W1.shape, lam), np.full(self.w2.shape, lam)
        self.lr, self.nu, self.thompson, self.reward_clip, self.rng = lr, nu, thompson, reward_clip, rng

    def _grads(self, x: np.ndarray):
        h = _sigmoid(self.W1 @ x)                                               # (K, H)
        o = _sigmoid(np.einsum('kh,kh->k', self.w2, h))                         # (K,)
        do = o * (1 - o)
        g2 = do[:, None] * h                                                    # d o / d w2
        g1h = do[:, None] * self.w2 * h * (1 - h)                               # d o / d W1 = g1h outer x
        return h, o, g2, g1h

    def select(self, x: np.ndarray) -> int:
        self._x = x
        self._h, self._o, self._g2, self._g1h = self._grads(x)
        var = (self._g2 ** 2 / self.Z2).sum(1) + np.einsum('kh,khd,d->k', self._g1h ** 2, 1.0 / self.Z1, x ** 2)
        z = self.rng.standard_normal(len(var)) if self.thompson else 1.0
        return _argmax(self._o + self.nu * np.sqrt(var) * z, self.rng)

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        h, o, g2, g1h = self._h[arm], self._o[arm], self._g2[arm], self._g1h[arm]
        self.Z2[arm] += g2 ** 2
        self.Z1[arm] += np.outer(g1h ** 2, x ** 2)
        d_out = o - to_unit_reward(reward, self.reward_clip)                    # d/d o of 0.5 (o - r)^2
        self.w2[arm] -= self.lr * d_out * g2
        self.W1[arm] -= self.lr * d_out * np.outer(g1h, x)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


class NeuralBandit3Policy:
    """
    NeuralBandit3 as run on Forest Cover (src/kernels.py, exp3_update='all'): one EXP3 per arm picks the member that
    scores that arm, and every arm's EXP3 credits its chosen member with the round's reward.
    """

    def __init__(self, n_arms: int, n_features: int, hidden_sizes: list[int], learning_rates: list[float], gamma: float,
                 gamma_model: float, reward_clip: float, rng: np.random.Generator):
        from src.models.bandits.exp3 import Exp3
        self.rng, self.K, self.gamma, self.reward_clip = rng, n_arms, gamma, reward_clip
        self.members = build_committee(n_arms, n_features, hidden_sizes, learning_rates, gamma, rng)
        self.exp3s = [Exp3(len(self.members), gamma_model, rng) for _ in range(n_arms)]

    def select(self, x: np.ndarray) -> int:
        self._chosen = [e.draw() for e in self.exp3s]
        scores = np.array([self.members[self._chosen[k]].networks[k].predict(x) for k in range(self.K)])
        p = np.full(self.K, self.gamma / self.K)
        p[_argmax(scores, self.rng)] += 1 - self.gamma
        arm = int(self.rng.choice(self.K, p=p))
        self._p = p[arm]
        return arm

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        target = to_unit_reward(reward, self.reward_clip)
        for m in self.members:
            m.train(arm, x, target, 1.0 / self._p)
        for k, e in enumerate(self.exp3s):
            e.update(self._chosen[k], target)
