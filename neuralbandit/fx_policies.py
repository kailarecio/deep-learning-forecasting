"""
Bandit policies for the FX application, with a select(x) / update(arm, x, reward) interface:
- shared pieces: reward mapping, EXP3, the NeuralBandit committee of Allesiardo, Feraud & Bouneffouf (2014) and
  NeuralBandit2 itself, and the loop that plays a policy over the decision hours
- the Forest Cover policies adapted to dense FX contexts: CEXP4, Banditron, LinUCB / CTS, NeuralUCB / NeuralTS, NB3
"""
import numpy as np


# ---------- shared building blocks ----------

def to_unit_reward(reward: float | np.ndarray, reward_clip: float) -> float | np.ndarray:
    """Map a reward clipped to [-c, c] linearly onto [0, 1]."""
    return (reward + reward_clip) / (2 * reward_clip)


class Exp3:
    """EXP3 (Auer et al., 2002) over a finite set of experts, rewards in [0, 1]."""

    def __init__(self, n_experts: int, gamma: float, rng: np.random.Generator):
        self.gamma = gamma
        self.rng = rng
        self.w = np.ones(n_experts)

    def probs(self) -> np.ndarray:
        return (1 - self.gamma) * self.w / self.w.sum() + self.gamma / len(self.w)

    def draw(self) -> int:
        return int(self.rng.choice(len(self.w), p=self.probs()))

    def update(self, expert: int, reward: float) -> None:
        p = self.probs()[expert]
        self.w[expert] *= np.exp(self.gamma * reward / (p * len(self.w)))
        self.w /= self.w.max()      # rescale for numerical stability (probabilities unchanged)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function (large importance weights push |z| very high)."""
    return np.exp(-np.logaddexp(0.0, -z))


class ArmNetwork:
    """Single-hidden-layer sigmoid MLP (no biases) trained online on quadratic loss (paper, section 3)."""

    def __init__(self, n_features: int, hidden_size: int, lr: float, rng: np.random.Generator):
        self.lr = lr
        self.W1 = rng.uniform(-0.5, 0.5, (hidden_size, n_features))
        self.w2 = rng.uniform(-0.5, 0.5, hidden_size)

    def predict(self, x: np.ndarray) -> float:
        return float(sigmoid(self.w2 @ sigmoid(self.W1 @ x)))

    def sgd_step(self, x: np.ndarray, target: float, weight: float) -> None:
        """One importance-weighted backprop step on 0.5 * (output - target)^2 (paper eq. 1)."""
        h = sigmoid(self.W1 @ x)
        out = sigmoid(self.w2 @ h)
        delta_out = (out - target) * out * (1 - out)
        delta_hidden = delta_out * self.w2 * h * (1 - h)
        self.w2 -= self.lr * weight * delta_out * h
        self.W1 -= self.lr * weight * np.outer(delta_hidden, x)


class NeuralBandit1:
    """One reward network per arm + gamma-greedy arm probabilities (paper, Algorithm 1)."""

    def __init__(self, n_arms: int, n_features: int, hidden_size: int, lr: float, gamma: float, rng: np.random.Generator):
        self.n_arms = n_arms
        self.gamma = gamma
        self.networks = [ArmNetwork(n_features, hidden_size, lr, rng) for _ in range(n_arms)]

    def scores(self, x: np.ndarray) -> np.ndarray:
        return np.array([net.predict(x) for net in self.networks])

    def arm_probs(self, x: np.ndarray) -> np.ndarray:
        probs = np.full(self.n_arms, self.gamma / self.n_arms)
        probs[np.argmax(self.scores(x))] += 1 - self.gamma
        return probs

    def train(self, arm: int, x: np.ndarray, target: float, weight: float) -> None:
        self.networks[arm].sgd_step(x, target, weight)


def build_committee(n_arms: int, n_features: int, hidden_sizes: list[int], learning_rates: list[float],
                    gamma: float, rng: np.random.Generator) -> list[NeuralBandit1]:
    """One NeuralBandit1 per (hidden size, learning rate) pair."""
    return [NeuralBandit1(n_arms, n_features, hidden_size, lr, gamma, rng)
            for hidden_size in hidden_sizes for lr in learning_rates]


class NeuralBandit2:
    """
    Committee of NeuralBandit1 members; one global EXP3 picks the member that acts (paper, Algorithm 2).

    Args:
        n_arms, n_features: problem size
        hidden_sizes, learning_rates: committee = every (hidden size, learning rate) pair
        gamma: arm exploration rate of each member
        gamma_model: EXP3 exploration over members
        reward_clip: rewards arrive clipped to [-c, c] and are mapped to [0, 1]
        rng: random generator
    """

    def __init__(self, n_arms: int, n_features: int, hidden_sizes: list[int], learning_rates: list[float],
                 gamma: float, gamma_model: float, reward_clip: float, rng: np.random.Generator):
        self.rng = rng
        self.n_arms = n_arms
        self.reward_clip = reward_clip
        self.members = build_committee(n_arms, n_features, hidden_sizes, learning_rates, gamma, rng)
        self.exp3 = Exp3(len(self.members), gamma_model, rng)
        self._last: tuple[int, float] | None = None

    def select(self, x: np.ndarray) -> int:
        member = self.exp3.draw()
        member_probs = np.array([m.arm_probs(x) for m in self.members])     # (M, K)
        arm = int(self.rng.choice(self.n_arms, p=member_probs[member]))
        p_arm = self.exp3.probs() @ member_probs[:, arm]    # marginal probability of the played arm
        self._last = (member, p_arm)
        return arm

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        """Bandit feedback: every member's network for the played arm learns, importance-weighted by 1/p."""
        member, p_arm = self._last
        target = to_unit_reward(reward, self.reward_clip)
        for m in self.members:
            m.train(arm, x, target, 1.0 / p_arm)
        self.exp3.update(member, target)


def play_bandit(policy, context: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    """
    Play a policy over all decisions with bandit feedback: after each decision only the chosen arm's reward is revealed.

    Args:
        policy: object with select(x) and update(arm, x, reward)
        context: decisions x features
        rewards: decisions x arms

    Returns:
        Chosen arm index per decision.
    """
    arms = np.empty(len(rewards), dtype=int)
    for t, x in enumerate(context):
        arm = policy.select(x)
        arms[t] = arm
        policy.update(arm, x, float(rewards[t, arm]))
    return arms


# ---------- Forest Cover policies on FX contexts ----------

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
