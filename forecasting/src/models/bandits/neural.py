"""NeuralBandit committee: Allesiardo, Feraud & Bouneffouf (2014), A Neural Networks Committee for the Contextual Bandit Problem."""
import numpy as np

from src.models.bandits.exp3 import Exp3, to_unit_reward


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


class NeuralBandit3:
    """Committee with one EXP3 per arm choosing which member scores that arm (paper, Algorithm 3). Same args as NeuralBandit2."""

    def __init__(self, n_arms: int, n_features: int, hidden_sizes: list[int], learning_rates: list[float],
                 gamma: float, gamma_model: float, reward_clip: float, rng: np.random.Generator):
        self.rng = rng
        self.n_arms = n_arms
        self.gamma = gamma
        self.reward_clip = reward_clip
        self.members = build_committee(n_arms, n_features, hidden_sizes, learning_rates, gamma, rng)
        self.exp3s = [Exp3(len(self.members), gamma_model, rng) for _ in range(n_arms)]
        self._last: tuple[int, float] | None = None

    def select(self, x: np.ndarray) -> int:
        chosen = [e.draw() for e in self.exp3s]
        scores = np.array([self.members[chosen[k]].networks[k].predict(x) for k in range(self.n_arms)])
        probs = np.full(self.n_arms, self.gamma / self.n_arms)
        probs[np.argmax(scores)] += 1 - self.gamma
        arm = int(self.rng.choice(self.n_arms, p=probs))
        self._last = (chosen[arm], probs[arm])
        return arm

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        member, p_arm = self._last
        target = to_unit_reward(reward, self.reward_clip)
        for m in self.members:
            m.train(arm, x, target, 1.0 / p_arm)
        self.exp3s[arm].update(member, target)     # only the played arm's EXP3 sees a reward
