import numpy as np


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


class Exp3Policy:
    """Context-free EXP3 over the arms (bandit feedback), with the select / update policy interface."""

    def __init__(self, n_arms: int, gamma: float, reward_clip: float, rng: np.random.Generator):
        self.exp3, self.reward_clip = Exp3(n_arms, gamma, rng), reward_clip

    def select(self, x: np.ndarray) -> int:
        return self.exp3.draw()

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.exp3.update(arm, to_unit_reward(reward, self.reward_clip))
