import numpy as np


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
