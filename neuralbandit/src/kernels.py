"""
Numba kernels: each plays one algorithm over the whole stream and returns the 0/1 reward of every round.

Shared stream arguments:
    X: (n_rows, nnz) int32 active binary inputs per row (see data.py)
    y: (n_rows,) int8 class
    perm: (n_rows,) shuffled row order; round t plays row perm[(start + t) % n_rows]
    drift_period: labels rotate by one class every drift_period rounds (0 = stationary)
    K: number of arms (classes); seed: numba RNG seed

Contexts are binary, so x . w is the sum of w over the active inputs and gradient steps touch only those inputs.
"""
import numpy as np
from numba import njit


@njit(cache=True, inline='always')
def _row_label(X, y, perm, start, t, drift_period, K):
    row = perm[(start + t) % perm.shape[0]]
    shift = t // drift_period if drift_period > 0 else 0
    return X[row], (y[row] + shift) % K


@njit(cache=True, inline='always')
def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + np.exp(-z))
    e = np.exp(z)
    return e / (1.0 + e)


@njit(cache=True)
def _argmax_random_ties(v):
    best, n_best, arg = -np.inf, 0, 0
    for i in range(v.shape[0]):
        if v[i] > best:
            best, n_best, arg = v[i], 1, i
        elif v[i] == best:
            n_best += 1
            if np.random.random() * n_best < 1.0:      # reservoir sampling over tied maxima
                arg = i
    return arg


@njit(cache=True)
def _sample(p):
    u, c = np.random.random(), 0.0
    for i in range(p.shape[0]):
        c += p[i]
        if u < c:
            return i
    return p.shape[0] - 1


@njit(cache=True)
def _gamma_greedy(greedy, gamma, K):
    """Draw from P(k) = (1 - gamma) 1[k = greedy] + gamma / K."""
    if np.random.random() < gamma:
        return np.random.randint(K)
    return greedy


@njit(cache=True)
def _exp3_probs(logw, gamma_model, out):
    M = logw.shape[0]
    mx = logw.max()
    s = 0.0
    for m in range(M):
        out[m] = np.exp(logw[m] - mx)
        s += out[m]
    for m in range(M):
        out[m] = (1.0 - gamma_model) * out[m] / s + gamma_model / M


# ---------------- baselines ----------------

@njit(cache=True)
def run_random(X, y, perm, start, T, drift_period, K, seed):
    np.random.seed(seed)
    rewards = np.zeros(T, np.int8)
    for t in range(T):
        _, label = _row_label(X, y, perm, start, t, drift_period, K)
        rewards[t] = np.random.randint(K) == label
    return rewards


@njit(cache=True)
def run_banditron(X, y, perm, start, T, drift_period, K, D, gamma, seed):
    """Banditron (Kakade, Shalev-Shwartz & Tewari, 2008)."""
    np.random.seed(seed)
    W = np.zeros((K, D))
    scores = np.zeros(K)
    rewards = np.zeros(T, np.int8)
    for t in range(T):
        idx, label = _row_label(X, y, perm, start, t, drift_period, K)
        for k in range(K):
            s = 0.0
            for j in idx:
                s += W[k, j]
            scores[k] = s
        y_hat = _argmax_random_ties(scores)
        arm = _gamma_greedy(y_hat, gamma, K)
        p = (1.0 - gamma) * (arm == y_hat) + gamma / K
        r = arm == label
        rewards[t] = r
        if r:
            for j in idx:
                W[arm, j] += 1.0 / p
        for j in idx:
            W[y_hat, j] -= 1.0
    return rewards


@njit(cache=True)
def run_linear(X, y, perm, start, T, drift_period, K, D, ridge, alpha, thompson, seed):
    """
    Disjoint LinUCB (Li et al., 2010; thompson=False, alpha = width) or linear Thompson sampling / CTS (Agrawal & Goyal,
    2013; thompson=True, alpha = v). Arms are scored independently, so CTS samples each arm's score x.mu_k directly from
    its marginal N(x.mu_hat_k, v^2 x^T B_k^-1 x), which is exactly equivalent to sampling mu_k and is O(nnz^2).
    """
    np.random.seed(seed)
    A_inv = np.zeros((K, D, D))
    for k in range(K):
        for i in range(D):
            A_inv[k, i, i] = 1.0 / ridge
    b = np.zeros((K, D))
    theta = np.zeros((K, D))
    scores = np.zeros(K)
    u = np.zeros(D)
    rewards = np.zeros(T, np.int8)
    for t in range(T):
        idx, label = _row_label(X, y, perm, start, t, drift_period, K)
        for k in range(K):
            mean, var = 0.0, 0.0
            for i in idx:
                mean += theta[k, i]
                for j in idx:
                    var += A_inv[k, i, j]
            width = np.sqrt(max(var, 0.0))
            scores[k] = mean + alpha * width * (np.random.standard_normal() if thompson else 1.0)
        arm = _argmax_random_ties(scores)
        r = arm == label
        rewards[t] = r
        # Sherman-Morrison on the played arm: A_inv -= (A_inv x)(A_inv x)^T / (1 + x^T A_inv x)
        Ak = A_inv[arm]
        for i in range(D):
            s = 0.0
            for j in idx:
                s += Ak[i, j]
            u[i] = s
        denom = 1.0
        for j in idx:
            denom += u[j]
        for i in range(D):
            ui = u[i] / denom
            for j in range(D):
                Ak[i, j] -= ui * u[j]
        if r:
            for j in idx:
                b[arm, j] += 1.0
        for i in range(D):
            s = 0.0
            for j in range(D):
                s += Ak[i, j] * b[arm, j]
            theta[arm, i] = s
    return rewards


# ---------------- NeuralBandit ----------------
# Committee of M members (one per (hidden size, learning rate)); each member has K one-hidden-layer sigmoid MLPs without
# biases (paper, section 3), stored padded: W1 (M, K, H_max, D), w2 (M, K, H_max), member m uses the first hs[m] units.

@njit(cache=True)
def _forward(W1, w2, m, k, H, idx, hid):
    s = 0.0
    for h in range(H):
        z = 0.0
        for j in idx:
            z += W1[m, k, h, j]
        a = _sigmoid(z)
        hid[h] = a
        s += w2[m, k, h] * a
    return _sigmoid(s)


@njit(cache=True)
def _backward(W1, w2, m, k, H, idx, hid, out, target, step):
    """One SGD step of size `step` on 0.5 (out - target)^2 (step = learning rate x importance weight, paper eq. 1)."""
    d_out = (out - target) * out * (1.0 - out)
    for h in range(H):
        a = hid[h]
        d_h = d_out * w2[m, k, h] * a * (1.0 - a)
        w2[m, k, h] -= step * d_out * a
        for j in idx:
            W1[m, k, h, j] -= step * d_h


@njit(cache=True)
def run_neural_bandit2(X, y, perm, start, T, drift_period, K, W1, w2, hs, lrs, gamma, gamma_model, iw_marginal, seed):
    """
    NeuralBandit2 (paper, Algorithm 2): EXP3 picks the committee member that acts; every member's network for the played
    arm is updated with eq. (1). M = 1 gives NeuralBandit1 (Algorithm 1).

    iw_marginal: importance weight 1/P(arm) with P the probability the arm was actually played (mixture over members);
    False uses each member's own gamma-greedy probability.
    """
    np.random.seed(seed)
    M, H_max = hs.shape[0], W1.shape[2]
    logw = np.zeros(M)
    pm = np.zeros(M)
    hid = np.zeros((M, K, H_max))
    out = np.zeros((M, K))
    greedy = np.zeros(M, np.int64)
    rewards = np.zeros(T, np.int8)
    for t in range(T):
        idx, label = _row_label(X, y, perm, start, t, drift_period, K)
        for m in range(M):
            for k in range(K):
                out[m, k] = _forward(W1, w2, m, k, hs[m], idx, hid[m, k])
            greedy[m] = _argmax_random_ties(out[m])
        _exp3_probs(logw, gamma_model, pm)
        chosen = _sample(pm)
        arm = _gamma_greedy(greedy[chosen], gamma, K)
        r = 1.0 if arm == label else 0.0
        rewards[t] = r
        p_marg = 0.0
        for m in range(M):
            p_marg += pm[m] * ((1.0 - gamma) * (greedy[m] == arm) + gamma / K)
        for m in range(M):
            p = p_marg if iw_marginal else (1.0 - gamma) * (greedy[m] == arm) + gamma / K
            _backward(W1, w2, m, arm, hs[m], idx, hid[m, arm], out[m, arm], r, lrs[m] / p)
        logw[chosen] += gamma_model * r / (pm[chosen] * M)      # EXP3, eq. (3)
    return rewards


@njit(cache=True)
def run_neural_bandit3(X, y, perm, start, T, drift_period, K, W1, w2, hs, lrs, gamma, gamma_model, update_all, seed):
    """
    NeuralBandit3 (paper, Algorithm 3): one EXP3 per arm picks which member scores that arm; gamma-greedy on the scores;
    every member's network for the played arm is updated with eq. (1).

    update_all: every arm's EXP3 credits its chosen member with the round's reward (Algorithm 3, "update of each EXP3");
    False updates only the played arm's EXP3.
    """
    np.random.seed(seed)
    M, H_max = hs.shape[0], W1.shape[2]
    logw = np.zeros((K, M))
    pmk = np.zeros((K, M))
    chosen = np.zeros(K, np.int64)
    scores = np.zeros(K)
    hid = np.zeros(H_max)
    rewards = np.zeros(T, np.int8)
    for t in range(T):
        idx, label = _row_label(X, y, perm, start, t, drift_period, K)
        for k in range(K):
            _exp3_probs(logw[k], gamma_model, pmk[k])
            chosen[k] = _sample(pmk[k])
            scores[k] = _forward(W1, w2, chosen[k], k, hs[chosen[k]], idx, hid)
        greedy = _argmax_random_ties(scores)
        arm = _gamma_greedy(greedy, gamma, K)
        p = (1.0 - gamma) * (arm == greedy) + gamma / K
        r = 1.0 if arm == label else 0.0
        rewards[t] = r
        for m in range(M):
            out = _forward(W1, w2, m, arm, hs[m], idx, hid)
            _backward(W1, w2, m, arm, hs[m], idx, hid, out, r, lrs[m] / p)
        for k in range(K):
            if update_all or k == arm:
                logw[k, chosen[k]] += gamma_model * r / (pmk[k, chosen[k]] * M)
    return rewards


# ---------------- extension: Committee-EXP4 ----------------

@njit(cache=True)
def run_committee(X, y, perm, start, T, drift_period, K, W1, w2, hs, lrs, gamma, gamma_model, selector_exp4, eta,
                  fixed_share, iw_mode, iw_cap, bootstrap, nu, lam, seed):
    """
    Generalized NeuralBandit2 committee. Every option off (selector_exp4=False, fixed_share=0, iw_mode=0, bootstrap=False)
    is NeuralBandit2 with marginal importance weights.

    selector_exp4: EXP4 (Auer et al., 2002) over members instead of EXP3. Each member's advice is its gamma-greedy arm
        distribution xi_m; the arm is drawn from (1 - gamma_model) sum_m q_m xi_m + gamma_model / K, and EVERY member is
        credited with the unbiased gain estimate xi_m(arm) r / P(arm) (EXP3 credits only the member that acted).
        eta: EXP4 learning rate on log-weights.
    fixed_share: after each update q <- (1 - fixed_share) q + fixed_share / M (Herbster & Warmuth, 1998), so weights never
        collapse and the selector can re-track after a drift.
    iw_mode: network update size lr * w with w = 0: 1/P(arm) (paper eq. 1); 1: min(1/P(arm), iw_cap); 2: 1 (no
        importance weighting - plain regression of the played arm's reward).
    bootstrap: each member's update is multiplied by an independent Poisson(1) count (online bagging, Oza & Russell 2001),
        so members see different resamples of the stream and disagree where data is scarce.
    nu: if > 0, each member's greedy arm maximizes the NeuralUCB score N(x) + nu * sigma(x) (diagonal approximation, as
        in run_neural_ucb, with Z initialized at lam) instead of N(x): the committee then selects among NeuralUCB learners.
    """
    np.random.seed(seed)
    M, H_max = hs.shape[0], W1.shape[2]
    logw = np.zeros(M)
    q = np.zeros(M)
    hid = np.zeros((M, K, H_max))
    out = np.zeros((M, K))
    greedy = np.zeros(M, np.int64)
    rewards = np.zeros(T, np.int8)
    use_ucb = nu > 0.0
    Z1 = np.full(W1.shape if use_ucb else (1, 1, 1, 1), lam)
    Z2 = np.full(w2.shape if use_ucb else (1, 1, 1), lam)
    ucb = np.zeros(K)
    for t in range(T):
        idx, label = _row_label(X, y, perm, start, t, drift_period, K)
        for m in range(M):
            for k in range(K):
                out[m, k] = _forward(W1, w2, m, k, hs[m], idx, hid[m, k])
                if use_ucb:
                    o = out[m, k]
                    do = o * (1.0 - o)
                    var = 0.0
                    for h in range(hs[m]):
                        a = hid[m, k, h]
                        g2 = do * a
                        var += g2 * g2 / Z2[m, k, h]
                        g1 = do * w2[m, k, h] * a * (1.0 - a)
                        for j in idx:
                            var += g1 * g1 / Z1[m, k, h, j]
                    ucb[k] = o + nu * np.sqrt(var)
            greedy[m] = _argmax_random_ties(ucb if use_ucb else out[m])
        if selector_exp4:
            _exp3_probs(logw, 0.0, q)                       # q = softmax(logw)
            if np.random.random() < gamma_model:
                arm = np.random.randint(K)
            else:
                arm = _gamma_greedy(greedy[_sample(q)], gamma, K)
            p_mix = 0.0
            for m in range(M):
                p_mix += q[m] * ((1.0 - gamma) * (greedy[m] == arm) + gamma / K)
            p_arm = (1.0 - gamma_model) * p_mix + gamma_model / K
            chosen = -1
        else:
            _exp3_probs(logw, gamma_model, q)               # q = EXP3 member probabilities
            chosen = _sample(q)
            arm = _gamma_greedy(greedy[chosen], gamma, K)
            p_arm = 0.0
            for m in range(M):
                p_arm += q[m] * ((1.0 - gamma) * (greedy[m] == arm) + gamma / K)
        r = 1.0 if arm == label else 0.0
        rewards[t] = r

        w = 1.0 / p_arm
        if iw_mode == 1:
            w = min(w, iw_cap)
        elif iw_mode == 2:
            w = 1.0
        for m in range(M):
            if use_ucb:
                o = out[m, arm]
                do = o * (1.0 - o)
                for h in range(hs[m]):
                    a = hid[m, arm, h]
                    g2 = do * a
                    Z2[m, arm, h] += g2 * g2
                    g1 = do * w2[m, arm, h] * a * (1.0 - a)
                    for j in idx:
                        Z1[m, arm, h, j] += g1 * g1
            c = float(np.random.poisson(1.0)) if bootstrap else 1.0
            if c > 0.0:
                _backward(W1, w2, m, arm, hs[m], idx, hid[m, arm], out[m, arm], r, lrs[m] * w * c)

        if selector_exp4:
            for m in range(M):
                xi = (1.0 - gamma) * (greedy[m] == arm) + gamma / K
                logw[m] += eta * xi * r / p_arm
        else:
            logw[chosen] += gamma_model * r / (q[chosen] * M)
        if fixed_share > 0.0:
            _exp3_probs(logw, 0.0, q)
            for m in range(M):
                logw[m] = np.log((1.0 - fixed_share) * q[m] + fixed_share / M)
    return rewards


# ---------------- modern baseline: NeuralUCB / NeuralTS (diagonal) ----------------

@njit(cache=True)
def run_neural_ucb(X, y, perm, start, T, drift_period, K, W1, w2, lr, nu, lam, thompson, seed):
    """
    NeuralUCB (Zhou, Li & Gu, 2020; thompson=False) / NeuralTS (Zhang et al., 2021; thompson=True) with the usual
    diagonal approximation of the design matrix Z = lam I + sum g g^T, g = gradient of the played network's output.
    One network per arm (same sigmoid MLP as NeuralBandit, W1 (1, K, H, D)); score f_k(x) + nu * sigma_k(x) for UCB or a
    draw from N(f_k(x), nu^2 sigma_k(x)^2) for TS, with sigma^2 = sum_i g_i^2 / Z_i. Trained by SGD on the played arm's
    reward (no importance weighting).
    """
    np.random.seed(seed)
    H = W1.shape[2]
    Z1 = np.full(W1.shape, lam)
    Z2 = np.full(w2.shape, lam)
    hid = np.zeros((K, H))
    out = np.zeros(K)
    scores = np.zeros(K)
    rewards = np.zeros(T, np.int8)
    for t in range(T):
        idx, label = _row_label(X, y, perm, start, t, drift_period, K)
        for k in range(K):
            o = _forward(W1, w2, 0, k, H, idx, hid[k])
            out[k] = o
            do = o * (1.0 - o)
            var = 0.0
            for h in range(H):
                a = hid[k, h]
                g2 = do * a
                var += g2 * g2 / Z2[0, k, h]
                g1 = do * w2[0, k, h] * a * (1.0 - a)
                for j in idx:
                    var += g1 * g1 / Z1[0, k, h, j]
            sd = np.sqrt(var)
            scores[k] = o + nu * sd * (np.random.standard_normal() if thompson else 1.0)
        arm = _argmax_random_ties(scores)
        r = 1.0 if arm == label else 0.0
        rewards[t] = r
        o = out[arm]
        do = o * (1.0 - o)
        for h in range(H):
            a = hid[arm, h]
            g2 = do * a
            Z2[0, arm, h] += g2 * g2
            g1 = do * w2[0, arm, h] * a * (1.0 - a)
            for j in idx:
                Z1[0, arm, h, j] += g1 * g1
        _backward(W1, w2, 0, arm, H, idx, hid[arm], o, r, lr)
    return rewards
