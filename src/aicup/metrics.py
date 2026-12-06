"""Official score functions and rank decoding."""
import math

import numpy as np

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def score_rank(sub, ans):
    m = ans.merge(sub, on='question_id', how='left')
    assert m.pred_rank.notna().all(), 'missing predictions'
    d = (m['rank'].map(LEVELS.index) - m.pred_rank.map(LEVELS.index)).abs()
    return ((d == 0) * 1.0 + (d == 1) * math.exp(-1)).mean(), (d == 0).mean()


def score_player(sub, ans):
    m = ans.merge(sub, on='question_id', how='left')
    cols = [f'top_{i}' for i in range(1, 6)]
    assert m[cols].notna().all().all(), 'missing predictions'
    assert (m[cols].nunique(axis=1) == 5).all(), 'top-5 must be distinct'
    s = 0.0
    for r, c in enumerate(cols):
        s += ((m[c] == m.player_id) * math.exp(-r)).sum()
    return s / len(m), (m.top_1 == m.player_id).mean()


def expected_score_decode(p: np.ndarray) -> np.ndarray:
    """Class probabilities (n, K) -> the class r maximising sum_k p_k * s(|r-k|),
    where s(0)=1, s(1)=e^-1 and s(d>=2)=0 (the official per-prediction score)."""
    K = p.shape[1]
    d = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :])
    s = np.where(d == 0, 1.0, np.where(d == 1, math.exp(-1), 0.0))
    return (p @ s).argmax(axis=1)


def score_matrix(K: int) -> np.ndarray:
    """(K, K) official per-prediction score s(|r-k|): 1 on the diagonal, e^-1 next to it, 0 elsewhere."""
    d = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :])
    return np.where(d == 0, 1.0, np.where(d == 1, math.exp(-1), 0.0))


def default_quota(n: int, K: int = len(LEVELS)) -> np.ndarray:
    """Equal split of n queries over K levels; the n % K leftover queries go one each to levels spread evenly
    over the scale (level floor((j + 0.5) * K / r) for j < r)."""
    q = np.full(K, n // K, dtype=np.int64)
    r = n % K
    if r:
        q[np.floor((np.arange(r) + 0.5) * K / r).astype(int)] += 1
    return q


def quota_decode(p: np.ndarray, quota=None) -> np.ndarray:
    """Class probabilities (n, K) -> labels maximising the total expected official score sum_i (P_i S)[y_i]
    subject to level k getting exactly quota[k] queries (default: default_quota(n, K)). Exact: a linear
    assignment of the n queries to n slots, level k repeated quota[k] times (scipy linear_sum_assignment)."""
    from scipy.optimize import linear_sum_assignment
    p = np.asarray(p, float)
    n, K = p.shape
    q = default_quota(n, K) if quota is None else np.asarray(quota)
    if q.shape != (K,) or (q < 0).any() or q.sum() != n or not np.all(q == np.round(q)):
        raise ValueError(f'quota must be {K} non-negative integers summing to n={n}, got {list(q)}')
    slots = np.repeat(np.arange(K), q.astype(int))
    E = p @ score_matrix(K)
    rows, cols = linear_sum_assignment(E[:, slots], maximize=True)
    lab = np.empty(n, dtype=np.int64)
    lab[rows] = slots[cols]
    return lab


def em_priors(p: np.ndarray, train_prior=None, n_iter: int = 1000, tol: float = 1e-8):
    """Prior-shift EM (Saerens, Latinne & Decaestecker 2002): class priors of the pool whose posteriors `p` came
    from a model trained under `train_prior` (default uniform: the heads use rank-balanced weights).
    Returns (prior (K,), adjusted posteriors (n, K)); decode the latter with expected_score_decode."""
    p = np.asarray(p, float)
    K = p.shape[1]
    t = np.full(K, 1.0 / K) if train_prior is None else np.asarray(train_prior, float)
    pi = t.copy()
    for _ in range(n_iter):
        q = p * (pi / t)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    q = p * (pi / t)
    return pi, q / q.sum(1, keepdims=True)
