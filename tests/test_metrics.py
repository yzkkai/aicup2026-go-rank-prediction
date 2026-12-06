import numpy as np
import pandas as pd

from aicup.metrics import LEVELS, expected_score_decode, score_rank


def test_expected_score_prefers_middle_over_argmax():
    p = np.zeros((1, 10)); p[0, 3] = 0.4; p[0, 4] = 0.3; p[0, 5] = 0.3
    assert expected_score_decode(p)[0] == 4


def test_expected_score_one_hot_is_argmax():
    p = np.eye(10)
    assert list(expected_score_decode(p)) == list(range(10))


def test_score_rank_adjacent_gets_e_inv():
    ans = pd.DataFrame({'question_id': ['a', 'b'], 'rank': [LEVELS[0], LEVELS[3]]})
    sub = pd.DataFrame({'question_id': ['a', 'b'], 'pred_rank': [LEVELS[0], LEVELS[4]]})
    s, acc = score_rank(sub, ans)
    assert abs(s - (1 + np.exp(-1)) / 2) < 1e-9 and acc == 0.5


# ---------- quota decoding ----------
import itertools  # noqa: E402

from aicup.metrics import default_quota, em_priors, quota_decode, score_matrix  # noqa: E402


def _total(p, lab):
    return float((p @ score_matrix(p.shape[1]))[np.arange(len(lab)), lab].sum())


def test_default_quota_equal_split_and_remainder_spread():
    assert list(default_quota(400)) == [40] * 10
    q = default_quota(403)
    assert q.sum() == 403 and set(q.tolist()) == {40, 41} and (q == 41).sum() == 3
    assert list(np.flatnonzero(default_quota(12, 3) == 4)) == [0, 1, 2]
    q = default_quota(7, 10)
    assert q.sum() == 7 and q.max() == 1


def test_quota_decode_matches_brute_force():
    rng = np.random.default_rng(0)
    for trial in range(30):
        n, K = 6, 3
        p = rng.dirichlet(np.ones(K) * 0.7, size=n)
        quota = rng.multinomial(n, np.ones(K) / K) if trial % 2 else None
        lab = quota_decode(p, quota)
        want = default_quota(n, K) if quota is None else quota
        assert list(np.bincount(lab, minlength=K)) == list(want)
        best = max(_total(p, np.array(c)) for c in itertools.product(range(K), repeat=n)
                   if list(np.bincount(c, minlength=K)) == list(want))
        assert abs(_total(p, lab) - best) < 1e-9


def test_quota_decode_meets_default_quota():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(10), size=400)
    p[:, 0] += 3; p /= p.sum(1, keepdims=True)          # skewed toward class 0: quota must still hold
    assert list(np.bincount(quota_decode(p), minlength=10)) == [40] * 10


def test_quota_at_argmax_counts_reduces_to_expected_score_decode():
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(10) * 0.5, size=300)
    e = expected_score_decode(p)
    assert list(quota_decode(p, np.bincount(e, minlength=10))) == list(e)


def test_quota_decode_rejects_bad_quota():
    p = np.full((5, 10), 0.1)
    for bad in ([1] * 10, [5] + [0] * 8, [6, -1] + [0] * 8):
        try:
            quota_decode(p, bad)
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad}')


def test_em_priors_recovers_shift_and_is_identity_on_balanced_calibrated():
    rng = np.random.default_rng(3)
    K, n = 10, 20000
    # calibrated posteriors under a uniform train prior: y ~ uniform, likelihood rows from a fixed confusion
    L = np.exp(-0.5 * (np.arange(K)[:, None] - np.arange(K)[None]) ** 2)
    L /= L.sum(1, keepdims=True)                       # P(x | y), x discrete with K values
    post = L / L.sum(0, keepdims=True)                 # P(y | x) under uniform prior: column-normalised
    true_pi = rng.dirichlet(np.ones(K) * 3)
    y = rng.choice(K, n, p=true_pi)
    x = np.array([rng.choice(K, p=L[c]) for c in y])
    P = post[:, x].T
    pi, Q = em_priors(P)
    assert np.abs(pi - true_pi).max() < 0.03 and np.allclose(Q.sum(1), 1)
    yb = np.repeat(np.arange(K), n // K)
    xb = np.array([rng.choice(K, p=L[c]) for c in yb])
    pib, _ = em_priors(post[:, xb].T)
    assert np.abs(pib - 0.1).max() < 0.05          # MLE noise with overlapping classes
