"""M1: calibrated likelihood-curve rank head (port of the Bayes spike's M1, docs/research/2026-11-08-bayes-spike.md).

Per game, the total log-likelihood of the sampled own / opp moves under each profile is rebuilt from A's
per-phase means (`game_sums`). Per query, the totals over its games are centred over the profiles (own and opp
separately) and given as sums and as per-move means (`query_curves`; a*sum + b*mean is a per-size temperature),
then a weighted multinomial logistic with a small L2 maps the curve to the 10 classes (`fit`, `M1Model`).
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

from . import extract
from .aggregate import N_CLASSES, _check_columns

LAM = 1e-3            # the spike's L2 on the standardised slopes (weights normalised to sum 1)
MAXITER = 500
SIDES = ('own', 'opp')
HD_NAMES = ('hd1_rate', 'hd1_signed', 'own_black')      # ruling V14 (scripts/spikes/hd/hd_signed.py), behind --m1-hd
END_NAMES = ('end_win', 'end_score', 'end_own_last', 'end_len', 'lost_own', 'lost_opp')   # aicup.endgame, --m1-end


def game_cols(profiles):
    """Per-game shard columns M1 reads: the per-phase means of every side and profile."""
    return [f'{s}_{ph}_mean_{p}' for s in SIDES for ph, _, _ in extract.PHASES for p in profiles]


def phase_counts(n_moves, own_black, step):
    """Sampled plies per (side, phase), as extract.extract_games samples them: plies 0, step, 2 step, ... below
    n_moves, Black on even plies (the games strictly alternate from Black: no passes in the data).
    Returns {(side, phase): (n,) int counts}."""
    n_moves = np.asarray(n_moves, np.int64)
    own_black = np.asarray(own_black, bool)
    plies = np.arange(0, int(n_moves.max(initial=0)), step)
    black = plies % 2 == 0
    out = {(s, ph): np.zeros(len(n_moves), np.int64) for s in SIDES for ph, _, _ in extract.PHASES}
    for start in range(0, len(n_moves), 20000):               # chunks bound the (games, plies) masks
        sl = slice(start, start + 20000)
        valid = plies[None] < n_moves[sl, None]
        own = black[None] == own_black[sl, None]
        for ph, lo, hi in extract.PHASES:
            inph = valid & ((plies >= lo) & (plies < hi))[None]
            out[('own', ph)][sl] = (inph & own).sum(1)
            out[('opp', ph)][sl] = (inph & ~own).sum(1)
    return out


def game_sums(rows, profiles, step):
    """Per game: own_sum_<p>, opp_sum_<p> (total log p of the sampled own / opp moves under profile p) and own_n,
    opp_n (their counts), rebuilt as sum over phases of mean x count. Needs n_moves, own_color and the mean columns;
    ValueError when a phase's mean is missing where the ply rule puts moves, or present where it puts none (rows
    from another step or a game whose colours do not alternate), or when n_plies disagrees with the rule."""
    extract.check_step(step)
    profiles = list(profiles)
    n_moves = rows['n_moves'].to_numpy(np.int64)
    if 'n_plies' in rows and (rows['n_plies'].to_numpy(np.int64) != -(-n_moves // step)).any():
        raise ValueError(f'n_plies disagrees with ply step {step} and n_moves')
    cnt = phase_counts(n_moves, rows['own_color'].to_numpy() == 'B', step)
    out = {}
    for s in SIDES:
        tot = np.zeros((len(rows), len(profiles)))
        n = np.zeros(len(rows), np.int64)
        for ph, _, _ in extract.PHASES:
            c = cnt[(s, ph)]
            M = rows[[f'{s}_{ph}_mean_{p}' for p in profiles]].to_numpy(float)
            miss = np.isnan(M)
            if (miss & (c > 0)[:, None]).any() or (~miss & (c == 0)[:, None]).any():
                raise ValueError(f'{s} {ph}: per-phase means do not match the ply rule (step {step}, Black on even plies)')
            tot += np.where(c[:, None] > 0, M * c[:, None], 0.0)
            n += c
        for j, p in enumerate(profiles):
            out[f'{s}_sum_{p}'] = tot[:, j]
        out[f'{s}_n'] = n
    return pd.DataFrame(out, index=rows.index)


def query_index(game_keys, keys):
    """Positions in `keys` (the per-game rows' game_key, in row order) of each query's games."""
    at = pd.Index(keys)
    flat = at.get_indexer([k for ks in game_keys for k in ks])
    if (flat < 0).any():
        raise ValueError('a query game is not among the rows')
    lens = np.array([len(ks) for ks in game_keys])
    return np.split(flat, np.cumsum(lens)[:-1]) if len(lens) else []


def _profiles_of(sums):
    return [c[len('own_sum_'):] for c in sums.columns if c.startswith('own_sum_')]


def feature_names(profiles):
    return [f'{s}_{k}_{p}' for s in SIDES for k in ('csum', 'cmean') for p in profiles]


def query_curves(sums, game_index):
    """Per query (game_index[i]: positions in `sums` of its games): for own and opp, the total log-likelihood
    curve over profiles centred over the profiles, as the sum (`<side>_csum_<p>`) and per move (`<side>_cmean_<p>`)."""
    profiles = _profiles_of(sums)
    S = {s: sums[[f'{s}_sum_{p}' for p in profiles]].to_numpy(float) for s in SIDES}
    N = {s: sums[f'{s}_n'].to_numpy(float) for s in SIDES}
    q = len(game_index)
    tot = {s: np.zeros((q, len(profiles))) for s in SIDES}
    n = {s: np.zeros(q) for s in SIDES}
    lens = np.array([len(ix) for ix in game_index])
    for k in np.unique(lens):
        qi = np.flatnonzero(lens == k)
        idx = np.stack([np.asarray(game_index[i], np.int64) for i in qi]).reshape(len(qi), k)
        for s in SIDES:
            tot[s][qi] = S[s][idx].sum(1)
            n[s][qi] = N[s][idx].sum(1)
    parts = []
    for s in SIDES:
        c = tot[s] - tot[s].mean(1, keepdims=True)
        parts += [c, c / np.maximum(n[s], 1)[:, None]]
    return pd.DataFrame(np.concatenate(parts, 1).reshape(q, 4 * len(profiles)), columns=feature_names(profiles))


def query_hd(hd, own_color, game_index):
    """Per query (game_index[i]: positions of its games in the per-game arrays `hd`, `own_color`): hd1_rate (share
    of its games with hd == 1, as aggregate computes it), hd1_signed (hd1_rate times +1 for an own colour of Black,
    -1 for White) and own_black (1.0 Black, 0.0 White). Per-game means, so the spike's definitions for the
    single-colour queries of training and test."""
    h = (np.asarray(hd) == 1).astype(float)
    b = (np.asarray(own_color) == 'B').astype(float)
    per_game = np.stack([h, h * (2 * b - 1), b], 1)
    lens = np.array([len(ix) for ix in game_index], np.int64)
    out = np.zeros((len(game_index), 3))
    for k in np.unique(lens):                                  # queries of one length in one gather
        qi = np.flatnonzero(lens == k)
        idx = np.stack([np.asarray(game_index[i], np.int64) for i in qi]).reshape(len(qi), k)
        out[qi] = per_game[idx].mean(1)
    return pd.DataFrame(out, columns=list(HD_NAMES))


def query_end(E, game_index):
    """Per query (game_index[i]: positions of its games in E, (n_games, k) per-game end columns in
    endgame.COLUMNS order) -> (q, k) means over its games, NaN skipped (NaN where all are NaN)."""
    E = np.asarray(E, np.float64)
    out = np.full((len(game_index), E.shape[1]), np.nan)
    lens = np.array([len(ix) for ix in game_index], np.int64)
    for k in np.unique(lens):
        qi = np.flatnonzero(lens == k)
        idx = np.stack([np.asarray(game_index[i], np.int64) for i in qi]).reshape(len(qi), k)
        v = E[idx]
        n = (~np.isnan(v)).sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[qi] = np.where(n > 0, np.nansum(v, 1) / n, np.nan)
    return out


def _nan0(z):
    """NaN -> 0 (the training mean after standardising); inf is left alone."""
    return np.where(np.isnan(z), 0.0, z)


class M1Model:
    """Weighted multinomial logistic on standardised M1 features (the spike's `Logit`)."""

    def __init__(self, names, mu, sd, B, lam, train_folds):
        self.names, self.mu, self.sd, self.B, self.lam = list(names), mu, sd, B, lam
        self.train_folds = tuple(train_folds)

    def predict_proba(self, X):
        _check_columns(self.names, X)
        Z = X.to_numpy(float)
        D = np.concatenate([_nan0((Z - self.mu) / self.sd), np.ones((len(Z), 1))], 1)   # NaN -> training mean
        return np.exp(log_softmax(D @ self.B, axis=1))


def fit(X, y, folds, weights, exclude_folds=(), lam=LAM, log=None):
    """Fit on rows whose fold is not in `exclude_folds`: standardise (training mean / std; a NaN becomes the mean), then minimise the
    weighted (weights normalised to sum 1) multinomial log-loss + lam * |slopes|^2 by L-BFGS from zero.
    `log` (optional) gets the iteration count and the optimiser's message; a fit that did not converge warns."""
    folds = np.asarray(folds)
    keep = ~np.isin(folds, list(exclude_folds))
    Z = X.to_numpy(float)[keep]
    y, w = np.asarray(y)[keep], np.asarray(weights, float)[keep]
    if np.isnan(Z).any():
        mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-9
    else:                                                               # bit-identical to heads fitted before NaN support
        mu, sd = Z.mean(0), Z.std(0) + 1e-9
    D = np.concatenate([_nan0((Z - mu) / sd), np.ones((len(Z), 1))], 1)   # NaN -> the training mean
    Y = np.eye(N_CLASSES)[y]
    w = w / w.sum()
    f = D.shape[1]

    def obj(b):
        B = b.reshape(f, N_CLASSES)
        lp = log_softmax(D @ B, axis=1)
        loss = -(w * (Y * lp).sum(1)).sum() + lam * (B[:-1] ** 2).sum()
        g = D.T @ (w[:, None] * (np.exp(lp) - Y))
        g[:-1] += 2 * lam * B[:-1]
        return loss, g.ravel()
    r = minimize(obj, np.zeros(f * N_CLASSES), jac=True, method='L-BFGS-B', options={'maxiter': MAXITER})
    if log:
        log(f'm1 fit (held out {tuple(exclude_folds)}): {r.nit} iterations, {r.message}')
    if not r.success:
        warnings.warn(f'm1 fit did not converge after {r.nit} iterations: {r.message}')
    model = M1Model(X.columns, mu, sd, r.x.reshape(f, N_CLASSES), lam, sorted(set(folds[keep].tolist())))
    model.nit, model.converged, model.message = int(r.nit), bool(r.success), str(r.message)
    return model
