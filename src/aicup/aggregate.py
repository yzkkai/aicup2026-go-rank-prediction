"""Query-level rank head: per-game HumanSL features -> per-query features -> 10-way rank probabilities.

Pipeline: `load_shards` (extract output) -> `pseudo_queries` (draw k same-player same-colour games,
summarise them with `query_features`' rules) -> `fit` (LightGBM) or `fit_ridge` (closed form, for the
small kill test) -> `Models.predict_proba`. `cross_val` scores a head with player-grouped folds.
The head predicts 9 cumulative targets P(rank > k); `cumulative_to_proba` sorts then differences them.
"""
import glob
import math
import os
import re
import warnings

import numpy as np
import pandas as pd

from .endgame import STATS as _END_STATS
from .metrics import LEVELS, expected_score_decode

N_CLASSES = len(LEVELS)
GAME_CAP = 20                  # games per player in the spec: a size-20 query is always the player's full set
QUERY_SIZES = (5, 10, 15, 20)
STATS = ('mean', 'std', 'q10', 'q50', 'q90')
QUANTILES = {'q10': 0.1, 'q50': 0.5, 'q90': 0.9}
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)  # times the training weight sum; fixed before seeing data, chosen by inner-fold score
_END = 'end(?:' + '|'.join(_END_STATS) + ')'
_GAME_COL = re.compile(r'^(own|opp)_p[012]_(mean|median|std|margin|q10logp|q25logp|q10gap|q25gap|blunder|hd|drift(?:mean|tmean|q10|blunder|gap|punish|ac1|xvalgap)|' + _END + r')_')
_STAT_PREFIX = re.compile(r'^(?:mean|std|q10|q50|q90)__')
_SINGLE = re.compile(r'^(own|opp)_p[012]_(?:mean|median|std|q10logp|q25logp|q10gap|q25gap|blunder|drift(?:mean|tmean|q10|blunder))_(.+)$')
_NO_PROFILE = re.compile(r'^(own|opp)_p[012]_(?:hd_val|drift(?:gap|punish|ac1|xvalgap)_val|' + _END + r'_val|mean_e(?:play|pool)\d+)$')   # B3 handicap, B1-lite embeddings: kept whatever the profiles
_MEAN_ONLY = re.compile(r'^own_p0_' + _END + r'_val$')   # end group (aicup.endgame): query mean only
_MARGIN = re.compile(r'^(own|opp)_p[012]_margin_(.+?)__(.+)$')


# ---------- loading and features ----------

def game_columns(df):
    """Sorted per-game feature columns of a shard frame (pass-through columns are excluded)."""
    return sorted(c for c in df.columns if _GAME_COL.match(c))


def load_shards(path):
    """All non-empty `shard-*.parquet` under `path`, concatenated. An all-bad shard has no feature
    columns and no rows and is skipped; ValueError if nothing usable is left."""
    parts = []
    for f in sorted(glob.glob(os.path.join(path, 'shard-*.parquet'))):
        df = pd.read_parquet(f)
        if len(df) and game_columns(df):
            parts.append(df)
    if not parts:
        raise ValueError(f'no feature rows in any shard under {path}')
    return pd.concat(parts, ignore_index=True)


def _stat_mask(cols):
    """Which of the 5 f + 2 computed query features are kept: every stat of a column, the mean only of a
    _MEAN_ONLY column, hd1_rate and log_n."""
    return np.array([s == 'mean' or not _MEAN_ONLY.match(c) for s in STATS for c in cols] + [True, True])


def _feature_names(cols):
    full = [f'{s}__{c}' for s in STATS for c in cols] + ['hd1_rate', 'log_n']
    return [n for n, k in zip(full, _stat_mask(cols)) if k]


def _batch_features(G, hd, cols=None):
    """G (q, k, f) game features with NaN, hd (q, k) bool -> (q, 5 f + 2) in `_feature_names` order (with `cols`,
    the f column names: only the features `_feature_names(cols)` keeps)."""
    q, k, f = G.shape
    valid = ~np.isnan(G)
    cnt = valid.sum(1)                                              # (q, f)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(cnt > 0, np.nansum(G, 1) / cnt, np.nan)
        dev = np.where(valid, G - mean[:, None, :], 0.0)
        std = np.where(cnt > 0, np.sqrt((dev ** 2).sum(1) / cnt), np.nan)
        srt = np.sort(G, axis=1)                                    # NaN sorts last
        out = [mean, std]
        for qq in QUANTILES.values():
            pos = np.maximum(qq * (cnt - 1), 0)
            lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
            a = np.take_along_axis(srt, lo[:, None, :], 1)[:, 0]
            b = np.take_along_axis(srt, hi[:, None, :], 1)[:, 0]
            out.append(a + (b - a) * (pos - lo))
    out.append(hd.mean(1, keepdims=True).astype(float))
    out.append(np.full((q, 1), math.log(k)))
    out = np.concatenate(out, axis=1)
    return out if cols is None else out[:, _stat_mask(cols)]


def query_features(G, hd, cols):
    """One query from any set of games: G (k, f) array in `cols` order, hd (k,) HD values.
    Returns (names, vector) with names sorted; test queries use exactly this code path."""
    names = _feature_names(cols)
    order = np.argsort(names)
    x = _batch_features(np.asarray(G, float)[None], (np.asarray(hd) == 1)[None], cols)[0]
    return [names[i] for i in order], x[order]


def query_matrix(Gs, hds, cols):
    """Many queries through `query_features`: Gs[i] (k_i, f) and hds[i] (k_i,) -> DataFrame of sorted
    query-feature columns, one row per query. Test and validation queries use this path."""
    names = None
    vecs = []
    for G, hd in zip(Gs, hds):
        names, x = query_features(G, hd, cols)
        vecs.append(x)
    if names is None:
        names = sorted(_feature_names(cols))
    return pd.DataFrame(np.array(vecs).reshape(len(vecs), len(names)), columns=names)


def pseudo_queries(rows, sizes=(5, 10, 15, 20), draws=20, rng=None, cols=None, return_games=False):
    """Draw `draws` queries per (player, size) from game rows (one shard-frame row per game).
    Each query takes `size` distinct games of one player and one colour (the colour is drawn among
    those with at least `size` games; a player with none is skipped at that size). At size >= GAME_CAP
    (20) the cap makes further draws identical, so there is one draw per eligible (player, colour).
    Returns (X, meta): X a DataFrame of sorted query-feature columns, meta with player_id, size, draw,
    y (rank index in LEVELS), own_color and fold when `rows` has it; both share a RangeIndex.
    return_games=True adds meta['game_keys'], the tuple of `game_key` of each query's games; X and the
    other meta columns do not change."""
    rng = rng if rng is not None else np.random.default_rng(0)
    cols = list(cols) if cols is not None else game_columns(rows)
    G = rows[cols].to_numpy(float)
    hd = (rows['hd'].to_numpy() == 1)
    keys = rows['game_key'].to_numpy() if return_games else None
    y_of = rows.groupby('player_id', sort=True)['rank'].first().map(LEVELS.index)
    fold_of = rows.groupby('player_id', sort=True)['fold'].first() if 'fold' in rows else None
    groups = {}
    for (pid, col), pos in rows.groupby(['player_id', 'own_color'], sort=True).indices.items():
        groups.setdefault(pid, []).append((col, pos))
    names = _feature_names(cols)
    order = np.argsort(names)
    X_parts, meta_parts = [], []
    for size in sizes:
        idx_parts, info = [], []
        for pid, gl in groups.items():
            elig = [(c, p) for c, p in gl if len(p) >= size]
            if not elig:
                continue
            if size >= GAME_CAP:
                pick = np.arange(len(elig))
            else:
                pick = rng.integers(len(elig), size=draws)
            nd = len(pick)
            idx = np.empty((nd, size), np.int64)
            colour = np.empty(nd, object)
            for gi, (c, pos) in enumerate(elig):
                d = np.flatnonzero(pick == gi)
                if len(d):
                    perm = np.argsort(rng.random((len(d), len(pos))), axis=1)[:, :size]
                    idx[d] = pos[perm]
                    colour[d] = c
            idx_parts.append(idx)
            info.append((pid, colour))
        if not idx_parts:
            continue
        idx = np.concatenate(idx_parts)
        step = max(1, int(3e6 // (size * max(len(cols), 1))))
        X_parts.append(np.concatenate([_batch_features(G[idx[i:i + step]], hd[idx[i:i + step]], cols)
                                       for i in range(0, len(idx), step)])[:, order])
        counts = [len(c) for _, c in info]
        pids = np.repeat([p for p, _ in info], counts)
        m = pd.DataFrame({'player_id': pids, 'size': size, 'draw': np.concatenate([np.arange(n) for n in counts]),
                          'own_color': np.concatenate([c for _, c in info])})
        m['y'] = y_of.loc[pids].to_numpy()
        if fold_of is not None:
            m['fold'] = fold_of.loc[pids].to_numpy()
        if keys is not None:
            m['game_keys'] = [tuple(r) for r in keys[idx]]
        meta_parts.append(m)
    if not X_parts:
        raise ValueError('no player has enough games for any query size')
    X = pd.DataFrame(np.concatenate(X_parts), columns=[names[i] for i in order])
    return X, pd.concat(meta_parts, ignore_index=True)


def query_weights(meta, mode='cell'):
    """mode 'player': each player has equal total weight, split over all its queries, then rank totals
    are balanced (sum = number of queries). mode 'cell' (default): weights that mirror the balanced score: every (rank, size) cell gets equal total weight, players
    weigh equally inside a cell, and a player's weight in a cell is split evenly over its queries in
    that cell (so the single size-20 draw carries a full cell share). Sum = number of queries.
    Without a `size` column all queries count as one size."""
    if mode == 'player':
        w = 1.0 / meta.groupby('player_id')['y'].transform('size').to_numpy()
        y = meta['y'].to_numpy()
        for r in np.unique(y):
            w[y == r] /= w[y == r].sum()
        return w * len(w) / w.sum()
    if mode != 'cell':
        raise ValueError(f'unknown weight mode {mode!r}')
    size = meta['size'].to_numpy() if 'size' in meta else np.zeros(len(meta), int)
    d = pd.DataFrame({'y': meta['y'].to_numpy(), 's': size, 'p': meta['player_id'].to_numpy()})
    n_q = d.groupby(['y', 's', 'p'])['y'].transform('size').to_numpy()
    n_p = d.groupby(['y', 's'])['p'].transform('nunique').to_numpy()
    w = 1.0 / (n_q * n_p)                           # every cell now sums to 1
    n_cells = len(d.groupby(['y', 's']))
    return w * len(w) / n_cells


def select_columns(columns, side=None, profiles=None):
    """Subset of query-feature names: only `side` ('own'/'opp') and/or only features that involve
    nothing but `profiles` (a margin needs both its profiles). hd1_rate and log_n always stay."""
    out = []
    for c in columns:
        base = _STAT_PREFIX.sub('', c)
        m1, m2, m0 = _SINGLE.match(base), _MARGIN.match(base), _NO_PROFILE.match(base)
        if m1 is None and m2 is None and m0 is None:
            out.append(c)
            continue
        m = m1 or m2 or m0
        if m0:
            if side is None or m[1] == side:
                out.append(c)
            continue
        if side is not None and m[1] != side:
            continue
        used = [m[2]] if m1 else [m[2], m[3]]
        if profiles is None or all(p in profiles for p in used):
            out.append(c)
    return out


# ---------- targets, probabilities, scoring ----------

def cumulative_targets(y):
    return (np.asarray(y)[:, None] > np.arange(N_CLASSES - 1)[None]).astype(float)


def cumulative_to_proba(c):
    """(n, 9) estimates of P(rank > k) -> (n, 10) probabilities: clip to [0, 1], sort so they never
    increase with k, then difference. Rows are non-negative and sum to 1."""
    c = -np.sort(-np.clip(np.asarray(c, float), 0.0, 1.0), axis=1)
    n = len(c)
    full = np.concatenate([np.ones((n, 1)), c, np.zeros((n, 1))], axis=1)
    return full[:, :-1] - full[:, 1:]


def per_query_score(p, y):
    d = np.abs(expected_score_decode(p) - np.asarray(y))
    return (d == 0) * 1.0 + (d == 1) * math.exp(-1)


def score_probs(p, y):
    return float(per_query_score(p, y).mean())


def _check_columns(names, X):
    if list(X.columns) != list(names):
        raise ValueError('feature columns differ from the ones the model was trained on '
                         f'({len(X.columns)} given, {len(names)} expected; order matters)')


# ---------- LightGBM head ----------

class Models:
    """Nine LightGBM boosters for P(rank > k); `train_folds` lists the folds they saw."""

    def __init__(self, boosters, names, train_folds):
        self.boosters, self.names, self.train_folds = boosters, list(names), tuple(train_folds)

    def predict_proba(self, X):
        _check_columns(self.names, X)
        v = X.to_numpy(float)
        return cumulative_to_proba(np.stack([b.predict(v) for b in self.boosters], axis=1))


def fit(X, y, folds, weights, rounds=300, exclude_folds=(), params=None):
    """Fit 9 cumulative binary LightGBM models on rows whose fold is not in `exclude_folds`, with a
    fixed number of `rounds` and no early stopping. `weights` per row (see `query_weights`). Threads: env
    AICUP_LGB_THREADS (default 8)."""
    import lightgbm as lgb
    keep = ~np.isin(np.asarray(folds), list(exclude_folds))
    v, y, w = X.to_numpy(float)[keep], np.asarray(y)[keep], np.asarray(weights, float)[keep]
    p = dict(objective='binary', learning_rate=0.05, num_leaves=15, min_child_samples=100,
             feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
             verbose=-1, seed=0, num_threads=int(os.environ.get('AICUP_LGB_THREADS', 8)))
    p.update(params or {})
    T = cumulative_targets(y)
    boosters = [lgb.train(p, lgb.Dataset(v, T[:, k], weight=w), num_boost_round=rounds)
                for k in range(N_CLASSES - 1)]
    return Models(boosters, X.columns, sorted(set(np.asarray(folds)[keep].tolist())))


# ---------- per-size wrapper ----------

def usable_counts(X):
    """Usable game count of each query row: round(exp(log_n)) (log_n is log of the usable games)."""
    return np.rint(np.exp(X['log_n'].to_numpy(float))).astype(int)


def _nearest(counts, keys):
    keys = np.asarray(sorted(keys))
    return keys[np.abs(np.asarray(counts)[:, None] - keys[None]).argmin(1)]      # ties go to the smaller size


class PerSizeModel:
    """One head per query size. predict_proba sends each row to the model of the size nearest to its
    usable game count (round(exp(log_n)); a 7-game row uses the size-5 model, a 13-game row size 15).
    Same `names`/`train_folds`/`predict_proba` interface as the heads, so it pickles through HEAD_FORMAT 1."""

    def __init__(self, models, names):
        self.models, self.names = dict(models), list(names)
        self.train_folds = tuple(sorted(set().union(*[set(m.train_folds) for m in self.models.values()])))

    def predict_proba(self, X):
        _check_columns(self.names, X)
        which = _nearest(usable_counts(X), self.models)
        P = np.zeros((len(X), N_CLASSES))
        for k, m in self.models.items():
            sel = which == k
            if sel.any():
                P[sel] = m.predict_proba(X[sel])
        return P


def fit_per_size(fit_fn):
    """Wrap a head's fit function (same signature as `fit`/`fit_ridge`) into one that fits a model per
    query size (training rows grouped by their usable count snapped to 5/10/15/20)."""
    def fit_all(X, y, folds, weights, exclude_folds=()):
        y, folds, weights = np.asarray(y), np.asarray(folds), np.asarray(weights, float)
        grp = _nearest(usable_counts(X), QUERY_SIZES)
        models = {int(k): fit_fn(X[grp == k], y[grp == k], folds[grp == k], weights[grp == k],
                                 exclude_folds=exclude_folds) for k in sorted(set(grp.tolist()))}
        return PerSizeModel(models, X.columns)
    return fit_all


# ---------- ridge head ----------

class RidgeModel:
    """Closed-form ridge on standardised features for the 9 cumulative targets. NaNs are replaced by
    the training-fold median kept here, so test data use the training value. A linear fit of nine
    step targets is a ramp with the same slope for every k (a flat distribution), so each output
    goes through its own Platt map sigmoid(a_k * raw_k + b_k), fitted on out-of-fold outputs inside
    the training rows; sorting and differencing follow."""

    def __init__(self, names, medians, mu, sd, beta, alpha, platt, train_folds):
        self.names, self.medians, self.mu, self.sd = list(names), medians, mu, sd
        self.beta, self.alpha, self.platt, self.train_folds = beta, alpha, platt, tuple(train_folds)

    def _design(self, X):
        v = X.to_numpy(float)
        v = np.where(np.isnan(v), self.medians[None], v)
        return np.concatenate([(v - self.mu) / self.sd, np.ones((len(v), 1))], axis=1)

    def predict_proba(self, X):
        _check_columns(self.names, X)
        return _squash(self._design(X) @ self.beta, self.platt)


def _squash(raw, platt):
    return cumulative_to_proba(1.0 / (1.0 + np.exp(-(raw * platt[0] + platt[1]))))


def _fit_platt(raw, T, w, iters=30, l2=1e-3):
    """Per-column weighted logistic fit of T on raw (slope a, intercept b) by damped Newton steps."""
    ab = np.zeros((2, raw.shape[1]))
    ab[0] = 1.0
    for j in range(raw.shape[1]):
        a, b = 1.0, 0.0
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(a * raw[:, j] + b)))
            r = w * (p - T[:, j])
            g = np.array([r @ raw[:, j] + l2 * a, r.sum()])
            h = w * p * (1 - p)
            H = np.array([[h @ raw[:, j] ** 2 + l2, h @ raw[:, j]], [h @ raw[:, j], h.sum()]]) + 1e-9 * np.eye(2)
            step = np.linalg.solve(H, g)
            n = np.abs(step).max()
            step *= min(1.0, 5.0 / n) if n > 0 else 1.0
            a, b = a - step[0], b - step[1]
        ab[:, j] = a, b
    return ab


def _solve(G, B, alpha):
    pen = np.full(len(G), alpha)
    pen[-1] = 1e-8                                   # the intercept is not shrunk
    return np.linalg.solve(G + np.diag(pen), B)


def fit_ridge(X, y, folds, weights, exclude_folds=(), alphas=RIDGE_ALPHAS):
    """Weighted ridge for the 9 cumulative targets on rows whose fold is not in `exclude_folds`.
    alpha comes from the grid by leave-one-fold-out score (cumulative log-loss after Platt scaling) inside those training rows only."""
    folds = np.asarray(folds)
    keep = ~np.isin(folds, list(exclude_folds))
    v = X.to_numpy(float)[keep]
    y, w, f = np.asarray(y)[keep], np.asarray(weights, float)[keep], folds[keep]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(v, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    v = np.where(np.isnan(v), med[None], v)
    mu, sd = v.mean(0), v.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = np.concatenate([(v - mu) / sd, np.ones((len(v), 1))], axis=1)
    T = cumulative_targets(y)
    inner = sorted(set(f.tolist()))
    gram = {}
    for k in inner:
        m = f == k
        Zw = Z[m] * w[m, None]
        gram[k] = (Zw.T @ Z[m], Zw.T @ T[m])
    alphas = [a * w.sum() for a in alphas]
    G_all = sum(g for g, _ in gram.values())
    B_all = sum(b for _, b in gram.values())
    best = (alphas[-1], None)
    if len(inner) > 1:
        top = -np.inf
        for a in alphas:
            oof = np.zeros((len(Z), T.shape[1]))
            for k in inner:
                m = f == k
                oof[m] = Z[m] @ _solve(G_all - gram[k][0], B_all - gram[k][1], a)
            platt = _fit_platt(oof, T, w)
            c = np.clip(1.0 / (1.0 + np.exp(-(oof * platt[0] + platt[1]))), 1e-6, 1 - 1e-6)
            sc = -float((w[:, None] * -(T * np.log(c) + (1 - T) * np.log(1 - c))).sum() / w.sum())
            if sc >= top:              # ties go to the later (more regularised) alpha
                top, best = sc, (a, platt)
    if best[1] is None:
        best = (best[0], np.array([[1.0] * T.shape[1], [0.0] * T.shape[1]]))
    return RidgeModel(X.columns, med, mu, sd, _solve(G_all, B_all, best[0]), best[0], best[1], inner)


# ---------- head file ----------

HEAD_FORMAT = 1


def save_head(path, model, kind, names, cols, profiles, ply_step, no_hd, **extra):
    """Pickle a fitted head with everything prediction needs; written atomically.
    names: query-feature columns the model expects; cols: per-game columns they are built from.
    extra: more keys (kinds `blend` and `stack` keep their embedded component heads in `components`)."""
    import pickle
    head = dict(format=HEAD_FORMAT, kind=kind, model=model, names=list(names), cols=list(cols),
                profiles=list(profiles), ply_step=int(ply_step), no_hd=bool(no_hd), **extra)
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(head, f)
    os.replace(tmp, path)


def load_head(path):
    """Load a head file (a pickle: only open files you trust). Refuses unknown format versions."""
    import pickle
    with open(path, 'rb') as f:
        head = pickle.load(f)
    if not isinstance(head, dict) or head.get('format') != HEAD_FORMAT:
        raise ValueError(f'{path}: head file format {head.get("format") if isinstance(head, dict) else None!r} '
                         f'is not the supported format {HEAD_FORMAT}')
    return head


# ---------- player-grouped cross-validation ----------

def cross_val(X, meta, fit_fn, weights=None, weight_mode='cell'):
    """Leave-one-fold-out over `meta['fold']`. `fit_fn(X, y, folds, weights, exclude_folds=...)` gets all
    rows plus the held-out fold and must ignore that fold's rows. Default weights are recomputed per
    fold on the training split (`query_weights(meta[~test])`). Asserts that no player has queries in
    two folds and that the fitted model saw none of the held-out fold's players.
    X may be a callable fold -> matrix: fold f's model is then fitted and scored on X(f) (features whose
    values depend on the fold, e.g. a PCA fitted without fold f's players); queries and weights stay the same.
    Returns dict(score, probs, per_query, per_size)."""
    folds = meta['fold'].to_numpy()
    y = meta['y'].to_numpy()
    pf = meta.groupby('player_id')['fold'].nunique()
    assert (pf == 1).all(), f'player in more than one fold: {list(pf[pf > 1].index[:5])}'
    fixed = None if weights is None else np.asarray(weights, float)
    probs = np.zeros((len(meta), N_CLASSES))
    for f in sorted(set(folds.tolist())):
        Xf = X(f) if callable(X) else X
        assert len(Xf) == len(meta), 'X and meta differ in length'
        test = folds == f
        if fixed is None:             # rank balance over the training split only, not over all folds
            w = np.zeros(len(meta))
            w[~test] = query_weights(meta[~test], weight_mode)
        else:
            w = fixed
        model = fit_fn(Xf, y, folds, w, exclude_folds=(f,))
        assert f not in model.train_folds, f'fold {f} was used in training'
        train_players = set(meta.player_id[~test])
        assert not train_players & set(meta.player_id[test]), 'player in both train and held-out fold'
        probs[test] = model.predict_proba(Xf[test])
    pq = per_query_score(probs, y)
    sizes = meta['size'].to_numpy()
    return {'score': float(pq.mean()), 'probs': probs, 'per_query': pq,
            'per_size': {int(s): float(pq[sizes == s].mean()) for s in sorted(set(sizes.tolist()))}}
