"""Cross-fit stacker and fixed log-weight blend over OOF class probabilities of several heads.

Inputs are OOF frames in the `train_rank.py cv --oof-out` layout (player_id, size, draw, y, fold, own_color,
game_keys, p_<variant>_<k>); `load_oofs` takes them as (file, variant) entries, several variants per file allowed.
`crossfit` asserts that every input describes the same pseudo-queries, then scores out of fold:
  stack  multinomial logistic (m1.fit: standardised, small L2, weighted by aggregate.query_weights) on the
         concatenated log-probabilities (clipped to EPS, renormalised) and log n, fitted on four folds, scored on
         the fifth (aggregate.cross_val);
  blend  P proportional to prod P_i^w_i, w on a simplex grid chosen on the four other folds only.
`fit_all` / `blend_weights_all` give the final models; BlendModel / StackModel combine component probabilities
in predict_rank (head kinds `blend` and `stack`). `opponent_shift` is the test-pool vs val feature check.
"""
import itertools
import re

import numpy as np
import pandas as pd
from scipy.special import log_softmax

from . import aggregate, m1
from .aggregate import N_CLASSES

KEYS = ('player_id', 'size', 'draw', 'fold', 'game_keys')
EPS = 1e-6
GRID_STEP = 0.1
SHIFT_SD = 0.2
_PCOL = re.compile(r'^p_(.+)_(\d+)$')


def prob_cols(v):
    return [f'p_{v}_{k}' for k in range(N_CLASSES)]


def variants_in(df):
    """Variants with a full set of p_<v>_0..9 columns, in column order."""
    out = []
    for c in df.columns:
        m = _PCOL.match(c)
        if m and m[1] not in out and all(x in df.columns for x in prob_cols(m[1])):
            out.append(m[1])
    return out


def _parse(entry):
    head, _, path = entry.partition('@')
    alias, _, var = head.rpartition('=')
    return alias or var, var, path or None


def load_oofs(files, entries, keys=KEYS):
    """{alias: frame} from OOF parquet files. Each entry is `[alias=]variant[@file]`; a variant without @file must
    be in exactly one of `files`. Frames carry `keys`, y and p_<alias>_<k>; files are read once."""
    import pyarrow.parquet as pq
    cols = {f: pq.read_schema(f).names for f in files}
    need = {}
    picks = []
    for e in entries:
        alias, var, path = _parse(e)
        where = [path] if path else [f for f in files if all(c in cols[f] for c in prob_cols(var))]
        if path and path not in cols:
            raise ValueError(f'{e}: file {path} is not among the inputs')
        if not where or not all(c in cols[where[0]] for c in prob_cols(var)):
            raise ValueError(f'{e}: variant {var} not in {path or files}')
        if len(where) > 1:
            raise ValueError(f'{e}: variant {var} is in more than one file ({where}); use {var}@<file>')
        picks.append((alias, var, where[0]))
        need.setdefault(where[0], []).extend(prob_cols(var))
    if len({a for a, _, _ in picks}) != len(picks):
        raise ValueError(f'duplicate names among {[a for a, _, _ in picks]}; use alias=variant@file')
    have = [c for c in (*keys, 'y') if all(c in cols[f] for f in need)]
    data = {f: pd.read_parquet(f, columns=have + sorted(set(v))) for f, v in need.items()}
    out = {}
    for alias, var, f in picks:
        d = data[f]
        out[alias] = pd.concat([d[have], d[prob_cols(var)].set_axis(prob_cols(alias), axis=1)], axis=1)
    return out


def _as_tuples(s):
    return [tuple(x) for x in s]


def check_aligned(frames, keys=KEYS):
    """ValueError unless every frame has the same number of rows and equal `keys` (and y) row by row."""
    names = list(frames)
    first = frames[names[0]]
    for n in names[1:]:
        f = frames[n]
        if len(f) != len(first):
            raise ValueError(f'{n}: {len(f)} rows, {names[0]}: {len(first)} rows')
        for c in (*keys, 'y'):
            if c not in f or c not in first:
                raise ValueError(f'{n}: alignment column {c} missing')
            if c == 'game_keys':
                same = _as_tuples(f[c]) == _as_tuples(first[c])
            else:
                same = bool((f[c].to_numpy() == first[c].to_numpy()).all())
            if not same:
                raise ValueError(f'{n} and {names[0]} differ in column {c}: not the same pseudo-queries')


def probs_of(df, name):
    return df[prob_cols(name)].to_numpy(float)


def safe_log(P):
    """log of P clipped to EPS and renormalised (rows)."""
    P = np.clip(np.asarray(P, float), EPS, None)
    return np.log(P / P.sum(1, keepdims=True))


def blend(Ps, weights):
    """P proportional to prod P_i^w_i (each P_i clipped and renormalised first)."""
    L = sum(w * safe_log(P) for P, w in zip(Ps, weights))
    return np.exp(log_softmax(L, axis=1))


_blend = blend                      # crossfit's `blend` argument shadows the function


def features(Ps, n):
    """Stacker inputs: lp_<name>_<k> = safe_log(P_name) and log_n = log(usable games). Ps: {name: (q, 10)}."""
    cols = {}
    for name, P in Ps.items():
        L = safe_log(P)
        for k in range(N_CLASSES):
            cols[f'lp_{name}_{k}'] = L[:, k]
    cols['log_n'] = np.log(np.maximum(np.asarray(n, float), 1.0))
    return pd.DataFrame(cols)


def simplex(k, step=GRID_STEP):
    """Weight vectors on the k-simplex with the given step (k=1: [1])."""
    m = int(round(1 / step))
    return [np.array(c) / m for c in itertools.product(range(m + 1), repeat=k) if sum(c) == m]


def choose_weights(Ps, y, meta, step=GRID_STEP):
    """Grid weights maximising the query_weights-weighted mean score (= the balanced score) on these rows."""
    w = aggregate.query_weights(meta)
    best, top = None, -np.inf
    for v in simplex(len(Ps), step):
        s = float(w @ aggregate.per_query_score(blend(Ps, v), y))
        if s > top + 1e-12:
            best, top = v, s
    return best


class BlendModel:
    """Fixed log-linear blend of component heads (head kind `blend`)."""

    def __init__(self, names, weights):
        self.names, self.weights = list(names), [float(w) for w in weights]
        self.train_folds = ()

    def combine(self, Ps, n):
        return blend(Ps, self.weights)


class StackModel:
    """Multinomial logistic on component log-probabilities + log n (head kind `stack`); `names` are the
    components in the order combine() gets their probabilities."""

    def __init__(self, names, logit):
        self.names, self.logit = list(names), logit
        self.train_folds = logit.train_folds

    def combine(self, Ps, n):
        X = features(dict(zip(self.names, Ps)), n)
        return self.logit.predict_proba(X[self.logit.names])


def _setup(oofs):
    if not oofs:
        raise ValueError('no inputs')
    check_aligned(oofs)
    meta = next(iter(oofs.values()))[[*KEYS, 'y']].reset_index(drop=True)
    return meta, {n: probs_of(f, n) for n, f in oofs.items()}


def crossfit(oofs, blend=None, lam=m1.LAM, step=GRID_STEP, log=None):
    """Out-of-fold stacker (and blend over the names in `blend`, if given) on aligned OOF frames {name: frame}.
    Returns dict(meta, probs, per_query: {component..., 'stack', 'blend'}, train_folds: {fold: folds the stacker
    saw}, fits: {fold: m1.fit nit / converged}, blend_weights: {fold: weights}, blend_names)."""
    meta, Ps = _setup(oofs)
    y = meta['y'].to_numpy()
    X = features(Ps, meta['size'])
    seen, fits = {}, {}

    def fit_fn(Xf, yf, folds, w, exclude_folds=()):
        model = m1.fit(Xf, yf, folds, w, exclude_folds=exclude_folds, lam=lam)
        seen[exclude_folds[0]] = model.train_folds
        fits[exclude_folds[0]] = {'nit': model.nit, 'converged': model.converged}
        if log:
            log(f'stack fold {exclude_folds[0]}: {model.nit} iterations, converged {model.converged}')
        return model
    r = aggregate.cross_val(X, meta, fit_fn)
    probs = dict(Ps)
    probs['stack'] = r['probs']
    bw = {}
    if blend:
        names = list(blend)
        folds = meta['fold'].to_numpy()
        Pb = np.zeros((len(meta), N_CLASSES))
        for f in sorted(set(folds.tolist())):
            te = folds == f
            v = choose_weights([Ps[n][~te] for n in names], y[~te], meta[~te], step)
            bw[f] = [float(x) for x in v]
            Pb[te] = _blend([Ps[n][te] for n in names], v)
            if log:
                log(f'blend fold {f}: weights {dict(zip(names, bw[f]))}')
        probs['blend'] = Pb
    pq = {n: aggregate.per_query_score(P, y) for n, P in probs.items()}
    return {'meta': meta, 'probs': probs, 'per_query': pq, 'train_folds': seen, 'fits': fits, 'blend_weights': bw,
            'blend_names': list(blend) if blend else []}


def fit_all(oofs, lam=m1.LAM):
    """Final stacker on every OOF row (weights aggregate.query_weights over all of them)."""
    meta, Ps = _setup(oofs)
    X = features(Ps, meta['size'])
    logit = m1.fit(X, meta['y'].to_numpy(), meta['fold'].to_numpy(), aggregate.query_weights(meta), lam=lam)
    return StackModel(list(Ps), logit)


def blend_weights_all(oofs, names, step=GRID_STEP):
    meta, Ps = _setup(oofs)
    return choose_weights([Ps[n] for n in names], meta['y'].to_numpy(), meta, step)


# ---------- opponent shift ----------

def top_gain_features(model, k=20):
    """The k query features with the largest total LightGBM gain over the nine boosters of an aggregate.Models."""
    if not isinstance(model, aggregate.Models):
        raise ValueError(f'top-gain features need a LightGBM head (aggregate.Models), not {type(model).__name__}')
    g = sum(b.feature_importance('gain') for b in model.boosters)
    order = np.argsort(-g, kind='stable')[:k]
    return [model.names[i] for i in order]


def opponent_shift(Xval, Xtest, feats, thresh=SHIFT_SD):
    """Standardised mean shift (mean_test - mean_val) / sd_val of `feats`; flag where |shift| > thresh."""
    rows = {}
    for c in feats:
        v, t = Xval[c].to_numpy(float), Xtest[c].to_numpy(float)
        mv, mt, sd = np.nanmean(v), np.nanmean(t), np.nanstd(v)
        sh = (mt - mv) / sd if sd > 0 else 0.0
        rows[c] = {'mean_val': mv, 'mean_test': mt, 'sd_val': sd, 'shift': float(sh), 'flag': bool(abs(sh) > thresh),
                   'n_val': int(np.isfinite(v).sum()), 'n_test': int(np.isfinite(t).sum())}
    return pd.DataFrame.from_dict(rows, orient='index')

