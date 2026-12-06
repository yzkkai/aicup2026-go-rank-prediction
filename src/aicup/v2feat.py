"""B3: per-game columns from the v2 per-position store, shaped like A's per-game columns so that
`aggregate` turns them into query features unchanged: `(own|opp)_p[012]_<stat>_<name>`.

Groups (kept or dropped as a whole by `train_rank.py cv --extra`):
  b3_tails    q10 / q25 of `<p>_logp` and `<p>_gap` per profile, side and phase
              -> `own_p0_q10logp_<p>`, `q25logp`, `q10gap`, `q25gap`
  b3_blunder  share of positions with `rank_3k_gap < BLUNDER_GAP` -> `own_p0_blunder_rank_3k`
  b3_hd       the game's handicap value -> `own_p0_hd_val` (one column, not tied to a profile)
  b1lite      per-game mean rank_3k embeddings, PCA per fold -> `own_p0_mean_eplay0`, `..._epool31`
              (fold-dependent: built by `train_rank.py emb`, not by `--extra`; see the section below)
  drift       value-martingale drift (aicup.drift, scripts/drift_cols.py)
  end         game termination (aicup.endgame, scripts/end_cols.py), per-query mean only
"""
import os
import re

import numpy as np
import pandas as pd

from . import endgame
from .extract import PHASES

PHASE_NAMES = tuple(p[0] for p in PHASES)

BLUNDER_GAP = -3.0
BLUNDER_PROFILE = 'rank_3k'
TAIL_Q = {'q10': 0.1, 'q25': 0.25}
GROUPS = {
    'b3_tails': re.compile(r'^(own|opp)_p[012]_q(?:10|25)(?:logp|gap)_'),
    'b3_blunder': re.compile(r'^(own|opp)_p[012]_blunder_'),
    'b3_hd': re.compile(r'^(own|opp)_p[012]_hd_val$'),
}


def is_b3(col):
    """True for a column of any extra group (B3 or B1-lite)."""
    return any(rx.match(col) for rx in ALL_GROUPS.values())


def group_of(col):
    """Group name of a B3 or B1-lite column; ValueError for anything else."""
    for g, rx in ALL_GROUPS.items():
        if rx.match(col):
            return g
    raise ValueError(f'{col!r} is not a B3 column')


def game_columns_b3(pos, final):
    """pos, final as `v2.load` returns them -> DataFrame, one row per game_key of `final` and `pos`, columns
    game_key + the B3 columns. Profiles are read from the `<p>_logp` columns; a (side, phase) with no position
    gives NaN."""
    profiles = [c[:-len('_logp')] for c in pos.columns if c.endswith('_logp')]
    keys = pd.Index(pd.concat([final['game_key'], pos['game_key']]).unique(), name='game_key')
    by = pos.groupby(['game_key', 'side', 'phase'], sort=False)
    parts = []
    fields = {f'{f}': [f'{p}_{f}' for p in profiles] for f in ('logp', 'gap')}
    for stat, q in TAIL_Q.items():
        for f, cols in fields.items():
            t = by[cols].quantile(q)
            t.columns = [f'{f}|{c[:-len(f) - 1]}' for c in cols]
            wide = t.unstack(['side', 'phase'])
            wide.columns = [f'{side}_{phase}_{stat}{c.split("|")[0]}_{c.split("|")[1]}' for c, side, phase in wide.columns]
            parts.append(wide)
    gap = pos[f'{BLUNDER_PROFILE}_gap']
    b = (gap < BLUNDER_GAP).where(gap.notna()).groupby([pos['game_key'], pos['side'], pos['phase']], sort=False).mean()
    wide = b.unstack(['side', 'phase'])
    wide.columns = [f'{side}_{phase}_blunder_{BLUNDER_PROFILE}' for side, phase in wide.columns]
    parts.append(wide)
    hd = pos.groupby('game_key', sort=False)['hd'].first().astype(float).rename('own_p0_hd_val').to_frame()
    parts.append(hd)
    out = pd.concat(parts, axis=1).reindex(keys)
    want = [f'{side}_{ph}_{stat}{f}_{p}' for side in ('own', 'opp') for ph in PHASE_NAMES
            for stat in TAIL_Q for f in ('logp', 'gap') for p in profiles]
    want += [f'{side}_{ph}_blunder_{BLUNDER_PROFILE}' for side in ('own', 'opp') for ph in PHASE_NAMES]
    return out.reindex(columns=want + ['own_p0_hd_val']).reset_index()      # a missing side/phase is NaN, not absent


# ---------- B1-lite: per-game mean HumanSL embeddings, PCA fitted per fold ----------
#
# emb rows are [h_play | h_pool] (rank_3k trunk at the played point, board mean); h_play is all zero on a pass
# and passes are left out of every h_play mean and of the h_play PCA fit. Per (game, side, phase) the raw
# 384-d means are computed once (`game_means_emb`); a PCA is affine, so projecting the mean equals the mean of
# the projections, and each fold's PCA is applied to the same means (`apply_emb_pca`).

EMB_GROUP = 'b1lite'
EMB_RX = re.compile(r'^(own|opp)_p[012]_mean_e(?:play|pool)\d+$')
DRIFT_GROUP = 'drift'             # kept out of GROUPS (the B3 loops) like b1lite; columns come from aicup.drift
DRIFT_RX = re.compile(r'^(own|opp)_p[012]_drift(?:(?:mean|tmean|q10|blunder)_.+|(?:gap|punish|ac1|xvalgap)_val)$')
END_GROUP = 'end'                 # game termination columns from aicup.endgame (scripts/end_cols.py); query mean only
END_RX = re.compile(r'^own_p0_end(?:' + '|'.join(endgame.STATS) + r')_val$')
ALL_GROUPS = {**GROUPS, EMB_GROUP: EMB_RX, DRIFT_GROUP: DRIFT_RX, END_GROUP: END_RX}
EMB_K = 32
EMB_SAMPLE = 500_000
EMB_HALF = 384
EMB_KINDS = ('play', 'pool')
SIDES = ('own', 'opp')


def emb_names(k=EMB_K):
    """Per-game B1-lite column names, in table order."""
    return [f'{s}_{ph}_mean_e{kind}{i}' for s in SIDES for ph in PHASE_NAMES for kind in EMB_KINDS for i in range(k)]


def _is_pass(e):
    return ~(np.asarray(e[:, :EMB_HALF]) != 0).any(1)


def game_means_emb(pos, emb, chunk=1 << 18):
    """Raw means per (game_key, side, phase) -> dict(keys DataFrame [game_key, side, phase], play (m, 384),
    pool (m, 384) float32). play leaves passes out (NaN where a group has only passes). One pass over `emb`
    (a memmap is read in chunks)."""
    from scipy import sparse
    gid, uniq = pd.MultiIndex.from_frame(pos[['game_key', 'side', 'phase']]).factorize()
    keys = pd.DataFrame(list(uniq), columns=['game_key', 'side', 'phase'])
    m = len(keys)
    sums = np.zeros((m, 2 * EMB_HALF), np.float64)
    n_play, n_pool = np.zeros(m), np.zeros(m)
    for a in range(0, len(pos), chunk):
        e = np.asarray(emb[a:a + chunk], np.float32)
        g = gid[a:a + chunk]
        play = (~_is_pass(e)).astype(np.float32)
        cols = np.arange(len(e))
        S_pool = sparse.csr_matrix((np.ones(len(e), np.float32), (g, cols)), shape=(m, len(e)))
        S_play = sparse.csr_matrix((play, (g, cols)), shape=(m, len(e)))
        sums[:, :EMB_HALF] += S_play @ e[:, :EMB_HALF]
        sums[:, EMB_HALF:] += S_pool @ e[:, EMB_HALF:]
        n_play += np.bincount(g, play, m)
        n_pool += np.bincount(g, minlength=m)
    with np.errstate(invalid='ignore', divide='ignore'):
        play = (sums[:, :EMB_HALF] / n_play[:, None]).astype(np.float32)
        pool = (sums[:, EMB_HALF:] / n_pool[:, None]).astype(np.float32)
    return {'keys': keys, 'play': play, 'pool': pool}


def _pca(x, k):
    x = np.asarray(x, np.float64)
    mu = x.mean(0)
    xc = x - mu
    val, vec = np.linalg.eigh(xc.T @ xc / max(len(x) - 1, 1))
    comp = vec[:, np.argsort(val)[::-1][:k]].T                   # (k, d), largest variance first
    flip = np.sign(comp[np.arange(len(comp)), np.abs(comp).argmax(1)])
    return mu, comp * flip[:, None]                              # sign fixed: largest loading positive


def fit_emb_pca(pos, emb, game_keys, k=EMB_K, n_sample=EMB_SAMPLE, seed=0):
    """PCA of h_play and of h_pool on a seeded subsample of at most `n_sample` positions of the games
    `game_keys` (only those rows of `emb` are read; passes are dropped from the h_play fit).
    Returns dict(k, play_mean, play_comp (k, 384), pool_mean, pool_comp, n_play, n_pool)."""
    cand = np.flatnonzero(pos['game_key'].isin(set(game_keys)).to_numpy())
    if not len(cand):
        raise ValueError('no position of the listed games')
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(cand, min(n_sample, len(cand)), replace=False))
    e = np.asarray(emb[idx], np.float32)
    play = e[~_is_pass(e), :EMB_HALF]
    pm, pc = _pca(play, k)
    qm, qc = _pca(e[:, EMB_HALF:], k)
    return {'k': int(k), 'play_mean': pm, 'play_comp': pc, 'pool_mean': qm, 'pool_comp': qc,
            'n_play': int(len(play)), 'n_pool': int(len(e))}


def apply_emb_pca(means, pca):
    """Means from `game_means_emb` projected by `pca` -> DataFrame game_key + `emb_names(k)` (one row per game;
    a side/phase with no position, or with only passes for h_play, is NaN)."""
    k = pca['k']
    keys = means['keys']
    games = pd.Index(keys['game_key'].unique(), name='game_key')
    gi = games.get_indexer(keys['game_key'])
    si = np.array([SIDES.index(s) for s in keys['side']]) if len(keys) else np.zeros(0, int)
    pi = np.array([PHASE_NAMES.index(p) for p in keys['phase']]) if len(keys) else np.zeros(0, int)
    out = np.full((len(games), len(SIDES), len(PHASE_NAMES), len(EMB_KINDS), k), np.nan, np.float32)
    for j, kind in enumerate(EMB_KINDS):
        z = (means[kind].astype(np.float64) - pca[f'{kind}_mean']) @ pca[f'{kind}_comp'].T
        out[gi, si, pi, j] = z
    df = pd.DataFrame(out.reshape(len(games), -1), columns=emb_names(k))
    df.insert(0, 'game_key', games.to_numpy())
    return df


def game_columns_emb(pos, emb, pca):
    """B1-lite per-game columns of every game in `pos`, projected by one PCA (the test path uses the
    all-player PCA saved with the head; CV builds one table per fold PCA)."""
    return apply_emb_pca(game_means_emb(pos, emb), pca)


def save_emb_pca(path, pca):
    tmp = f'{path}.tmp.npz'
    np.savez(tmp, **{n: np.asarray(v) for n, v in pca.items()})
    os.replace(tmp, path)


def load_emb_pca(path):
    with np.load(path) as z:
        out = {n: z[n] for n in z.files}
    for n in ('k', 'n_play', 'n_pool'):
        out[n] = int(out[n])
    return out
