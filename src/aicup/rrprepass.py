"""Frozen no-grad pre-pass of the HumanSL net over a featcache dir (room reader G0).

For each cache shard `shard-NNNNN.npz` writes `pre-NNNNN.npz`, row-aligned with it:
  lp      (n, 4)   float32  log pi(played move) under each profile of aenstore.PROFILES (rank_10k, 3k, 2d, 6d)
  entropy (n,)     float32  entropy of the rank_3k policy
  gap     (n,)     float32  lp_3k - max logp_3k (not floored; aenstore floors at read time)
  h       (n, 384) float16  rank_3k h_play, the trunk output at the played point (0 at a pass, move 361)
  n       ()       int64    shard row count (checked by `load`)
Conventions are those of v2 (src/aicup/v2.py): metadata rows by the colour to move, one legal mask per chunk
shared by all profiles, `policy_scalars` for lp / entropy / gap. Committed shards (atomic rename) are skipped.
"""
import os

import numpy as np
import pandas as pd

from .aenstore import PROFILES, REF
from .featcache import KEYS, _save_npz_atomic, _shard_path
from .humansl import legal_mask
from .v2 import policy_scalars

CHUNK = 8192
PASS = 361
HALF = 384


def pre_path(out_dir, k):
    return os.path.join(out_dir, f'pre-{k:05d}.npz')


def stm_black(own, own_black):
    """Black is to move where the position's mover is the query player and the query player is Black, or both
    are not (featcache: own = colors[ply] == mine, i.e. the mover of that ply is the query player)."""
    return np.asarray(own, bool) == np.asarray(own_black, bool)


def n_shards_of(cache_dir):
    return len([f for f in os.listdir(cache_dir) if f.startswith('shard-') and f.endswith('.npz')])


def _prof_rows():
    from .extract import profile_rows
    return profile_rows(list(PROFILES))               # (2, 4, 192), index = black to move


def _one_shard(d, own_black_game, model, rows_by_side):
    n = len(d['move'])
    lp = np.zeros((n, len(PROFILES)), np.float32)
    ent = np.zeros(n, np.float32)
    gap = np.zeros(n, np.float32)
    h = np.zeros((n, HALF), np.float16)
    ref = PROFILES.index(REF)
    for s in range(0, n, CHUNK):
        sl = slice(s, min(s + CHUNK, n))
        bin, glob = d['bin'][sl], d['glob'][sl]
        moves = d['move'][sl].astype(np.int64)
        black = stm_black(d['own'][sl], own_black_game[d['game'][sl]])
        legal = legal_mask(bin)                           # once for all profiles
        for j in range(len(PROFILES)):
            emb = j == ref
            rows = rows_by_side[black.astype(int), j]
            out = model.forward_all(bin, glob, rows, moves, embed=emb, legal=legal)
            sc = policy_scalars(np.asarray(out['logp'], np.float32), moves)
            lp[sl, j] = sc['logp']
            if emb:
                ent[sl], gap[sl] = sc['entropy'], sc['gap']
                hp = np.asarray(out['h_play'], np.float32)
                h[sl] = (hp * (moves != PASS)[:, None]).astype(np.float16)
    return dict(lp=lp, entropy=ent, gap=gap, h=h, n=np.int64(n))


def run(cache_dir, out_dir, model, shards=None, log=print, prof_rows=None):
    """Pre-pass the cache shards `shards` (indices; default all) into `out_dir`; committed shards are skipped.
    `prof_rows` (2, 4, 192) overrides the metadata rows (tests)."""
    games = pd.read_parquet(os.path.join(cache_dir, 'games.parquet'))
    own_black_game = (games['own_color'] == 'B').to_numpy()
    rows_by_side = _prof_rows() if prof_rows is None else np.asarray(prof_rows, np.float32)
    ks = range(n_shards_of(cache_dir)) if shards is None else list(shards)
    os.makedirs(out_dir, exist_ok=True)
    for k in ks:
        path = pre_path(out_dir, k)
        if os.path.exists(path):
            log(f'shard {k}: done, skipped')
            continue
        with np.load(_shard_path(cache_dir, k)) as z:
            d = {key: z[key] for key in KEYS}
        _save_npz_atomic(path, **_one_shard(d, own_black_game, model, rows_by_side))
        log(f'shard {k}: {len(d["move"])} positions')


def load(cache_dir, out_dir, k):
    """Cache shard k's arrays merged with its pre-pass arrays (lp, entropy, gap, h, n); ValueError when the
    pre-pass does not match the shard row for row."""
    with np.load(_shard_path(cache_dir, k)) as z:
        d = {key: z[key] for key in KEYS}
    with np.load(pre_path(out_dir, k)) as z:
        pre = {key: z[key] for key in z.files}
    n = len(d['move'])
    bad = [key for key in ('lp', 'entropy', 'gap', 'h') if len(pre[key]) != n]
    if bad or int(pre['n']) != n:
        raise ValueError(f'shard {k}: pre-pass rows {int(pre["n"])} / {[len(pre[b]) for b in bad]} vs cache {n}')
    d.update(pre)
    return d


# ---- parity against the v2 store -------------------------------------------------------------------------

def _stats(x):
    x = np.abs(np.asarray(x, np.float64))
    return float(np.median(x)), float(np.percentile(x, 99))


def parity_criteria(lp, v2_lp, gap, v2_gap, entropy, v2_entropy, h, v2_h):
    """(ok, report lines). lp / v2_lp (n, 4); h / v2_h (n, 384) with v2 h_play. Criteria: per profile and for
    gap |diff| median < 0.005 and 99th pct < 0.02; entropy 99th pct < 0.01 (v2 stores float16); cosine of h to
    v2 h_play 1st pct > 0.999 on non-pass rows, and the same rows are passes in both."""
    lines, ok = [], True

    def check(name, med, p99, lim_med, lim_p99):
        nonlocal ok
        good = (lim_med is None or med < lim_med) and p99 < lim_p99
        ok &= bool(good)
        lines.append(f'{"PASS" if good else "FAIL"} {name}: median {med:.5f} p99 {p99:.5f}'
                     f' (need {"<" + str(lim_med) if lim_med else "-"} / <{lim_p99})')

    lp, v2_lp = np.asarray(lp, np.float64), np.asarray(v2_lp, np.float64)
    for j, p in enumerate(PROFILES):
        check(f'logp {p}', *_stats(lp[:, j] - v2_lp[:, j]), 0.005, 0.02)
    check('gap', *_stats(np.asarray(gap, np.float64) - v2_gap), 0.005, 0.02)
    check('entropy', *_stats(np.asarray(entropy, np.float64) - v2_entropy), None, 0.01)
    h, v2_h = np.asarray(h, np.float64), np.asarray(v2_h, np.float64)
    pa, pb = ~(h != 0).any(1), ~(v2_h != 0).any(1)
    mism = int((pa != pb).sum())
    ok &= mism == 0
    lines.append(f'{"PASS" if mism == 0 else "FAIL"} pass rows agree: {mism} mismatches ({int(pa.sum())} passes)')
    m = ~pa & ~pb
    cos = (h[m] * v2_h[m]).sum(1) / np.maximum(np.linalg.norm(h[m], axis=1) * np.linalg.norm(v2_h[m], axis=1), 1e-12)
    c1 = float(np.percentile(cos, 1)) if m.any() else float('nan')
    good = bool(m.any() and c1 > 0.999)
    ok &= good
    lines.append(f'{"PASS" if good else "FAIL"} h cosine: 1st pct {c1:.5f} (need >0.999), n={int(m.sum())}')
    return bool(ok), lines


def parity_arrays(cache_dir, out_dir, v2_dirs, n_games=40):
    """Join the pre-pass rows of the first `n_games` cache games that are in the v2 store (shards that have a
    pre-pass file) to the v2 rows on (game_key, ply). Returns aligned arrays for `parity_criteria` plus
    n_games, n_rows and side_mismatch (cache `own` vs v2 `side`)."""
    from .aenstore import emb_path, shard_files
    games = pd.read_parquet(os.path.join(cache_dir, 'games.parquet'))
    keys = games['game_key'].to_numpy(object)
    files = shard_files(v2_dirs)
    in_v2 = set()
    for f in files:
        in_v2.update(pd.read_parquet(f, columns=['game_key'])['game_key'].unique())
    cache_rows = []
    chosen = []
    for k in range(n_shards_of(cache_dir)):
        if not os.path.exists(pre_path(out_dir, k)):
            continue
        z = load(cache_dir, out_dir, k)
        for g in pd.unique(z['game']):
            if keys[g] in in_v2 and len(chosen) < n_games:
                chosen.append(keys[g])
        m = np.isin(keys[z['game']], chosen)
        cache_rows.append(pd.DataFrame({
            'game_key': keys[z['game']][m], 'ply': z['ply'][m].astype(np.int64), 'own': z['own'][m],
            'k': k, 'row': np.nonzero(m)[0]}))
        if len(chosen) >= n_games:
            break
    chosen = set(chosen)
    cache = pd.concat(cache_rows, ignore_index=True) if cache_rows else pd.DataFrame(
        columns=['game_key', 'ply', 'own', 'k', 'row'])
    cache = cache[cache['game_key'].isin(chosen)].reset_index(drop=True)
    cols = ['game_key', 'ply', 'side', *[f'{p}_logp' for p in PROFILES], f'{REF}_entropy', f'{REF}_gap']
    v2_parts, embs = [], []
    for f in files:
        pos = pd.read_parquet(f, columns=cols)
        sel = pos['game_key'].isin(chosen).to_numpy()
        if not sel.any():
            continue
        emb = np.load(emb_path(f), mmap_mode='r')
        idx = np.nonzero(sel)[0]
        p = pos.iloc[idx].copy()
        p['ply'] = p['ply'].astype(np.int64)
        v2_parts.append(p.reset_index(drop=True))
        embs.append(np.asarray(emb[idx, :HALF]))
    if not v2_parts:
        raise ValueError('no cache game found in the v2 store')
    v2 = pd.concat(v2_parts, ignore_index=True)
    v2_h = np.concatenate(embs)
    v2['v2i'] = np.arange(len(v2))
    if v2.duplicated(['game_key', 'ply']).any():
        raise ValueError('duplicate (game_key, ply) rows in the v2 store')
    j = cache.merge(v2, on=['game_key', 'ply'], how='inner')
    if j.empty:
        raise ValueError('no (game_key, ply) rows in common between the cache and the v2 store')
    lp = np.zeros((len(j), len(PROFILES)), np.float32)
    ent, gap = np.zeros(len(j), np.float32), np.zeros(len(j), np.float32)
    h = np.zeros((len(j), HALF), np.float16)
    for k, grp in j.groupby('k'):
        z = load(cache_dir, out_dir, int(k))
        r, at = grp['row'].to_numpy(), grp.index.to_numpy()
        lp[at], ent[at], gap[at], h[at] = z['lp'][r], z['entropy'][r], z['gap'][r], z['h'][r]
    vi = j['v2i'].to_numpy()
    return dict(
        lp=lp, v2_lp=v2[[f'{p}_logp' for p in PROFILES]].to_numpy(np.float64)[vi],
        gap=gap, v2_gap=v2[f'{REF}_gap'].to_numpy(np.float64)[vi],
        entropy=ent, v2_entropy=v2[f'{REF}_entropy'].to_numpy(np.float64)[vi],
        h=h, v2_h=v2_h[vi].astype(np.float32),
        n_games=len(chosen), n_rows=len(j),
        side_mismatch=int((j['own'].to_numpy() != (j['side'].to_numpy() == 'own')).sum()))
