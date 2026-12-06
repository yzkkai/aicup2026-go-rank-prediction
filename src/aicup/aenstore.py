"""Per-ply store for the additive evidence network (spec docs/superpowers/specs/2026-11-10-evidence-net-design.md).

From the v2 step-1 stores (`pos-k.parquet` row-aligned with `emb-k.npy` = [h_play 384, h_pool 384] float16) one
game-ordered store is written per pool (train / test):
  z.npy      (n, 256) float16  shared PCA of the embedding: h_play 160 dims (0 at a pass) + h_pool 96 dims, each
                               component scaled by 1 / sqrt(lambda + eps), eps = median eigenvalue of its block
  s.npy      (n, 16)  float32  per-ply scalars (SCALARS), clipped and standardised with label-free statistics; NaN -> 0
  side.npy   (n,)     int8     1 = own move
  index.parquet                game_key, start, n_own, n_opp, own_color, hd, player_id, rank, fold, split
                               (+ pool; then n_own_full, n_opp_full when the games spec has them: the game's full
                               per-side move counts, the stored counts where the spec has NaN)
The basis (PCA + scalar statistics) is fitted once on a sample of train-split positions and saved with the store.
"""
import glob
import os
import shutil

import numpy as np
import pandas as pd

PROFILES = ('rank_10k', 'rank_3k', 'rank_2d', 'rank_6d')
REF = 'rank_3k'
PLAY_DIM, POOL_DIM, HALF = 160, 96, 384
SCALARS = ('lp_c_rank_10k', 'lp_c_rank_3k', 'lp_c_rank_2d', 'lp_c_rank_6d', 'hd', 'own_black', 'side_own', 'is_pass',
           'entropy', 'gap', 'win', 'lead', 'ply300', 'ph0', 'ph1', 'ph2')
T0, T1, T2 = SCALARS[:8], ('entropy', 'gap'), ('win', 'lead', 'ply300', 'ph0', 'ph1', 'ph2')
BINARY = ('hd', 'own_black', 'side_own', 'is_pass', 'ph0', 'ph1', 'ph2')
LEAD_CLIP, FLOOR = 30.0, -10.0
FULL_COLS = ('n_own_full', 'n_opp_full')
INDEX_COLS = ['game_key', 'start', 'n_own', 'n_opp', 'own_color', 'hd', 'player_id', 'rank', 'fold', 'split']
POS_COLS = ['game_key', 'ply', 'side', 'phase', 'hd', *[f'{p}_logp' for p in PROFILES],
            f'{REF}_entropy', f'{REF}_gap', f'{REF}_win', f'{REF}_lead']


def is_pass_of(emb):
    """True where h_play is all zero (a pass)."""
    return ~(np.asarray(emb[:, :HALF]) != 0).any(1)


def raw_scalars(pos, own_black, is_pass):
    """(n, 16) float64 in SCALARS order, clipped, not standardised (NaN kept)."""
    lp = pos[[f'{p}_logp' for p in PROFILES]].to_numpy(np.float64)
    lpc = np.maximum(lp - lp.mean(1, keepdims=True), FLOOR)
    ph = pos['phase'].to_numpy()
    cols = [lpc,
            (pos['hd'].to_numpy() == 1).astype(float)[:, None],
            np.asarray(own_black, float)[:, None],
            (pos['side'].to_numpy() == 'own').astype(float)[:, None],
            np.asarray(is_pass, float)[:, None],
            pos[f'{REF}_entropy'].to_numpy(np.float64)[:, None],
            np.maximum(pos[f'{REF}_gap'].to_numpy(np.float64), FLOOR)[:, None],
            pos[f'{REF}_win'].to_numpy(np.float64)[:, None],
            np.clip(pos[f'{REF}_lead'].to_numpy(np.float64), -LEAD_CLIP, LEAD_CLIP)[:, None],
            (pos['ply'].to_numpy(np.float64) / 300)[:, None],
            np.stack([ph == f'p{k}' for k in range(3)], 1).astype(float)]
    return np.concatenate(cols, 1)


def _pca(x, k):
    """mean, components (k, d) with the largest loading positive, and all eigenvalues (descending)."""
    mu = x.mean(0)
    xc = x - mu
    val, vec = np.linalg.eigh(xc.T @ xc / max(len(x) - 1, 1))
    order = np.argsort(val)[::-1]
    val = np.maximum(val[order], 0.0)
    comp = vec[:, order[:k]].T
    flip = np.sign(comp[np.arange(len(comp)), np.abs(comp).argmax(1)])
    return mu, comp * flip[:, None], val


def fit_basis(pos_sample, emb_sample, is_pass, own_black, seed=0):
    """Shared label-free basis from a sample of positions (pos rows row-aligned with emb rows)."""
    e = np.asarray(emb_sample, np.float64)
    fin = np.isfinite(e).all(1)                         # a non-finite embedding row would poison the PCA
    e, is_pass = e[fin], np.asarray(is_pass, bool)[fin]
    pos_sample = pos_sample[fin].reset_index(drop=True)
    own_black = np.asarray(own_black)[fin]
    out = {'n_nonfinite': np.array(int((~fin).sum()))}
    for name, x, k in (('play', e[~is_pass, :HALF], PLAY_DIM), ('pool', e[:, HALF:], POOL_DIM)):
        mu, comp, val = _pca(x, k)
        out[f'{name}_mu'], out[f'{name}_comp'] = mu, comp
        out[f'{name}_scale'] = 1.0 / np.sqrt(val[:k] + np.median(val))
    raw = raw_scalars(pos_sample, own_black, is_pass)
    mu, sd = np.nanmean(raw, 0), np.nanstd(raw, 0)
    binary = np.array([c in BINARY for c in SCALARS])
    out['s_mu'] = np.where(binary, 0.0, mu)
    out['s_sd'] = np.where(binary | (sd < 1e-9), 1.0, sd)
    out['seed'] = np.array(seed)
    return out


def nonfinite_rows(emb):
    return ~np.isfinite(np.asarray(emb, np.float32)).all(1)


def save_basis(path, b):
    tmp = f'{path}.tmp.npz'
    np.savez(tmp, **{k: np.asarray(v) for k, v in b.items()})
    os.replace(tmp, path)


def load_basis(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def project(emb, is_pass, b):
    """(n, 256) float16; z_play 0 at a pass, the whole row 0 where the embedding is not finite."""
    e = np.asarray(emb, np.float32)
    bad = ~np.isfinite(e).all(1)
    if bad.any():
        e = e.copy()
        e[bad] = 0.0
    f32 = lambda k: np.asarray(b[k], np.float32)            # noqa: E731
    play = ((e[:, :HALF] - f32('play_mu')) @ f32('play_comp').T) * f32('play_scale')
    play[np.asarray(is_pass, bool)] = 0.0
    pool = ((e[:, HALF:] - f32('pool_mu')) @ f32('pool_comp').T) * f32('pool_scale')
    z = np.concatenate([play, pool], 1)
    z[bad] = 0.0
    return z.astype(np.float16)


def ply_scalars(pos, own_black, is_pass, b):
    s = (raw_scalars(pos, own_black, is_pass) - b['s_mu']) / b['s_sd']
    return np.nan_to_num(s, nan=0.0).astype(np.float32)


def residual_share(emb, is_pass, b):
    """Share of the centred embedding variance (both blocks) outside the basis."""
    e = np.asarray(emb, np.float64)
    is_pass = np.asarray(is_pass, bool)
    tot = cap = 0.0
    for name, x in (('play', e[~is_pass, :HALF]), ('pool', e[:, HALF:])):
        xc = x - b[f'{name}_mu']
        tot += (xc ** 2).sum()
        cap += ((xc @ b[f'{name}_comp'].T) ** 2).sum()
    return float(1.0 - cap / max(tot, 1e-12))


def shard_files(v2_dirs):
    files = []
    for d in v2_dirs:
        fs = sorted(glob.glob(os.path.join(d, 'pos-*.parquet')))
        if not fs:
            raise ValueError(f'{d}: no pos-*.parquet')
        files += fs
    return files


def emb_path(pos_file):
    d, f = os.path.split(pos_file)
    return os.path.join(d, f.replace('pos-', 'emb-').replace('.parquet', '.npy'))


def _spec(games_path):
    sp = pd.read_parquet(games_path)
    keep = [c for c in ('game_key', 'own_color', 'hd', 'player_id', 'rank', 'fold', 'split', 'pool', *FULL_COLS) if c in sp]
    return sp[keep].drop_duplicates('game_key').set_index('game_key')


def build(v2_dirs, games_path, b, out_dir, log=print):
    """Write the store of every game in the shards of `v2_dirs` (see the module docstring); atomic."""
    _write(v2_dirs, games_path, b, out_dir, log)


def append(old_dir, v2_dirs, games_path, out_dir, log=print):
    """Write `out_dir` = the store `old_dir` followed by the games of the new shards `v2_dirs`, projected with the old
    store's basis.npz (copied unchanged). Old z/s/side rows are copied byte for byte (not re-projected); the old index
    keeps its rows (n_*_full = its own, else the stored counts), new rows start after the old ones. Atomic."""
    if os.path.realpath(old_dir) == os.path.realpath(out_dir):
        raise ValueError(f'append: out_dir is the old store ({old_dir})')
    _write(v2_dirs, games_path, load_basis(os.path.join(old_dir, 'basis.npz')), out_dir, log, old_dir=old_dir,
           need_full=True)


def _write(v2_dirs, games_path, b, out_dir, log, old_dir=None, need_full=False):
    sp = _spec(games_path)
    if need_full and not all(c in sp for c in FULL_COLS):
        raise ValueError(f'{games_path}: no {" / ".join(FULL_COLS)} columns (needed to append step-3 games)')
    files = shard_files(v2_dirs)
    old_ix = pd.read_parquet(os.path.join(old_dir, 'index.parquet')) if old_dir else None
    old_set = set(old_ix['game_key']) if old_dir else set()
    counts, seen = [], set(old_set)
    for f in files:                                    # pass 1: counts and checks before any writing
        k = pd.read_parquet(f, columns=['game_key'])['game_key'].to_numpy()
        games = pd.unique(k)
        dup = seen.intersection(games)
        if dup:
            raise ValueError(f'{f}: game already in an earlier shard: {sorted(dup)[:3]}')
        miss = [g for g in games if g not in sp.index]
        if miss:
            raise ValueError(f'{f}: games without own_color in {games_path}: {miss[:3]}')
        n_emb = np.load(emb_path(f), mmap_mode='r').shape[0]
        if n_emb != len(k):
            raise ValueError(f'{f}: {len(k)} rows but {n_emb} embedding rows')
        seen.update(games)
        counts.append(len(k))
    if need_full:
        bad = sp.loc[[g for g in seen if g in sp.index and (old_ix is None or g not in old_set)], list(FULL_COLS)]
        if bad.isna().any().any():
            raise ValueError(f'{games_path}: {int(bad.isna().any(axis=1).sum())} new games without full counts, e.g. '
                             f'{list(bad.index[bad.isna().any(axis=1)][:3])}')
    n_new = int(sum(counts))
    tmp = f'{out_dir}.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    n_old = 0
    if old_dir:
        n_old = int(np.load(os.path.join(old_dir, 'side.npy'), mmap_mode='r').shape[0])
    n = n_old + n_new
    z = np.lib.format.open_memmap(os.path.join(tmp, 'z.npy'), 'w+', np.float16, (n, PLAY_DIM + POOL_DIM))
    s = np.lib.format.open_memmap(os.path.join(tmp, 's.npy'), 'w+', np.float32, (n, len(SCALARS)))
    side = np.lib.format.open_memmap(os.path.join(tmp, 'side.npy'), 'w+', np.int8, (n,))
    for dst, name in ((z, 'z.npy'), (s, 's.npy'), (side, 'side.npy')):       # old rows: byte copy in chunks
        src = np.load(os.path.join(old_dir, name), mmap_mode='r') if old_dir else ()
        for a in range(0, n_old, 1 << 20):
            dst[a:min(a + (1 << 20), n_old)] = src[a:a + (1 << 20)]
    rows, at = [], n_old
    for f, c in zip(files, counts):
        pos = pd.read_parquet(f, columns=POS_COLS)
        emb = np.load(emb_path(f), mmap_mode='r')
        if len(emb) != len(pos):
            raise ValueError(f'{f}: {len(pos)} rows but {len(emb)} embedding rows')
        order = np.lexsort((pos['ply'].to_numpy(), pd.factorize(pos['game_key'])[0]))
        pos = pos.iloc[order].reset_index(drop=True)
        e = np.asarray(emb) if (order == np.arange(len(order))).all() else np.asarray(emb)[order]
        own_black = (sp.loc[pos['game_key'], 'own_color'].to_numpy() == 'B')
        ip = is_pass_of(e)
        nf = int(nonfinite_rows(e).sum())
        if nf:
            log(f'{f}: {nf} non-finite embedding rows (z set to 0)')
        z[at:at + c] = project(e, ip, b)
        s[at:at + c] = ply_scalars(pos, own_black, ip, b)
        own = (pos['side'] == 'own').to_numpy()
        side[at:at + c] = own.astype(np.int8)
        g = pd.DataFrame({'game_key': pos['game_key'].to_numpy(), 'own': own})
        agg = g.groupby('game_key', sort=False)['own'].agg(['size', 'sum'])
        starts = at + np.concatenate([[0], np.cumsum(agg['size'].to_numpy())[:-1]])
        rows.append(pd.DataFrame({'game_key': agg.index.to_numpy(), 'start': starts,
                                  'n_own': agg['sum'].to_numpy().astype(np.int64),
                                  'n_opp': (agg['size'] - agg['sum']).to_numpy().astype(np.int64)}))
        at += c
        log(f'{f}: {c} plies, {len(agg)} games ({at}/{n})')
    for a in (z, s, side):
        a.flush()
    del z, s, side
    ix = pd.concat(rows, ignore_index=True)
    meta = sp.reindex(ix['game_key'])
    for col in INDEX_COLS[4:]:
        ix[col] = meta[col].to_numpy() if col in meta else None
    has_pool = 'pool' in sp or (old_dir is not None and 'pool' in old_ix)
    if 'pool' in sp:
        ix['pool'] = meta['pool'].to_numpy()
    has_full = all(c in sp for c in FULL_COLS) or (old_dir is not None and all(c in old_ix for c in FULL_COLS))
    if has_full:
        for col in FULL_COLS:
            ix[col] = meta[col].to_numpy() if col in meta else np.nan
    cols = INDEX_COLS + (['pool'] if has_pool else []) + (list(FULL_COLS) if has_full else [])
    if old_dir is not None:
        old_ix = old_ix.copy()
        for col in cols:
            if col not in old_ix:
                old_ix[col] = None
        ix = pd.concat([old_ix[cols], ix[[c for c in cols if c in ix]]], ignore_index=True)
    if has_full:                                       # NaN (games extracted at step 1, old stores) -> stored counts
        for col, stored in zip(FULL_COLS, ('n_own', 'n_opp')):
            ix[col] = ix[col].fillna(ix[stored]).astype(np.int64)
    ix[cols].to_parquet(os.path.join(tmp, 'index.parquet'), index=False)
    if old_dir:
        shutil.copyfile(os.path.join(old_dir, 'basis.npz'), os.path.join(tmp, 'basis.npz'))
    else:
        save_basis(os.path.join(tmp, 'basis.npz'), b)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    log(f'wrote {out_dir}: {n} plies, {len(ix)} games' + (f' ({n_old} plies from {old_dir})' if old_dir else ''))
