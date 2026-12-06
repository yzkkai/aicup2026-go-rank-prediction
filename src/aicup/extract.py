"""Per-game HumanSL likelihood features: sample plies, score the played moves under rank profiles,
summarise per side and phase, write resumable parquet shards. See scripts/extract_likelihoods.py."""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

from .sgf import parse

CODE_VERSION = 'extract-1'
SHARD_SIZE = 2000
PHASES = (('p0', 0, 50), ('p1', 50, 150), ('p2', 150, 10 ** 9))
_PROFILE_RE = re.compile(r'(rank|preaz|fox)_(\d+[dk])(?:_(\d+[dk]))?')


def parse_profile(name):
    """'rank_5d' -> ('rank', '5d', '5d'); 'rank_3d_5k' -> ('rank', '3d', '5k') (Black 3d, White 5k).
    Raises ValueError for anything else, including unknown ranks."""
    from .humansl import _FAMILIES, _RANKS
    m = _PROFILE_RE.fullmatch(name)
    if not m or m[1] not in _FAMILIES:
        raise ValueError(f'bad profile name {name!r}')
    b, w = m[2], m[3] or m[2]
    if b not in _RANKS or w not in _RANKS:
        raise ValueError(f'bad profile name {name!r}: unknown rank')
    return m[1], b, w


def profile_rows(names):
    """(2, n_profiles, 192) metadata rows; index 0 = White to move, 1 = Black to move."""
    from .humansl import profile_row
    specs = [parse_profile(n) for n in names]
    return np.array([[profile_row(f, b, w, nb) for f, b, w in specs] for nb in (False, True)],
                    np.float32)


def check_step(step):
    if int(step) != step or step < 1 or step % 2 == 0:
        raise ValueError(f'ply step must be a positive odd integer (both colours get sampled), got {step}')


def game_row(logp, plies, black_moves, own_is_black, names):
    """Summaries of logp (n, n_profiles) at `plies`; black_moves[i] says Black played ply i.
    Columns `<own|opp>_<p0|p1|p2>_<mean|median|std>_<profile>` and, for adjacent profiles a, b,
    `..._margin_<a>__<b>` = mean of logp[:, b] - logp[:, a]. An empty side-phase gives NaN."""
    logp = np.asarray(logp, np.float64)
    plies = np.asarray(plies)
    black_moves = np.asarray(black_moves, bool)
    out = {}
    for side, mask in (('own', black_moves == bool(own_is_black)), ('opp', black_moves != bool(own_is_black))):
        for phase, lo, hi in PHASES:
            x = logp[mask & (plies >= lo) & (plies < hi)]
            for j, name in enumerate(names):
                has = len(x) > 0
                out[f'{side}_{phase}_mean_{name}'] = x[:, j].mean() if has else np.nan
                out[f'{side}_{phase}_median_{name}'] = np.median(x[:, j]) if has else np.nan
                out[f'{side}_{phase}_std_{name}'] = x[:, j].std() if has else np.nan
            for a, b in zip(names, names[1:]):
                d = x[:, names.index(b)] - x[:, names.index(a)]
                out[f'{side}_{phase}_margin_{a}__{b}'] = d.mean() if len(x) else np.nan
    return out


def load_game(row, tables):
    """Game of one spec row: `sgf` inline, or `table` + `game_idx` into `tables` (a dict name ->
    (meta, MoveStore), filled on demand by store.load_table). Raises ValueError for a bad game."""
    hd = int(row['hd'])
    sgf = row.get('sgf') if hasattr(row, 'get') else None
    if isinstance(sgf, str) and sgf:
        g = parse(sgf)
        g.hd = hd
        return g
    name = row['table']
    if name not in tables:
        from .store import load_table
        tables[name] = load_table(name)
    return tables[name][1].game_obj(int(row['game_idx']), hd)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(df, path):
    tmp = f'{path}.tmp'
    df.to_parquet(tmp)
    os.replace(tmp, path)


def _check_spec(spec):
    need = {'game_key', 'own_color', 'hd'}
    if not need <= set(spec.columns):
        raise ValueError(f'games spec lacks columns {sorted(need - set(spec.columns))}')
    if not ({'sgf'} <= set(spec.columns) or {'table', 'game_idx'} <= set(spec.columns)):
        raise ValueError('games spec needs `sgf` or `table` + `game_idx`')
    if spec.game_key.duplicated().any():
        raise ValueError('game_key is not unique')
    if not spec.own_color.isin(['B', 'W']).all():
        raise ValueError("own_color must be 'B' or 'W'")


def extract_games(part, names, rows_by_side, step, model, tables, workers=1, feature_iter=None):
    """Features of every game of the spec frame `part` (the per-game loop of `run`, also used for test
    queries). Returns (rows, bad): one dict per good game (spec columns but `sgf`, n_moves, n_plies,
    game_row columns) and (game_key, reason) for each bad one. RuntimeError if `feature_iter` yields
    fewer results than jobs."""
    if feature_iter is None:
        from .humansl import iter_features as feature_iter
    rows, bad, jobs, meta = [], [], [], []
    for _, r in part.iterrows():
        try:
            g = load_game(r, tables)
            plies = np.arange(0, len(g.moves), step)
        except (ValueError, KeyError, IndexError) as e:
            bad.append((r.game_key, f'load: {e}'))
            continue
        jobs.append((g, plies, int(r['hd'])))
        meta.append(r)
    seen = 0
    for r, (g, plies, _), feats in zip(meta, jobs, feature_iter(jobs, workers)):
        seen += 1
        if feats is None:
            bad.append((r.game_key, 'features: game cannot be replayed'))
            continue
        black = g.colors[plies] == 1
        prof = rows_by_side[black.astype(int)].astype(np.float32)   # (n, p, 192)
        try:
            logp = model.move_logp(feats[0], feats[1], g.moves[plies].astype(np.int64), prof)
        except ValueError as e:
            bad.append((r.game_key, f'model: {e}'))
            continue
        row = {c: r[c] for c in part.columns if c != 'sgf'}
        row.update(n_moves=len(g.moves), n_plies=len(plies))
        row.update(game_row(logp, plies, black, r.own_color == 'B', names))
        rows.append(row)
    if seen != len(jobs):
        raise RuntimeError(f'features: {seen} results for {len(jobs)} games')
    return rows, bad


def run(games_path, profiles, step, out, model, workers=1, shard_size=SHARD_SIZE, feature_iter=None,
        log=print):
    """Extract features for every game of the parquet `games_path` into `out`/shard-NNNNN.parquet.
    `model` has move_logp(bin, glob, moves, profile_rows). Returns totals {'games', 'bad', 'shards'}."""
    check_step(step)
    names = list(profiles)
    rows_by_side = profile_rows(names)            # raises on bad names before any work
    spec = pd.read_parquet(games_path)
    _check_spec(spec)
    manifest = {'profiles': names, 'ply_step': int(step), 'games_sha256': _sha256(games_path),
                'shard_size': int(shard_size), 'code_version': CODE_VERSION}
    os.makedirs(out, exist_ok=True)
    mpath = os.path.join(out, 'manifest.json')
    if os.path.exists(mpath):
        with open(mpath) as f:
            old = json.load(f)
        if old != manifest:
            raise RuntimeError(f'{out} holds output of a different run ({old} vs {manifest}); use a new --out')
    else:
        tmp = mpath + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(manifest, f, indent=1)
        os.replace(tmp, mpath)

    tables, bad_all, done = {}, [], 0
    n_shards = -(-len(spec) // shard_size)
    for k in range(n_shards):
        shard = os.path.join(out, f'shard-{k:05d}.parquet')
        badf = os.path.join(out, f'bad-{k:05d}.csv')
        if os.path.exists(shard):
            bad_all.append(pd.read_csv(badf, keep_default_na=False))
            continue
        part = spec.iloc[k * shard_size:(k + 1) * shard_size]
        rows, bad = extract_games(part, names, rows_by_side, step, model, tables, workers, feature_iter)
        cols = [c for c in part.columns if c != 'sgf']
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols + ['n_moves', 'n_plies'])
        pd.DataFrame(bad, columns=['game_key', 'reason']).to_csv(badf, index=False)
        _write_atomic(df, shard)                  # written last: its presence marks the shard done
        bad_all.append(pd.DataFrame(bad, columns=['game_key', 'reason']))
        done += 1
        log(f'shard {k + 1}/{n_shards}: {len(df)} games, {len(bad)} bad')
    bad_df = pd.concat(bad_all, ignore_index=True) if bad_all else pd.DataFrame(columns=['game_key', 'reason'])
    bad_df.to_csv(os.path.join(out, 'bad_games.csv'), index=False)
    totals = {'games': len(spec), 'bad': len(bad_df), 'shards': n_shards}
    log(f'done: {totals["games"]} games, {totals["bad"]} bad, {n_shards} shards ({done} written now)')
    return totals
