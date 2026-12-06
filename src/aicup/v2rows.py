"""A-format per-game rows from a v2 store (scripts/v2_to_a.py): the per-position `<p>_logp` of v2 summarised with
extract.game_row, so `train_rank.py cv/refit`, m1.game_sums and predict_rank read v2 output as if A had extracted
it at the v2 ply step. Shard by shard: one v2 pos shard in memory at a time.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

from . import extract, v2

CODE_VERSION = 'v2rows-1'
_POS_COLS = ['game_key', 'ply', 'side']


def _meta_cols(games):
    """The spec columns an A row carries (extract.extract_games: every spec column but `sgf`)."""
    return [c for c in games.columns if c != 'sgf']


def a_rows_from_pos(pos, games, profiles, step=1, final=None):
    """One A row per game of `pos` (v2 per-position rows: game_key, ply, side, `<p>_logp` for each profile), in the
    order of the spec frame `games`: the spec columns but `sgf`, n_moves, n_plies and extract.game_row of the logp.
    n_moves comes from the game's `final` row (v2 final frame: game_key, n_moves) when given, else (step 1 only) from
    the last ply. ValueError for a game not in `games`, or whose plies are not 0, step, 2 step, ... below n_moves."""
    profiles = list(profiles)
    meta = _meta_cols(games)
    out_cols = meta + ['n_moves', 'n_plies']
    if not len(pos):
        return pd.DataFrame(columns=out_cols)
    spec = games.set_index('game_key', drop=False)
    keys = pos['game_key'].to_numpy()
    unknown = pd.Index(pd.unique(keys)).difference(spec.index)
    if len(unknown):
        raise ValueError(f'{len(unknown)} games of the v2 rows are not in the games spec, e.g. {list(unknown[:3])}')
    n_final = {} if final is None else dict(zip(final['game_key'], final['n_moves'].astype(int)))
    ply = pos['ply'].to_numpy(np.int64)
    order = np.lexsort((ply, keys))
    keys, ply = keys[order], ply[order]
    own = (pos['side'].to_numpy() == 'own')[order]
    logp = pos[[f'{p}_logp' for p in profiles]].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    built = {}
    for a, b in zip(starts, ends):
        k = keys[a]
        r = spec.loc[k]
        plies = ply[a:b]
        if k in n_final:
            n_moves = n_final[k]
        elif step == 1:
            n_moves = int(plies[-1]) + 1
        else:
            raise ValueError(f'game {k!r}: no final row to give n_moves at ply step {step}')
        if not np.array_equal(plies, np.arange(0, n_moves, step)):
            src = 'its final row' if k in n_final else 'the last ply'
            raise ValueError(f'game {k!r}: plies are not 0, {step}, ... below n_moves {n_moves} (from {src})')
        own_black = r['own_color'] == 'B'
        row = {c: r[c] for c in meta}
        row.update(n_moves=n_moves, n_plies=len(plies))
        row.update(extract.game_row(logp[a:b], plies, own[a:b] == own_black, own_black, profiles))
        built[k] = row
    return pd.DataFrame([built[k] for k in games['game_key'] if k in built])


def _read_bad(path):
    return pd.read_csv(path, keep_default_na=False) if os.path.exists(path) else pd.DataFrame(columns=['game_key', 'reason'])


def v2_to_a(parts, specs, out, allow_partial=False, log=print):
    """A-format shards in `out` (shard-NNNNN.parquet, bad-NNNNN.csv, bad_games.csv, manifest.json) from the committed
    shards of the v2 part directories `parts` (disjoint slices of one games spec, runs that agree on profiles, ply
    step, code version and checkpoint). `specs`: one combined spec, or one spec per part (each must be the spec its
    part's manifest names). Every spec game must be in a committed shard (as a row or as bad) unless allow_partial;
    no part may hold a game of another or a game missing from the specs. Everything is checked before anything is
    written. Returns totals {'games', 'rows', 'bad', 'missing', 'shards'}."""
    parts, specs = [str(p) for p in parts], [str(s) for s in specs]
    mans = v2.read_part_manifests(parts)
    profiles, step = list(mans[0]['profiles']), int(mans[0]['ply_step'])
    shas = [extract._sha256(s) for s in specs]
    if len(specs) == len(parts):
        for p, m, s, h in zip(parts, mans, specs, shas):
            if m.get('games_sha256') != h:
                raise ValueError(f'{p}: manifest games_sha256 {m.get("games_sha256")} is not that of {s} ({h})')
    elif len(specs) != 1:
        raise ValueError(f'give one combined games spec or one per part ({len(parts)} parts, {len(specs)} specs)')
    spec = pd.concat([pd.read_parquet(s) for s in specs], ignore_index=True)
    extract._check_spec(spec)

    shards = [(p, k) for p in parts for k in v2._committed(p)]
    seen = {p: set() for p in parts}
    bad = {}
    for p, k in shards:
        sp = v2._shard_paths(p, k)
        bad[(p, k)] = _read_bad(sp['bad'])
        seen[p] |= set(pd.read_parquet(sp['pos'], columns=['game_key']).game_key) | set(bad[(p, k)].game_key)
    v2.check_disjoint([seen[p] for p in parts], parts)
    covered = set().union(*seen.values())
    foreign = covered - set(spec.game_key)
    if foreign:
        raise ValueError(f'{len(foreign)} games of the parts are not in the games spec, e.g. {sorted(foreign)[:3]}')
    missing = spec.game_key[~spec.game_key.isin(covered)]
    if len(missing):
        msg = f'{len(missing)} spec games are missing (in no committed shard, not bad), e.g. {missing.tolist()[:3]}'
        if not allow_partial:
            raise ValueError(msg + '; wait for the extraction or pass allow_partial')
        log(msg)

    os.makedirs(out, exist_ok=True)
    old = [f for f in os.listdir(out) if f.startswith(('shard-', 'bad-')) or f == 'manifest.json']
    if old:
        raise RuntimeError(f'{out} already holds output ({old[:3]}); use a new --out')
    n_rows, bad_all = 0, []
    for i, (p, k) in enumerate(shards):
        sp = v2._shard_paths(p, k)
        pos = pd.read_parquet(sp['pos'], columns=_POS_COLS + [f'{q}_logp' for q in profiles])
        final = pd.read_parquet(sp['final'], columns=['game_key', 'n_moves'])
        rows = a_rows_from_pos(pos, spec[spec.game_key.isin(set(pos.game_key))], profiles, step, final)
        bad[(p, k)].to_csv(os.path.join(out, f'bad-{i:05d}.csv'), index=False)
        extract._write_atomic(rows, os.path.join(out, f'shard-{i:05d}.parquet'))
        bad_all.append(bad[(p, k)])
        n_rows += len(rows)
        log(f'shard {i + 1}/{len(shards)} ({os.path.basename(p)} pos-{k:05d}): {len(rows)} games, {len(bad[(p, k)])} bad')
    bad_df = pd.concat(bad_all, ignore_index=True) if bad_all else pd.DataFrame(columns=['game_key', 'reason'])
    bad_df.to_csv(os.path.join(out, 'bad_games.csv'), index=False)
    sha = shas[0] if len(shas) == 1 else hashlib.sha256(','.join(shas).encode()).hexdigest()
    man = {'profiles': profiles, 'ply_step': step, 'games_sha256': sha, 'code_version': CODE_VERSION,
           'games_specs': [{'path': os.path.abspath(s), 'sha256': h} for s, h in zip(specs, shas)],
           'missing': int(len(missing)), 'parts': v2.combined_manifest(parts, mans)['parts']}
    tmp = os.path.join(out, 'manifest.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(tmp, os.path.join(out, 'manifest.json'))
    totals = {'games': int(len(spec)), 'rows': int(n_rows), 'bad': int(len(bad_df)), 'missing': int(len(missing)),
              'shards': len(shards)}
    log(f'done: {totals}')
    return totals
