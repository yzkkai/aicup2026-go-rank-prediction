"""Extraction v2: per-position HumanSL scalars for every listed profile, rank_3k trunk embeddings, and a
value/score evaluation of each game's final position. Same games and plies as A (extract.py), so rows
join A by (game_key, ply). See scripts/extract_v2.py and spec section 5.

Shard k of `run` is the file set pos-k.parquet (commit point, renamed last), emb-k.npy (float16,
(len(pos), 768) = [h_play, h_pool], row-aligned with pos), final-k.parquet and bad-k.csv.
"""
import functools
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

from .extract import PHASES, _check_spec, _sha256, _write_atomic, check_step, load_game, profile_rows
from .humansl import legal_mask

V2_VERSION = 'v2-1'
SHARD_SIZE = 2000
EMB_PROFILE = 'rank_3k'
EMB_DIM = 768
SCALARS = ('logp', 'rank', 'maxp', 'entropy', 'gap', 'win', 'score', 'lead')
_DTYPES = {'logp': np.float32, 'rank': np.int16, 'maxp': np.float16, 'entropy': np.float16,
           'gap': np.float32, 'win': np.float16, 'score': np.float16, 'lead': np.float16}
_FINAL_COLS = ['game_key', 'win_black', 'score_black', 'last_mover', 'n_moves']


def _check_profiles(names):
    if EMB_PROFILE not in names:
        raise ValueError(f'the embedding profile {EMB_PROFILE} must be in the profile list, got {names}')
    if len(set(names)) != len(names):
        raise ValueError(f'duplicate profiles in {names}')
    return profile_rows(names)                  # (2, p, 192); raises on bad names


def policy_scalars(logp, moves):
    """From masked log-policies (n, 362) and played moves (n,): log pi(played), its rank (1 = top,
    counting strictly more likely moves), max probability, entropy, log pi(played) - log pi(top)."""
    i = np.arange(len(moves))
    lp = logp[i, moves]
    top = logp.max(1)
    p = np.exp(logp)
    ent = -(p * np.where(p > 0, logp, 0.0)).sum(1)
    rank = 1 + (logp > lp[:, None]).sum(1)
    return {'logp': lp, 'rank': rank, 'maxp': np.exp(top), 'entropy': ent, 'gap': lp - top}


def _phase(plies):
    out = np.empty(len(plies), object)
    for name, lo, hi in PHASES:
        out[(plies >= lo) & (plies < hi)] = name
    return out


def _empty():
    pos = pd.DataFrame({'game_key': pd.Series([], dtype=object), 'ply': pd.Series([], dtype=np.int16),
                        'side': pd.Series([], dtype=object), 'phase': pd.Series([], dtype=object),
                        'hd': pd.Series([], dtype=np.int8)})
    final = pd.DataFrame({'game_key': pd.Series([], dtype=object), 'win_black': pd.Series([], dtype=np.float32),
                          'score_black': pd.Series([], dtype=np.float32), 'last_mover': pd.Series([], dtype=object),
                          'n_moves': pd.Series([], dtype=np.int16)})
    return pos, final


def _flush(games, names, rows_by_side, model, bad):
    """Evaluate the buffered games (dicts with key, game, plies, own_black, hd, bin, glob, final) under
    every profile; returns (pos frame, emb (n, 768) float16, final frame) for the games whose played
    moves are all legal, appending the rest to `bad`."""
    bin = np.concatenate([g['bin'] for g in games])
    glob = np.concatenate([g['glob'] for g in games])
    moves, black, play_idx, fin_idx, owner = [], [], [], [], []
    at = 0
    for gi, g in enumerate(games):
        n = len(g['plies'])
        moves.append(g['game'].moves[g['plies']].astype(np.int64))
        black.append(g['game'].colors[g['plies']] == 1)
        play_idx.append(np.arange(at, at + n))
        owner.append(np.full(n, gi))
        if g['final']:
            moves.append(np.array([-1]))
            black.append(np.array([g['game'].colors[-1] == -1]))     # the side after the last mover
            fin_idx.append(at + n)
        at += n + int(g['final'])
    moves, black = np.concatenate(moves), np.concatenate(black)
    play_idx, owner, fin_idx = np.concatenate(play_idx), np.concatenate(owner), np.array(fin_idx, np.int64)
    assert at == len(bin) == len(moves)

    pm = moves[play_idx]
    pos_black = black[play_idx]
    own = pos_black == np.array([g['own_black'] for g in games])[owner]
    sign = np.where(own, 1.0, -1.0)
    cols, emb, fin_out = {}, None, None
    illegal = np.zeros(len(play_idx), bool)
    legal = legal_mask(bin)                       # once for all profiles (main thread, GPU idle meanwhile)
    for j, name in enumerate(names):
        is_emb = name == EMB_PROFILE
        rows = rows_by_side[black.astype(int), j]
        # final rows only in the embedding profile's pass
        sel = slice(None) if is_emb else play_idx
        out = model.forward_all(bin[sel], glob[sel], rows[sel], moves[sel], embed=is_emb, legal=legal[sel])
        at_play = play_idx if is_emb else np.arange(len(play_idx))
        sc = policy_scalars(np.asarray(out['logp'], np.float32)[at_play], pm)
        illegal |= ~np.isfinite(sc['logp'])
        win = np.asarray(out['win_stm'], np.float64)
        score = np.asarray(out['score_stm'], np.float64)
        lead = np.asarray(out['lead_stm'], np.float64)
        sc['win'] = np.where(own, win[at_play], 1 - win[at_play])          # own player's perspective
        sc['score'] = sign * score[at_play]
        sc['lead'] = sign * lead[at_play]
        for s in SCALARS:
            cols[f'{name}_{s}'] = sc[s].astype(_DTYPES[s])
        if is_emb:
            emb = np.concatenate([out['h_play'][play_idx], out['h_pool'][play_idx]], axis=1).astype(np.float16)
            fb = black[fin_idx]
            fin_out = (np.where(fb, win[fin_idx], 1 - win[fin_idx]), np.where(fb, 1.0, -1.0) * score[fin_idx])

    bad_games = set(owner[illegal].tolist())
    for gi in sorted(bad_games):
        bad.append((games[gi]['key'], 'model: a played move is illegal in its position'))
    keep = ~np.isin(owner, list(bad_games))
    plies = np.concatenate([g['plies'] for g in games])
    pos = pd.DataFrame({'game_key': np.array([g['key'] for g in games], object)[owner],
                        'ply': plies.astype(np.int16), 'side': np.where(own, 'own', 'opp').astype(object),
                        'phase': _phase(plies), 'hd': np.array([g['hd'] for g in games], np.int8)[owner]})
    pos = pd.concat([pos, pd.DataFrame(cols)], axis=1)[keep].reset_index(drop=True)
    fgames = [gi for gi, g in enumerate(games) if g['final']]
    fkeep = np.array([gi not in bad_games for gi in fgames], bool)
    final = pd.DataFrame({
        'game_key': pd.Series([games[gi]['key'] for gi in fgames], dtype=object),
        'win_black': fin_out[0].astype(np.float32),
        'score_black': fin_out[1].astype(np.float32),
        'last_mover': pd.Series(['B' if games[gi]['game'].colors[-1] == 1 else 'W' for gi in fgames], dtype=object),
        'n_moves': np.array([len(games[gi]['game'].moves) for gi in fgames], np.int16)})
    return pos, emb[keep], final[fkeep].reset_index(drop=True)


def default_lookahead(workers, batch_positions):
    """Feature jobs in flight: enough that workers keep running through a GPU flush of
    `batch_positions` positions (a step-3 game gives about 40-80 rows)."""
    return max(4 * workers, batch_positions // 40)


def _extract(items, names, step, model, workers, feature_iter, bad, batch_positions, lookahead=None):
    check_step(step)
    names = list(names)
    rows_by_side = _check_profiles(names)
    if feature_iter is None:
        from .humansl import iter_features
        la = default_lookahead(workers, batch_positions) if lookahead is None else lookahead
        feature_iter = functools.partial(iter_features, lookahead=la)
    kept = []
    for r, g in items:
        if len(g.moves) == 0:
            bad.append((r['game_key'], 'load: no moves'))
        else:
            kept.append((r, g))
    items = kept
    jobs = [(g, np.arange(0, len(g.moves), step), int(r['hd']), True) for r, g in items]
    pos_parts, emb_parts, fin_parts, buf = [], [], [], []

    def flush():
        if buf:
            p, e, f = _flush(buf, names, rows_by_side, model, bad)
            pos_parts.append(p)
            emb_parts.append(e)
            fin_parts.append(f)
            buf.clear()

    seen, n_buf = 0, 0
    for (r, g), job, feats in zip(items, jobs, feature_iter(jobs, workers)):
        seen += 1
        if feats is None:
            bad.append((r['game_key'], 'features: game cannot be replayed'))
            continue
        plies = job[1]
        if len(feats[0]) not in (len(plies), len(plies) + 1):
            raise RuntimeError(f'features: {len(feats[0])} rows for {len(plies)} plies')
        buf.append({'key': r['game_key'], 'game': g, 'plies': plies, 'own_black': r['own_color'] == 'B',
                    'hd': int(r['hd']), 'bin': feats[0], 'glob': feats[1],
                    'final': len(feats[0]) == len(plies) + 1})
        n_buf += len(feats[0])
        if n_buf >= batch_positions:
            flush()
            n_buf = 0
    flush()
    if seen != len(jobs):
        raise RuntimeError(f'features: {seen} results for {len(jobs)} games')
    if pos_parts:
        pos = pd.concat(pos_parts, ignore_index=True)
        final = pd.concat(fin_parts, ignore_index=True)
    else:
        pos, final = _empty()
        for name in names:
            for s in SCALARS:
                pos[f'{name}_{s}'] = pd.Series([], dtype=_DTYPES[s])
    emb = np.concatenate(emb_parts) if emb_parts else np.zeros((0, EMB_DIM), np.float16)
    return pos, emb, final


def extract_positions(part, profiles, step, model, tables, workers=1, feature_iter=None, bad=None,
                      batch_positions=2048, lookahead=None):
    """Per-position rows of every game of the spec frame `part` (game_key, own_color, hd and sgf or
    table + game_idx), the plies of A (0, step, 2 step, ...). Returns
      pos: game_key, ply, side ('own' = the query player moved), phase, hd, and per profile p
        p_logp, p_rank, p_maxp, p_entropy, p_gap, p_win, p_score, p_lead (win/score/lead for the own player);
      emb: float16 (len(pos), 768) = [h_play, h_pool] at EMB_PROFILE, row-aligned with pos;
      final: game_key, win_black, score_black (final position, Black's view), last_mover, n_moves
        (the number of moves in the game); a game that replays only up to its last sampled ply has no final row.
    Bad games (load, replay, illegal played move) are left out and appended to the list `bad`.
    Positions of several games are batched together (about `batch_positions` per model call); with the
    default feature_iter, `lookahead` feature jobs are kept in flight (default_lookahead)."""
    bad = [] if bad is None else bad
    items = []
    for _, r in part.iterrows():
        try:
            items.append((r, load_game(r, tables)))
        except (ValueError, KeyError, IndexError) as e:
            bad.append((r['game_key'], f'load: {e}'))
    return _extract(items, profiles, step, model, workers, feature_iter, bad, batch_positions, lookahead)


def game_positions(game, own_color, hd, profiles, step, model, game_key='game', feature_iter=None, bad=None):
    """extract_positions for one Game object."""
    r = {'game_key': game_key, 'own_color': own_color, 'hd': int(hd)}
    return _extract([(r, game)], profiles, step, model, 1, feature_iter, [] if bad is None else bad, 2048)


def _save_npy_atomic(arr, path):
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _shard_paths(out, k):
    return {x: os.path.join(out, f'{x}-{k:05d}.{ext}')
            for x, ext in (('pos', 'parquet'), ('emb', 'npy'), ('final', 'parquet'), ('bad', 'csv'))}


def check_a_manifest(a_manifest, games_path, step):
    """Refuse (RuntimeError) unless A's manifest.json names the same games spec and ply step."""
    with open(a_manifest) as f:
        a = json.load(f)
    sha = _sha256(games_path)
    if a.get('games_sha256') != sha:
        raise RuntimeError(f'games spec {games_path} (sha256 {sha}) is not the one A used ({a.get("games_sha256")})')
    if a.get('ply_step') != int(step):
        raise RuntimeError(f'ply step {step} differs from A ({a.get("ply_step")})')


def run(games_path, profiles, step, out, model, workers=1, shard_size=SHARD_SIZE, feature_iter=None, log=print,
        batch_positions=2048, a_manifest=None):
    """Extract v2 rows for every game of the parquet `games_path` into `out`, resumable: a shard whose
    pos file exists is done; any other shard is recomputed and its files overwritten.
    `model` has forward_all (humansl.HumanSL). With `a_manifest` (A's manifest.json) the games spec and
    step must be A's. Returns totals {'games', 'bad', 'shards'}."""
    check_step(step)
    names = list(profiles)
    _check_profiles(names)                       # raises on bad names before any work
    if a_manifest is not None:
        check_a_manifest(a_manifest, games_path, step)
    spec = pd.read_parquet(games_path)
    _check_spec(spec)
    manifest = {'profiles': names, 'ply_step': int(step), 'games_sha256': _sha256(games_path),
                'ckpt_sha256': getattr(model, 'ckpt_sha256', None), 'shard_size': int(shard_size),
                'emb_profile': EMB_PROFILE, 'code_version': V2_VERSION}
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
        paths = _shard_paths(out, k)
        if os.path.exists(paths['pos']):
            bad_all.append(pd.read_csv(paths['bad'], keep_default_na=False))
            continue
        part = spec.iloc[k * shard_size:(k + 1) * shard_size]
        t0 = time.time()
        bad = []
        pos, emb, final = extract_positions(part, names, step, model, tables, workers, feature_iter, bad=bad,
                                            batch_positions=batch_positions)
        bad_df = pd.DataFrame(bad, columns=['game_key', 'reason'])
        tmp = paths['bad'] + '.tmp'
        bad_df.to_csv(tmp, index=False)
        os.replace(tmp, paths['bad'])
        _save_npy_atomic(emb, paths['emb'])
        _write_atomic(final, paths['final'])
        _write_atomic(pos, paths['pos'])         # last: its presence marks the shard done
        bad_all.append(bad_df)
        done += 1
        dt = max(time.time() - t0, 1e-9)
        evals = len(pos) * len(names) + len(final)
        log(f'shard {k + 1}/{n_shards}: {pos.game_key.nunique()} games, {len(bad)} bad, {len(pos)} positions, '
            f'{dt:.0f}s, {len(pos) / dt:.1f} positions/s, {evals / dt:.1f} evals/s')
    bad_df = pd.concat(bad_all, ignore_index=True) if bad_all else pd.DataFrame(columns=['game_key', 'reason'])
    bad_df.to_csv(os.path.join(out, 'bad_games.csv'), index=False)
    totals = {'games': len(spec), 'bad': len(bad_df), 'shards': n_shards}
    log(f'done: {totals["games"]} games, {totals["bad"]} bad, {n_shards} shards ({done} written now)')
    return totals


def _committed(out):
    return sorted(int(f[4:9]) for f in os.listdir(out) if f.startswith('pos-') and f.endswith('.parquet'))


PART_KEYS = ('profiles', 'ply_step', 'code_version', 'ckpt_sha256', 'emb_profile')   # must agree across parts


def read_part_manifests(parts):
    """manifest.json of every part directory; ValueError unless they agree on PART_KEYS (the games spec and
    shard size may differ: the parts are disjoint slices of one spec)."""
    mans = []
    for p in parts:
        with open(os.path.join(p, 'manifest.json')) as f:
            mans.append(json.load(f))
    for p, m in zip(parts[1:], mans[1:]):
        for k in PART_KEYS:
            if m.get(k) != mans[0].get(k):
                raise ValueError(f'{p}: manifest {k} {m.get(k)!r} differs from {parts[0]} ({mans[0].get(k)!r})')
    return mans


def check_disjoint(keys_by_part, parts):
    """ValueError when a game_key occurs in more than one part (keys_by_part: one iterable of keys per part)."""
    seen = {}
    for p, keys in zip(parts, keys_by_part):
        for k in set(keys):
            if k in seen:
                raise ValueError(f'game_key {k!r} is in more than one part ({seen[k]} and {p})')
            seen[k] = p


def combined_manifest(parts, mans):
    """One manifest for several parts: their common keys plus every part's own manifest."""
    return {**{k: mans[0].get(k) for k in PART_KEYS},
            'parts': [{'dir': str(p), 'manifest': m} for p, m in zip(parts, mans)]}


def consolidate(out, dest=None, log=print):
    """Join the committed shards of `out` (one run directory, or a list of part directories written by runs on
    disjoint slices of one games spec) into one pos.parquet (with a `row` column indexing emb, contiguous over the
    parts in list order), emb.npy and final.parquet in `dest` (local disk; free space is checked first), or return
    (pos, emb, final) in RAM when dest is None. Several parts must agree on PART_KEYS and share no game_key; their
    manifests are listed in the combined manifest.json. Returns dest when writing."""
    parts = [out] if isinstance(out, (str, os.PathLike)) else list(out)
    mans = read_part_manifests(parts)
    shards = [(p, k) for p in parts for k in _committed(p)]
    pos_parts, emb_paths, n = [], [], 0
    for p, k in shards:
        sp = _shard_paths(p, k)
        pos_parts.append(pd.read_parquet(sp['pos']))
        emb_paths.append(sp['emb'])
        shape = np.load(sp['emb'], mmap_mode='r').shape
        if shape != (len(pos_parts[-1]), EMB_DIM):
            raise RuntimeError(f'{sp["emb"]} has shape {shape}, its pos file {len(pos_parts[-1])} rows')
        n += shape[0]
    fin_parts = [pd.read_parquet(_shard_paths(p, k)['final']) for p, k in shards]
    if len(parts) > 1:
        keys = {p: set() for p in parts}
        for (p, _), x, y in zip(shards, pos_parts, fin_parts):
            keys[p] |= set(x.game_key) | set(y.game_key)
        check_disjoint([keys[p] for p in parts], parts)
    pos = pd.concat(pos_parts, ignore_index=True)
    pos['row'] = np.arange(len(pos), dtype=np.int64)
    final = pd.concat(fin_parts, ignore_index=True)
    what = f'{len(shards)} shards of {len(parts)} part(s)'
    if dest is None:
        emb = np.concatenate([np.load(f) for f in emb_paths]) if emb_paths else np.zeros((0, EMB_DIM), np.float16)
        log(f'consolidated {what}, {len(pos)} positions into RAM')
        return pos, emb, final
    os.makedirs(dest, exist_ok=True)
    need = n * EMB_DIM * 2 + sum(os.path.getsize(_shard_paths(p, k)[x]) for p, k in shards for x in ('pos', 'final'))
    free = shutil.disk_usage(dest).free
    if free < 1.1 * need + (1 << 20):
        raise OSError(f'not enough space in {dest}: need about {need / 1e9:.2f} GB, free {free / 1e9:.2f} GB')
    epath = os.path.join(dest, 'emb.npy')
    tmp = epath + '.tmp'
    emb = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(n, EMB_DIM))
    at = 0
    for f in emb_paths:
        e = np.load(f, mmap_mode='r')
        emb[at:at + len(e)] = e
        at += len(e)
    emb.flush()
    del emb
    os.replace(tmp, epath)
    _write_atomic(final, os.path.join(dest, 'final.parquet'))
    if len(parts) == 1:
        shutil.copyfile(os.path.join(parts[0], 'manifest.json'), os.path.join(dest, 'manifest.json'))
    else:
        with open(os.path.join(dest, 'manifest.json'), 'w') as f:
            json.dump(combined_manifest(parts, mans), f, indent=1)
    _write_atomic(pos, os.path.join(dest, 'pos.parquet'))
    log(f'consolidated {what}, {len(pos)} positions into {dest}')
    return dest


def load(dest):
    """(pos, emb memmap float16 (n, 768), final) written by consolidate."""
    pos = pd.read_parquet(os.path.join(dest, 'pos.parquet'))
    emb = np.load(os.path.join(dest, 'emb.npy'), mmap_mode='r')
    final = pd.read_parquet(os.path.join(dest, 'final.parquet'))
    if len(emb) != len(pos) or not (pos['row'].to_numpy() == np.arange(len(pos))).all():
        raise RuntimeError(f'{dest}: pos and emb do not line up')
    return pos, emb, final
