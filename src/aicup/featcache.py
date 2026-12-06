"""Feature cache: KataGo network inputs of every sampled position, computed once, read many times.

`write` shards `out/shard-NNNNN.npz` (shard k = games k*shard_size .. of the spec, committed by atomic
rename, so a rerun skips committed shards) plus `games.parquet`, `bad.csv`, `manifest.json`.
`iter_batches` streams positions back with labels. See scripts/cache_features.py.

Per shard arrays, one row per position: bin (n,22,19,19) uint8, glob (n,19) float32, move (n,) int16
(0..361), own (n,) bool (the query player moves), game (n,) int32 and ply (n,) int16. `game` is the row of
`games.parquet`, which holds one row per spec row in spec order (so row == spec row); `ok` is False for a
game that failed to load or replay, and such a game has no positions (its reason is in bad.csv).
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

from .humansl import legal_mask
from .extract import _check_spec, _write_atomic, check_step, load_game
from .metrics import LEVELS

SHARD_SIZE = 500
KEYS = ('bin', 'glob', 'move', 'own', 'game', 'ply')


def spec_sha256(spec):
    """Digest of the whole spec frame (values and column names)."""
    h = hashlib.sha256()
    h.update(','.join(map(str, spec.columns)).encode())
    h.update(pd.util.hash_pandas_object(spec.reset_index(drop=True), index=True).to_numpy().tobytes())
    return h.hexdigest()


def _class_index(spec):
    """Class index in LEVELS order per spec row: from `rank` (or an integer `y`), -1 when unlabelled."""
    if 'y' in spec.columns:
        raw = spec['y']
        num = pd.to_numeric(raw, errors='coerce')
        if (num.isna() & raw.notna()).any() or (num.notna() & ((num % 1 != 0) | (num < -1) | (num >= len(LEVELS)))).any():
            raise ValueError(f'spec y must be an integer in -1..{len(LEVELS) - 1} (or null)')
        y = num.fillna(-1)
    elif 'rank' in spec.columns:
        y = spec['rank'].map({r: i for i, r in enumerate(LEVELS)})
        if spec['rank'].notna().any() and y[spec['rank'].notna()].isna().any():
            raise ValueError('spec has a rank outside metrics.LEVELS')
        y = y.fillna(-1)
    else:
        y = pd.Series(-1, index=spec.index)
    return y.to_numpy().astype(np.int16)


def _save_npz_atomic(path, **arrays):
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _write_json_atomic(obj, path):
    tmp = f'{path}.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _shard_path(out, k):
    return os.path.join(out, f'shard-{k:05d}.npz')


def _empty_shard(n_games):
    return dict(bin=np.zeros((0, 22, 19, 19), np.uint8), glob=np.zeros((0, 19), np.float32),
                move=np.zeros(0, np.int16), own=np.zeros(0, bool), game=np.zeros(0, np.int32),
                ply=np.zeros(0, np.int16), n_moves=np.zeros(n_games, np.int32), ok=np.zeros(n_games, bool))


def _build_shard(spec, lo, hi, step, workers, tables, feature_iter):
    """Arrays of spec rows lo..hi and a list of (game_key, reason) for the bad ones."""
    if feature_iter is None:
        import functools

        from .humansl import iter_features
        feature_iter = functools.partial(iter_features, lookahead=4 * workers)
    out = _empty_shard(hi - lo)
    bad, jobs, meta = [], [], []
    for i in range(lo, hi):
        r = spec.iloc[i]
        try:
            g = load_game(r, tables)
            if len(g.moves) == 0:
                raise ValueError('no moves')
        except (ValueError, KeyError, IndexError) as e:
            bad.append((r.game_key, f'load: {e}'))
            continue
        out['n_moves'][i - lo] = len(g.moves)
        jobs.append((g, np.arange(0, len(g.moves), step), int(r['hd'])))
        meta.append((i, r))
    parts = {k: [] for k in KEYS}
    seen = 0
    for (i, r), (g, plies, _), feats in zip(meta, jobs, feature_iter(jobs, workers)):
        seen += 1
        if feats is None:
            bad.append((r.game_key, 'features: game cannot be replayed'))
            continue
        if len(feats[0]) != len(plies) or len(feats[1]) != len(plies):
            raise RuntimeError(f'features: {len(feats[0])} rows for {len(plies)} plies')
        mv = g.moves[plies].astype(np.int64)
        if not legal_mask(np.asarray(feats[0], np.uint8))[np.arange(len(plies)), mv].all():
            bad.append((r.game_key, 'model: a played move is illegal in its position'))
            continue
        mine = 1 if r.own_color == 'B' else -1
        out['ok'][i - lo] = True
        parts['bin'].append(np.asarray(feats[0], np.uint8))
        parts['glob'].append(np.asarray(feats[1], np.float32))
        parts['move'].append(g.moves[plies].astype(np.int16))
        parts['own'].append(g.colors[plies] == mine)
        parts['game'].append(np.full(len(plies), i, np.int32))
        parts['ply'].append(plies.astype(np.int16))
    if seen != len(jobs):
        raise RuntimeError(f'features: {seen} results for {len(jobs)} games')
    for k in KEYS:
        if parts[k]:
            out[k] = np.concatenate(parts[k])
    return out, bad


def write(games_spec, out, step, workers, shard_size=SHARD_SIZE, log=print, feature_iter=None):
    """Cache the positions 0, step, 2 step, ... of every game of `games_spec` (game_key, own_color, hd and
    `sgf` or `table` + `game_idx`; optional player_id, rank/y) into `out`. Resumable: committed shards are
    kept, and a different spec/step/shard_size in `out` raises RuntimeError. Returns nothing."""
    check_step(step)
    spec = games_spec.reset_index(drop=True)
    _check_spec(spec)
    manifest = {'step': int(step), 'spec_sha256': spec_sha256(spec), 'shard_size': int(shard_size)}
    os.makedirs(out, exist_ok=True)
    mpath = os.path.join(out, 'manifest.json')
    if os.path.exists(mpath):
        with open(mpath) as f:
            old = json.load(f)
        if {k: old.get(k) for k in manifest} != manifest:
            raise RuntimeError(f'{out} holds a different cache ({old} vs {manifest}); use a new out')
    else:
        if any(f.startswith('shard-') for f in os.listdir(out)):
            raise RuntimeError(f'{out} has shards but no manifest.json; refusing to reuse them, use a new out')
        _write_json_atomic(dict(manifest, n_positions=None), mpath)

    tables, bad_all, n_moves, ok, n_pos, done = {}, [], [], [], 0, 0
    n_shards = -(-len(spec) // shard_size)
    for k in range(n_shards):
        lo, hi = k * shard_size, min((k + 1) * shard_size, len(spec))
        path, badf = _shard_path(out, k), os.path.join(out, f'bad-{k:05d}.csv')
        if os.path.exists(path):
            with np.load(path) as z:
                n_moves.append(z['n_moves'])
                ok.append(z['ok'])
                n_pos += len(z['move'])
            bad_all.append(pd.read_csv(badf, keep_default_na=False))
            continue
        arrays, bad = _build_shard(spec, lo, hi, step, workers, tables, feature_iter)
        bad_df = pd.DataFrame(bad, columns=['game_key', 'reason'])
        bad_df.to_csv(badf, index=False)
        _save_npz_atomic(path, **arrays)            # written last: its presence marks the shard done
        n_moves.append(arrays['n_moves'])
        ok.append(arrays['ok'])
        bad_all.append(bad_df)
        n_pos += len(arrays['move'])
        done += 1
        log(f'shard {k + 1}/{n_shards}: {int(arrays["ok"].sum())} games, {len(bad)} bad, '
            f'{len(arrays["move"])} positions')
    games = pd.DataFrame({'game_key': spec.game_key,
                          'player_id': spec['player_id'] if 'player_id' in spec else spec.game_key,
                          'y': _class_index(spec), 'own_color': spec.own_color, 'hd': spec['hd'].astype(int),
                          'n_moves': np.concatenate(n_moves) if n_moves else np.zeros(0, np.int32),
                          'ok': np.concatenate(ok) if ok else np.zeros(0, bool)})
    _write_atomic(games, os.path.join(out, 'games.parquet'))
    bad_df = pd.concat(bad_all, ignore_index=True) if bad_all else pd.DataFrame(columns=['game_key', 'reason'])
    bad_df.to_csv(os.path.join(out, 'bad.csv'), index=False)
    _write_json_atomic(dict(manifest, n_positions=int(n_pos)), mpath)
    log(f'done: {len(spec)} games, {len(bad_df)} bad, {n_pos} positions, {n_shards} shards ({done} written now)')


def _check_complete(cache_dir, n_shards, n_games):
    mpath = os.path.join(cache_dir, 'manifest.json')
    if not os.path.exists(mpath):
        raise RuntimeError(f'{cache_dir} has no manifest.json (incomplete cache; allow_partial=True to read anyway)')
    with open(mpath) as f:
        man = json.load(f)
    want = -(-n_games // man['shard_size'])
    if man.get('n_positions') is None or n_shards != want:
        raise RuntimeError(f'{cache_dir} is incomplete: {n_shards} of {want} shards, '
                           f'n_positions={man.get("n_positions")} (allow_partial=True to read anyway)')
    total = 0
    for k in range(n_shards):
        with np.load(_shard_path(cache_dir, k)) as z:
            total += len(z['move'])
    if total != man['n_positions']:
        raise RuntimeError(f'{cache_dir}: shards hold {total} positions, manifest says {man["n_positions"]}')


def iter_batches(cache_dir, batch, side=None, players=None, shuffle_seed=None, ply_step=1, mix_shards=4,
                 allow_partial=False):
    """Yield dicts of up to `batch` positions: bin, glob, move, own, game, ply plus y (class index, -1
    unlabelled), hd, own_black (bool) and player_id (object array) per position. `side` 'own'/'opp' keeps
    the query player's / the opponent's moves, `players` a collection of player ids, `ply_step` (odd) the
    plies divisible by it. With `shuffle_seed` the shard order is shuffled and `mix_shards` shards at a time
    are pooled and shuffled together (so a rank-ordered cache still gives mixed-class batches); the last
    batch may be short. An incomplete cache (no manifest n_positions, a missing shard or a count mismatch)
    raises RuntimeError unless `allow_partial`."""
    check_step(ply_step)
    if side not in (None, 'own', 'opp'):
        raise ValueError(f"side must be None, 'own' or 'opp', got {side!r}")
    games = pd.read_parquet(os.path.join(cache_dir, 'games.parquet'))
    g_y, g_hd = games['y'].to_numpy(), games['hd'].to_numpy()
    g_black, g_pid = (games.own_color == 'B').to_numpy(), games['player_id'].to_numpy(object)
    g_in = np.ones(len(games), bool)
    n_shards = len([f for f in os.listdir(cache_dir) if f.startswith('shard-') and f.endswith('.npz')])
    if not allow_partial:
        _check_complete(cache_dir, n_shards, len(games))
    if players is not None:
        want = {str(p) for p in players}
        have = set(games['player_id'].astype(str))
        if want - have:
            raise ValueError(f'players not in the cache: {sorted(want - have)[:5]}')
        g_in = games['player_id'].astype(str).isin(want).to_numpy()
    rng = None if shuffle_seed is None else np.random.default_rng(shuffle_seed)
    order = np.arange(n_shards) if rng is None else rng.permutation(n_shards)
    carry = None
    group = 1 if rng is None else max(int(mix_shards), 1)
    for g0 in range(0, len(order), group):
        parts = []
        for k in order[g0:g0 + group]:
            with np.load(_shard_path(cache_dir, int(k))) as z:
                d = {key: z[key] for key in KEYS}
            keep = g_in[d['game']] & (d['ply'] % ply_step == 0)
            if side is not None:
                keep &= d['own'] if side == 'own' else ~d['own']
            parts.append({key: v[keep] for key, v in d.items()})
        d = {key: np.concatenate([p[key] for p in parts]) for key in KEYS}
        if len(d['move']) == 0:
            continue
        if rng is not None:
            perm = rng.permutation(len(d['move']))
            d = {key: v[perm] for key, v in d.items()}
        d.update(y=g_y[d['game']], hd=g_hd[d['game']], own_black=g_black[d['game']], player_id=g_pid[d['game']])
        carry = d if carry is None else {key: np.concatenate([carry[key], d[key]]) for key in d}
        while len(carry['move']) >= batch:
            yield {key: v[:batch] for key, v in carry.items()}
            carry = {key: v[batch:] for key, v in carry.items()}
    if carry is not None and len(carry['move']):
        yield carry


def token_spec(train, exclude_players, n_players, games_per_player, seed, fill_short=False):
    """Games spec for token training: `n_players` players (balanced over the ranks, a remainder going to
    randomly chosen ranks) not in `exclude_players`, each with `games_per_player` random HD 0/1 games of one
    colour (drawn at random among the colours with enough games). Players need one rank in `train`
    (player_id, rank, color, hd; row position = MoveStore game_idx). Returns (spec, players); spec columns
    follow scripts/killtest_rank.py, game_key is 'train:<game_idx>'. fill_short: a rank with too few eligible
    players takes all of them and the shortfall goes, one player at a time, to the rank with the fewest wanted
    players that still has spare ones (ties in a seeded random order); ValueError only if the total is short."""
    rng = np.random.default_rng(seed)
    t = train[['player_id', 'rank', 'color', 'hd']].reset_index(drop=True)
    t['game_idx'] = np.arange(len(t))
    ok = t[t.hd.isin([0, 1]) & ~t.player_id.isin(set(exclude_players))]
    size = ok.groupby(['player_id', 'color']).size()
    size = size[size >= games_per_player].reset_index()[['player_id', 'color']]
    base, extra = divmod(n_players, len(LEVELS))
    want = dict.fromkeys(LEVELS, base)
    for r in rng.choice(LEVELS, extra, replace=False):
        want[r] += 1
    cands = {}
    for rank in LEVELS:
        pids = set(ok[ok['rank'] == rank].player_id)
        cands[rank] = {p: sorted(g.color.tolist()) for p, g in size[size.player_id.isin(pids)].groupby('player_id')}
    if fill_short:
        short = sum(max(0, want[r] - len(cands[r])) for r in LEVELS)
        for r in LEVELS:
            want[r] = min(want[r], len(cands[r]))
        order = {r: i for i, r in enumerate(rng.permutation(LEVELS))} if short else {}
        for _ in range(short):
            spare = [r for r in LEVELS if len(cands[r]) > want[r]]
            if not spare:
                raise ValueError(f'only {sum(want.values())} eligible players in all, need {n_players}')
            want[min(spare, key=lambda r: (want[r], order[r]))] += 1
    spec, plist = [], []
    for rank in LEVELS:
        cand = cands[rank]
        names = sorted(cand)
        if len(names) < want[rank]:
            raise ValueError(f'rank {rank}: only {len(names)} eligible players, need {want[rank]}')
        for p in rng.choice(names, want[rank], replace=False):
            col = cand[p][rng.integers(len(cand[p]))]
            g = ok[(ok.player_id == p) & (ok.color == col)]
            g = g.iloc[np.sort(rng.choice(len(g), games_per_player, replace=False))]
            spec.append(pd.DataFrame({'table': 'train', 'game_idx': g.game_idx.to_numpy(),
                                      'game_key': ('train:' + g.game_idx.astype(str)).to_numpy(),
                                      'own_color': col, 'hd': g.hd.to_numpy(), 'player_id': p, 'rank': rank}))
            plist.append({'player_id': p, 'rank': rank, 'own_color': col, 'n_games': games_per_player})
    out = pd.concat(spec, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)      # shards must mix the ranks
    return out, pd.DataFrame(plist)


def check_no_players(cache_dirs, player_files):
    """ValueError if a game of any cache (its games.parquet) belongs to a player listed in `player_files` (parquet
    files with player_id, e.g. the kill-test runs/killtest/games.parquet, the make_token_spec --exclude-players
    format). FileNotFoundError for a missing list: the guard never passes silently."""
    banned = set()
    for f in player_files:
        if not os.path.exists(f):
            raise FileNotFoundError(f'kill-test player list not found: {f}')
        banned |= set(pd.read_parquet(f, columns=['player_id']).player_id.astype(str))
    for c in cache_dirs:
        ids = set(pd.read_parquet(os.path.join(c, 'games.parquet'), columns=['player_id']).player_id.astype(str))
        hit = sorted(ids & banned)
        if hit:
            raise ValueError(f'{c}: {len(hit)} kill-test player(s) in the training cache, e.g. {hit[:5]}; token and '
                             f'style training must never see them (spec 5.4)')


KILLTEST_LISTS = ('runs/killtest/games.parquet',)


def killtest_guard(cache_arg, lists_arg, root):
    """The --killtest-players guard of train_tokens.py / train_style.py: SystemExit when a cache (comma list) holds a
    kill-test player. lists_arg: comma-separated parquet files with player_id; default (None/''): the first of
    KILLTEST_LISTS that exists (relative ones under `root` first); none found is an error (fails closed)."""
    if lists_arg:
        lists = [p for p in lists_arg.split(',') if p]
    else:
        cand = [p if os.path.isabs(p) else os.path.join(root, p) for p in KILLTEST_LISTS]
        lists = [next((p for p in cand if os.path.exists(p)), cand[0])]
    try:
        check_no_players([c for c in cache_arg.split(',') if c], lists)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f'refusing to train: {e} (--killtest-players)')
