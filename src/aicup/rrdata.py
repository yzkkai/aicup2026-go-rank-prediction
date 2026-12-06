"""Room-reader data helpers.

full_side_counts: per-side move counts over ALL moves of a replayed game, whatever ply step its positions were
extracted at. At ply step 1 they equal the per-side counts stored in the AEN index (n_own, n_opp); at step 3 the
stored counts are about a third of them.
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import aen, aenstore, extract, rrprepass
from .featcache import _shard_path
from .metrics import LEVELS


def full_side_counts(spec, tables):
    """DataFrame[game_key, n_own_full, n_opp_full] (int64), rows in spec order. own = the spec row's own_color;
    moves are those of extract.load_game (passes excluded); `tables` as for extract.load_game."""
    keys, own_n, opp_n = [], [], []
    for _, r in spec.iterrows():
        g = extract.load_game(r, tables)
        own = np.asarray(g.colors) == (1 if r['own_color'] == 'B' else -1)
        keys.append(r['game_key'])
        own_n.append(int(own.sum()))
        opp_n.append(int(len(own) - own.sum()))
    return pd.DataFrame({'game_key': keys, 'n_own_full': np.array(own_n, np.int64),
                         'n_opp_full': np.array(opp_n, np.int64)})


# ---- game table ---------------------------------------------------------------------------------------------

PASS = rrprepass.PASS


def scalars10(lp, entropy, gap, hd, own_black, own, is_pass, basis):
    """(n, 10) float32: the t0t1 scalars (aenstore.SCALARS[:10]) standardised with the basis, built from the pre-pass
    outputs. Win / lead / ply / phase are not available (NaN, 0, 'p0') and are not part of the 10."""
    lp = np.asarray(lp)
    n = len(lp)
    pos = {f'{p}_logp': lp[:, j] for j, p in enumerate(aenstore.PROFILES)}
    pos.update({f'{aenstore.REF}_entropy': np.asarray(entropy), f'{aenstore.REF}_gap': np.asarray(gap),
                f'{aenstore.REF}_win': np.full(n, np.nan), f'{aenstore.REF}_lead': np.full(n, np.nan),
                'hd': np.asarray(hd), 'ply': np.zeros(n), 'phase': np.full(n, 'p0', object),
                'side': np.where(np.asarray(own, bool), 'own', 'opp')})
    return aenstore.ply_scalars(pd.DataFrame(pos), own_black, is_pass, basis)[:, :10]


@dataclass
class Batch:
    """Positions of a set of games. rows index the GameTable arrays (sorted ascending); side 1 own / 0 opp; game_of
    is local (position in the `game_ilocs` passed); n_true / n_stored are (G, 2) float32 (own, opp)."""
    rows: np.ndarray
    side: np.ndarray
    game_of: np.ndarray
    n_true: np.ndarray
    n_stored: np.ndarray


class _Prep(aen.Prep):
    """aen.Prep over the table's own arrays (store = {'side': own as int})."""


class GameTable:
    """Positions of the ok games of a featcache dir joined with the frozen pre-pass, in game order.
    Arrays (one row per position of an ok game): bin (n,22,19,19) uint8 or None, glob, move, own, h (n,384) f16,
    s (n,10) f32, is_pass. `index` has one row per ok game in the aen.Prep layout (+ start); `start[g]` is the
    first row of game g, and rows of a game are contiguous."""

    def __init__(self, arrays, index):
        for k, v in arrays.items():
            setattr(self, k, v)
        self.index = index.reset_index(drop=True)
        side = self.own.astype(np.int64)
        self._prep = _Prep({'side': side}, self.index)
        p = self._prep
        self.n, self.n_true_side, self.start = p.n, p.n_true, p.start

    @classmethod
    def from_cache(cls, cache_dir, prepass_dir, basis, counts=None, load_bin=True):
        """counts: DataFrame[game_key, n_own_full, n_opp_full] (full_side_counts); required unless the cache manifest
        says ply step 1 (then the full counts are the stored ones); ValueError otherwise. load_bin=False leaves bin out of RAM."""
        if counts is None:
            mpath = os.path.join(cache_dir, 'manifest.json')
            step = json.load(open(mpath)).get('step') if os.path.exists(mpath) else None
            if step != 1:
                raise ValueError(f'{cache_dir}: ply step is {step}; stored counts are only the full counts at step 1, '
                                 'pass counts=full_side_counts(...)')
        games = pd.read_parquet(os.path.join(cache_dir, 'games.parquet'))
        ok = games['ok'].to_numpy(bool)
        keys = ('glob', 'move', 'own', 'game')
        n_sh = rrprepass.n_shards_of(cache_dir)
        kept = []                                      # pass 1: kept rows per shard (reads only the 'game' array)
        for k in range(n_sh):
            with np.load(_shard_path(cache_dir, k)) as z:
                kept.append(int(ok[z['game']].sum()))
        total = int(sum(kept))
        cat, at = {}, 0                                # pass 2: fill preallocated arrays; peak ~ 1x bin + one shard
        for k in range(n_sh):
            with np.load(_shard_path(cache_dir, k)) as z:
                d = {key: z[key] for key in keys + (('bin',) if load_bin else ())}
            with np.load(rrprepass.pre_path(prepass_dir, k)) as z:
                pre = {key: z[key] for key in z.files}
            n = len(d['move'])
            if int(pre['n']) != n or any(len(pre[key]) != n for key in ('lp', 'entropy', 'gap', 'h')):
                raise ValueError(f'shard {k}: pre-pass does not match the cache row for row')
            keep = ok[d['game']]
            if int(keep.sum()) != kept[k]:
                raise ValueError(f'shard {k} changed between the two passes')
            for key in ('bin', 'glob', 'move', 'own', 'game', 'lp', 'entropy', 'gap', 'h'):
                src = d.get(key, pre.get(key))
                if src is None:
                    continue
                if key not in cat:
                    cat[key] = np.empty((total,) + src.shape[1:], src.dtype)
                elif cat[key].dtype != src.dtype or cat[key].shape[1:] != src.shape[1:]:
                    raise ValueError(f'shard {k}: {key} dtype/shape differs from shard 0')
                cat[key][at:at + kept[k]] = src if keep.all() else src[keep]
            at += kept[k]
            del d, pre
        game = cat['game'].astype(np.int64)
        if (np.diff(game) < 0).any():
            raise ValueError('cache rows are not grouped by game in spec order')
        move, own = cat['move'], cat['own'].astype(bool)
        is_pass = move == PASS
        ok_ids = np.flatnonzero(ok)
        loc = np.full(len(games), -1, np.int64)
        loc[ok_ids] = np.arange(len(ok_ids))
        gl = loc[game]
        g = games.iloc[ok_ids].reset_index(drop=True)
        own_black = (games['own_color'].to_numpy() == 'B')[game]
        s = scalars10(cat['lp'], cat['entropy'], cat['gap'], games['hd'].to_numpy()[game], own_black, own, is_pass, basis)
        nG = len(g)
        n_own = np.bincount(gl[own], minlength=nG).astype(np.int64)
        n_opp = np.bincount(gl[~own], minlength=nG).astype(np.int64)
        y = g['y'].to_numpy()
        index = pd.DataFrame({'game_key': g['game_key'].to_numpy(), 'player_id': g['player_id'].to_numpy(),
                              'rank': [LEVELS[v] if 0 <= v < len(LEVELS) else None for v in y],
                              'own_color': g['own_color'].to_numpy(), 'split': 'train',
                              'start': np.concatenate([[0], np.cumsum(n_own + n_opp)[:-1]]).astype(np.int64),
                              'n_own': n_own, 'n_opp': n_opp})
        if counts is None:
            index['n_own_full'], index['n_opp_full'] = n_own, n_opp
        else:
            c = counts.drop_duplicates('game_key').set_index('game_key')
            miss = ~index['game_key'].isin(c.index)
            if miss.any():
                raise ValueError(f'counts lack {int(miss.sum())} games, e.g. {index["game_key"][miss].iloc[0]}')
            index['n_own_full'] = c.loc[index['game_key'], 'n_own_full'].to_numpy(np.int64)
            index['n_opp_full'] = c.loc[index['game_key'], 'n_opp_full'].to_numpy(np.int64)
            if (index['n_own_full'] < n_own).any() or (index['n_opp_full'] < n_opp).any():
                raise ValueError('full counts are below the stored counts')
        if not (np.diff(gl) >= 0).all() or not (np.bincount(gl, minlength=nG) == n_own + n_opp).all():
            raise ValueError('internal: row order does not match the index')
        arrays = dict(bin=cat.get('bin'), glob=cat['glob'], move=move, own=own, h=cat['h'], s=s, is_pass=is_pass)
        return cls(arrays, index)

    def _batch(self, g, plies, rng):
        g = np.asarray(g, np.int64)
        p = self._prep
        r1, g1 = p.sample_side(g, 1, plies, rng)
        r0, g0 = p.sample_side(g, 0, plies, rng)
        pos = np.concatenate([r1, r0])
        order = np.argsort(pos, kind='stable')
        side = np.concatenate([np.ones(len(r1), np.int64), np.zeros(len(r0), np.int64)])[order]
        col = lambda d: np.stack([d[1][g], d[0][g]], 1).astype(np.float32)          # noqa: E731
        return Batch(pos[order], side, np.concatenate([g1, g0])[order], col(p.n_true), col(p.n))

    def sample(self, game_ilocs, plies, rng):
        """Up to `plies` distinct plies per game side (all when fewer), drawn like aen.Prep.sample_side."""
        return self._batch(game_ilocs, plies, rng)

    def all_plies(self, game_ilocs):
        return self._batch(game_ilocs, None, None)
