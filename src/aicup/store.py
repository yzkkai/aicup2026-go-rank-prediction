"""Compact game storage: flat move array + offsets (+ colours only when a game has a pass)."""
import json
import os
import sys

import numpy as np
import pandas as pd

from . import ROOT
from .board import alternating_colors
from .sgf import Game, parse

SOURCES = {'train': 'data/train.parquet', 'pid_candidates': 'data/val/pid_candidates.csv'}


class MoveStore:
    """All games of a table as one flat move array + offsets.

    `_colors` is None while every game strictly alternates from Black (colours are then
    derived); otherwise a flat int8 array aligned with `moves`.
    """

    def __init__(self, seqs, colors=None):
        lens = np.array([len(s) for s in seqs], np.int64)
        self.offsets = np.zeros(len(seqs) + 1, np.int64)
        np.cumsum(lens, out=self.offsets[1:])
        self.moves = np.concatenate(seqs).astype(np.uint16) if seqs else np.zeros(0, np.uint16)
        self._colors = None
        if colors is not None and any((c != alternating_colors(len(c))).any() for c in colors):
            self._colors = np.concatenate(colors).astype(np.int8)

    @classmethod
    def from_sgfs(cls, sgfs):
        games = [parse(s) for s in sgfs]
        return cls([g.moves for g in games], [g.colors for g in games])

    def __len__(self):
        return len(self.offsets) - 1

    def game(self, i):
        return self.moves[self.offsets[i]:self.offsets[i + 1]]

    def colors(self, i):
        if self._colors is None:
            return alternating_colors(int(self.offsets[i + 1] - self.offsets[i]))
        return self._colors[self.offsets[i]:self.offsets[i + 1]]

    def game_obj(self, i, hd=0):
        return Game(self.game(i), self.colors(i), int(hd))

    def save(self, path):
        arrays = {'moves': self.moves, 'offsets': self.offsets}
        if self._colors is not None:
            arrays['colors'] = self._colors
        tmp = f'{path}.tmp.npz'
        np.savez(tmp, **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        obj = cls.__new__(cls)
        obj.moves, obj.offsets = z['moves'], z['offsets']
        obj._colors = z['colors'] if 'colors' in z.files else None
        return obj


def _stamp(src):
    st = os.stat(src)
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def load_table(name):
    """name in SOURCES; returns (meta DataFrame, MoveStore), cached under data/cache.

    The cache records the source's size and mtime and is rebuilt when they differ or the
    record is missing. If the source file is absent (cache-only machine) the cache is trusted.
    """
    cache = f'{ROOT}/data/cache/{name}'
    src = f'{ROOT}/{SOURCES[name]}'
    have_src = os.path.exists(src)
    if os.path.exists(cache + '.npz') and os.path.exists(cache + '.parquet'):
        if not have_src:
            return pd.read_parquet(cache + '.parquet'), MoveStore.load(cache + '.npz')
        try:
            with open(cache + '.stamp.json') as f:
                fresh = json.load(f) == _stamp(src)
        except (OSError, ValueError):
            fresh = False
        if fresh:
            return pd.read_parquet(cache + '.parquet'), MoveStore.load(cache + '.npz')
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    stamp = _stamp(src)  # raises FileNotFoundError if there is neither cache nor source
    df = pd.read_parquet(src) if src.endswith('.parquet') else pd.read_csv(src)
    games = [parse(s) for s in df.sgf_content.tolist()]
    store = MoveStore([g.moves for g in games], [g.colors for g in games])
    meta = df.drop(columns='sgf_content').reset_index(drop=True)
    meta['hd'] = np.array([g.hd for g in games], int)
    try:
        os.remove(cache + '.stamp.json')  # invalidate first so a kill mid-write forces a rebuild
    except OSError:
        pass
    meta.to_parquet(cache + '.tmp.parquet')
    os.replace(cache + '.tmp.parquet', cache + '.parquet')
    store.save(cache + '.npz')
    with open(cache + '.tmp.stamp', 'w') as f:
        json.dump(stamp, f)
    os.replace(cache + '.tmp.stamp', cache + '.stamp.json')
    return meta, store


def query_games(qdf):
    """Query table -> list of (question_id, [(moves, color), ...]).
    Unparseable games are skipped (and counted on stderr); the query keeps its other games."""
    out, bad = [], 0
    for _, r in qdf.iterrows():
        games = []
        for i in range(1, int(r.num_games) + 1):
            try:
                games.append((parse(r[f'sgf_{i}']).moves, r[f'color_{i}']))
            except (ValueError, TypeError):
                bad += 1
        out.append((r.question_id, games))
    if bad:
        print(f'query_games: skipped {bad} unparseable game(s)', file=sys.stderr)
    return out
