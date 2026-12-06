import os

import numpy as np
import pandas as pd

from aicup import store
from aicup.store import MoveStore, query_games

ALT = '(;SZ[19]HD[0];B[pd];W[dp];B[dd])'
PASS = '(;SZ[19]HD[0];B[pd];W[];B[dp])'


def test_alternating_store_has_no_colour_array_and_derives_colours(tmp_path):
    s = MoveStore.from_sgfs([ALT])
    assert s._colors is None and list(s.colors(0)) == [1, -1, 1]
    s.save(str(tmp_path / 'a.npz'))
    assert list(MoveStore.load(str(tmp_path / 'a.npz')).colors(0)) == [1, -1, 1]


def test_pass_game_colours_roundtrip(tmp_path):
    s = MoveStore.from_sgfs([ALT, PASS])
    assert list(s.colors(0)) == [1, -1, 1] and list(s.colors(1)) == [1, 1]
    s.save(str(tmp_path / 'p.npz'))
    s2 = MoveStore.load(str(tmp_path / 'p.npz'))
    assert list(s2.colors(1)) == [1, 1] and list(s2.game(1)) == list(s.game(1))
    g = s2.game_obj(1, 2)
    assert g.hd == 2 and list(g.colors) == [1, 1]


def test_old_cache_without_colours_loads(tmp_path):
    s = MoveStore.from_sgfs([ALT])
    np.savez(tmp_path / 'old.npz', moves=s.moves, offsets=s.offsets)
    assert list(MoveStore.load(str(tmp_path / 'old.npz')).colors(0)) == [1, -1, 1]


def test_query_games_skips_bad_game(capsys):
    q = pd.DataFrame([{'question_id': 'q1', 'num_games': 2, 'sgf_1': ALT, 'color_1': 'B',
                       'sgf_2': '(;B[zz])', 'color_2': 'B'},
                      {'question_id': 'q2', 'num_games': 1, 'sgf_1': 'junk', 'color_1': 'W',
                       'sgf_2': '', 'color_2': ''}])
    out = query_games(q)
    assert [qid for qid, _ in out] == ['q1', 'q2']
    assert len(out[0][1]) == 1 and out[0][1][0][1] == 'B' and out[1][1] == []
    assert '2' in capsys.readouterr().err


def test_load_table_stamp_rebuild_and_missing_source(tmp_path, monkeypatch):
    src = tmp_path / 'train.parquet'
    pd.DataFrame({'sgf_content': [ALT, PASS], 'x': [1, 2]}).to_parquet(src)
    monkeypatch.setattr(store, 'ROOT', str(tmp_path))
    monkeypatch.setitem(store.SOURCES, 'train', 'train.parquet')
    meta, st = store.load_table('train')
    assert len(st) == 2 and list(meta.hd) == [0, 0]
    # change source -> rebuilt
    pd.DataFrame({'sgf_content': [ALT], 'x': [1]}).to_parquet(src)
    meta, st = store.load_table('train')
    assert len(st) == 1
    # source gone -> cache trusted
    os.remove(src)
    meta, st = store.load_table('train')
    assert len(st) == 1
    assert not [f for f in os.listdir(tmp_path / 'data' / 'cache') if f.endswith('.tmp') or '.tmp.' in f]
