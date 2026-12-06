import json
import os

import numpy as np
import pandas as pd
import pytest

from aicup import extract, humansl
from aicup.sgf import Game


@pytest.fixture(autouse=True)
def fake_profile_row(monkeypatch):
    """KataGo-free profile rows: slot 0 = rank of the side to move, slot 1 = of the other side."""
    def row(family, b, w, next_is_black):
        r = np.zeros(192, np.float32)
        own, opp = (b, w) if next_is_black else (w, b)
        r[0], r[1] = humansl._RANKS[own], humansl._RANKS[opp]
        return r
    monkeypatch.setattr(humansl, 'profile_row', row)


class StubModel:
    """logp depends on the move, the profile's own-rank slot and the position index."""
    def move_logp(self, bin, glob, moves, rows):
        rows = np.asarray(rows)
        return (-0.01 * (moves[:, None] % 17) - 0.1 * rows[:, :, 0] - 0.001 * rows[:, :, 1]).astype(np.float32)


def stub_features(jobs, workers):
    for g, plies, hd in jobs:
        if len(g.moves) == 7:   # marker for an unreplayable game
            yield None
        else:
            yield np.zeros((len(plies), 22, 19, 19), np.uint8), np.zeros((len(plies), 19), np.float32)


def sgf(n, extra=''):
    pts = [f'{chr(97 + (i * 3) % 19)}{chr(97 + (i * 5 + i // 19) % 19)}' for i in range(n)]
    return '(;GM[1]' + extra + ''.join(f';{"BW"[i % 2]}[{p}]' for i, p in enumerate(pts)) + ')'


def make_spec(path, n=5, colors=None):
    lens = [30, 200, 7, 61, 40, 90, 120][:n]
    df = pd.DataFrame({'game_key': [f'g{i}' for i in range(n)],
                       'own_color': (colors or ['B', 'W'] * n)[:n],
                       'hd': 0, 'player_id': [f'p{i}' for i in range(n)],
                       'sgf': [sgf(m) for m in lens]})
    df.to_parquet(path)
    return df


def test_even_step_raises_before_any_work(tmp_path):
    make_spec(tmp_path / 's.parquet')
    with pytest.raises(ValueError, match='odd'):
        extract.run(tmp_path / 's.parquet', ['rank_5d'], 2, tmp_path / 'o', StubModel(), feature_iter=stub_features)
    assert not (tmp_path / 'o').exists()


def test_bad_profile_name_raises_before_any_work(tmp_path):
    make_spec(tmp_path / 's.parquet')
    for bad in ('rank_5x', 'foo_5d', 'rank_5d_', 'rank_10d'):
        with pytest.raises(ValueError):
            extract.run(tmp_path / 's.parquet', [bad], 3, tmp_path / 'o', StubModel(), feature_iter=stub_features)
    assert not (tmp_path / 'o').exists()


def test_parse_profile():
    assert extract.parse_profile('fox_1d') == ('fox', '1d', '1d')
    assert extract.parse_profile('rank_3d_5k') == ('rank', '3d', '5k')


def test_game_row_swaps_own_and_opp_for_white():
    plies = np.array([0, 1, 2, 3])
    black = np.array([True, False, True, False])
    logp = np.array([[-1., -0.5], [-2, -1.5], [-3, -2.5], [-4, -3.5]])
    b = extract.game_row(logp, plies, black, True, ['a', 'b'])
    w = extract.game_row(logp, plies, black, False, ['a', 'b'])
    assert b['own_p0_mean_a'] == -2 and b['opp_p0_mean_a'] == -3
    assert w['own_p0_mean_a'] == -3 and w['opp_p0_mean_a'] == -2
    assert b['own_p0_margin_a__b'] == pytest.approx(0.5)
    assert b['own_p0_std_a'] == pytest.approx(1.0)
    assert b['own_p0_median_b'] == pytest.approx(-1.5)


def test_game_row_phases_and_empty_phase_is_nan():
    plies = np.array([10, 60, 149, 150, 300])
    black = np.array([True] * 5)
    logp = np.arange(5, dtype=float)[:, None]
    r = extract.game_row(logp, plies, black, True, ['a'])
    assert r['own_p0_mean_a'] == 0 and r['own_p1_mean_a'] == 1.5 and r['own_p2_mean_a'] == 3.5
    assert np.isnan(r['opp_p0_mean_a'])
    assert not any('margin' in k for k in r)


def test_step3_samples_both_colours_with_colours_from_game(tmp_path):
    make_spec(tmp_path / 's.parquet', n=2)
    seen = []

    class Rec(StubModel):
        def move_logp(self, bin, glob, moves, rows):
            seen.append(np.asarray(rows)[:, 0, 0])
            return super().move_logp(bin, glob, moves, rows)

    extract.run(tmp_path / 's.parquet', ['rank_3d_5k'], 3, tmp_path / 'o', Rec(), feature_iter=stub_features, log=lambda *_: None)
    df = pd.read_parquet(tmp_path / 'o' / 'shard-00000.parquet')
    assert df.n_plies.tolist() == [10, 67]
    assert not df.filter(like='own_p0_mean').isna().any().any()
    assert not df.filter(like='opp_p0_mean').isna().any().any()
    # matchup rows depend on side: Black 3d (rank slot 6), White 5k (slot 14) alternate with ply 0,3,6..
    assert set(seen[0].tolist()) == {humansl._RANKS['3d'], humansl._RANKS['5k']}


def test_pass_or_unreplayable_game_is_counted_not_an_error(tmp_path):
    spec = make_spec(tmp_path / 's.parquet', n=5)
    spec.loc[3, 'sgf'] = '(;GM[1];B[];W[tt])'          # only passes: parse fails
    spec.to_parquet(tmp_path / 's.parquet')
    totals = extract.run(tmp_path / 's.parquet', ['rank_5d'], 3, tmp_path / 'o', StubModel(),
                         feature_iter=stub_features, log=lambda *_: None)
    assert totals == {'games': 5, 'bad': 2, 'shards': 1}
    bad = pd.read_csv(tmp_path / 'o' / 'bad_games.csv')
    assert sorted(bad.game_key) == ['g2', 'g3']
    df = pd.read_parquet(tmp_path / 'o' / 'shard-00000.parquet')
    assert sorted(df.game_key) == ['g0', 'g1', 'g4'] and 'player_id' in df and 'sgf' not in df


def test_all_bad_shard_is_still_written(tmp_path):
    spec = pd.DataFrame({'game_key': ['a'], 'own_color': ['B'], 'hd': 0, 'sgf': ['(;GM[1])']})
    spec.to_parquet(tmp_path / 's.parquet')
    extract.run(tmp_path / 's.parquet', ['rank_5d'], 1, tmp_path / 'o', StubModel(), feature_iter=stub_features, log=lambda *_: None)
    assert len(pd.read_parquet(tmp_path / 'o' / 'shard-00000.parquet')) == 0


def read_all(out):
    names = sorted(f for f in os.listdir(out) if f.startswith('shard-'))
    return pd.concat([pd.read_parquet(os.path.join(out, f)) for f in names], ignore_index=True)


def test_kill_after_shard_one_then_rerun_matches_clean_run(tmp_path):
    make_spec(tmp_path / 's.parquet', n=6)
    kw = dict(profiles=['rank_5d', 'rank_1d'], step=3, shard_size=2, log=lambda *_: None)
    extract.run(tmp_path / 's.parquet', out=tmp_path / 'clean', model=StubModel(), feature_iter=stub_features, **kw)

    class Killed(Exception):
        pass

    calls = []

    def dying(jobs, workers):
        calls.append(1)
        if len(calls) == 2:
            raise Killed
        yield from stub_features(jobs, workers)

    with pytest.raises(Killed):
        extract.run(tmp_path / 's.parquet', out=tmp_path / 'res', model=StubModel(), feature_iter=dying, **kw)
    assert sorted(os.listdir(tmp_path / 'res')) == ['bad-00000.csv', 'manifest.json', 'shard-00000.parquet']
    first = (tmp_path / 'res' / 'shard-00000.parquet').stat().st_mtime_ns
    extract.run(tmp_path / 's.parquet', out=tmp_path / 'res', model=StubModel(), feature_iter=stub_features, **kw)
    assert (tmp_path / 'res' / 'shard-00000.parquet').stat().st_mtime_ns == first   # not recomputed
    pd.testing.assert_frame_equal(read_all(tmp_path / 'clean'), read_all(tmp_path / 'res'))
    assert not any(f.endswith('.tmp') for f in os.listdir(tmp_path / 'res'))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'clean' / 'bad_games.csv'),
                                  pd.read_csv(tmp_path / 'res' / 'bad_games.csv'))


def test_rerun_with_different_manifest_refuses(tmp_path):
    make_spec(tmp_path / 's.parquet')
    kw = dict(model=StubModel(), feature_iter=stub_features, log=lambda *_: None)
    extract.run(tmp_path / 's.parquet', ['rank_5d'], 3, tmp_path / 'o', **kw)
    for profiles, step in ((['rank_5d'], 5), (['rank_1d'], 3)):
        with pytest.raises(RuntimeError, match='different run'):
            extract.run(tmp_path / 's.parquet', profiles, step, tmp_path / 'o', **kw)
    make_spec(tmp_path / 's.parquet', n=4)
    with pytest.raises(RuntimeError, match='different run'):
        extract.run(tmp_path / 's.parquet', ['rank_5d'], 3, tmp_path / 'o', **kw)
    assert json.load(open(tmp_path / 'o' / 'manifest.json'))['ply_step'] == 3


def test_table_spec_rows_load_from_the_store():
    from aicup.store import MoveStore
    store = MoveStore.from_sgfs([sgf(10), sgf(12)])
    g = extract.load_game({'table': 't', 'game_idx': 1, 'hd': 1}, {'t': (None, store)})
    assert isinstance(g, Game) and len(g.moves) == 12 and g.hd == 1


@pytest.mark.skipif(not humansl.available(), reason='KataGo python code not installed')
def test_real_features_with_stub_model(tmp_path):
    make_spec(tmp_path / 's.parquet', n=2)
    extract.run(tmp_path / 's.parquet', ['rank_5d'], 5, tmp_path / 'o', StubModel(), log=lambda *_: None)
    assert len(read_all(tmp_path / 'o')) == 2


@pytest.mark.skipif(not humansl.available(), reason='KataGo python code not installed')
def test_dead_worker_raises_instead_of_hanging():
    g = Game(np.array([60, 61, 62], np.uint16), np.array([1, -1, 1], np.int8))
    with pytest.raises(RuntimeError, match='no result'):
        list(humansl.iter_features([(g, [0, 1, 2], 0)] * 4, 2, timeout=0.001))


def test_extract_games_raises_on_short_feature_iter(tmp_path):
    spec = make_spec(tmp_path / 's.parquet', n=4)
    names = ['rank_5d']

    def short(jobs, workers):
        return stub_features(jobs[:-1], workers)

    with pytest.raises(RuntimeError, match='features'):
        extract.extract_games(spec, names, extract.profile_rows(names), 3, StubModel(), {}, feature_iter=short)
    rows, bad = extract.extract_games(spec, names, extract.profile_rows(names), 3, StubModel(), {},
                                      feature_iter=stub_features)
    assert len(rows) == 3 and [b[0] for b in bad] == ['g2'] and 'sgf' not in rows[0]
