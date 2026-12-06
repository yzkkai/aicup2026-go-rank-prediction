"""v2 extraction: per-position scalars and embeddings, final-position values. KataGo-free (stub model)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from aicup import extract, humansl, v2
from aicup.sgf import Game

PROFILES = ['rank_3k', 'rank_9d']
QUIET = dict(log=lambda *_: None)


@pytest.fixture(autouse=True)
def fake_profile_row(monkeypatch):
    """Slot 0 = rank of the side to move, slot 1 = of the other side, slot 2 = Black to move."""
    def row(family, b, w, next_is_black):
        r = np.zeros(192, np.float32)
        own, opp = (b, w) if next_is_black else (w, b)
        r[0], r[1], r[2] = humansl._RANKS[own], humansl._RANKS[opp], float(next_is_black)
        return r
    monkeypatch.setattr(humansl, 'profile_row', row)


def stub_features(jobs, workers):
    """glob[:, 0] = ply (n_moves for the final row), glob[:, 2] = game length, glob[:, 5] = hd + 0.5."""
    for job in jobs:
        g, plies, hd = job[:3]
        final = len(job) > 3 and job[3]
        if len(g.moves) == 7:            # marker for an unreplayable game
            yield None
            continue
        n = len(plies) + int(bool(final))
        gl = np.zeros((n, 19), np.float32)
        gl[:len(plies), 0] = plies
        if final:
            gl[-1, 0] = len(g.moves)
        gl[:, 2] = len(g.moves)
        gl[:, 5] = hd + 0.5
        yield np.zeros((n, 22, 19, 19), np.uint8), gl


class StubModel:
    """A's stub formula for log pi(played); constant side-to-move value; ply-coded embeddings."""
    batch_size = 1024

    def __init__(self, win=0.9, score=5.0, illegal_len=None):
        self.win, self.score, self.illegal_len = win, score, illegal_len
        self.calls = []

    def move_logp(self, bin, glob, moves, rows):
        rows = np.asarray(rows)
        return (-0.01 * (moves[:, None] % 17) - 0.1 * rows[:, :, 0] - 0.001 * rows[:, :, 1]).astype(np.float32)

    def forward_all(self, bin, glob, rows, moves, embed=True, legal=None):
        rows = np.asarray(rows)
        moves = np.asarray(moves)
        assert legal is not None and legal.shape == (len(moves), 362)
        self.calls.append(dict(glob=glob.copy(), rows=rows.copy(), moves=moves.copy(), embed=embed))
        k = np.arange(362)
        logp = (-0.01 * (k % 17)[None, :] - 0.1 * rows[:, :1] - 0.001 * rows[:, 1:2]).astype(np.float32)
        if self.illegal_len is not None:
            bad = np.flatnonzero((glob[:, 2] == self.illegal_len) & (moves >= 0))
            logp[bad, moves[bad]] = -np.inf
        b = len(moves)
        out = dict(logp=logp, win_stm=np.full(b, self.win, np.float32),
                   score_stm=np.full(b, self.score, np.float32), lead_stm=np.full(b, self.score / 2, np.float32))
        if embed:
            out['h_play'] = np.repeat(glob[:, :1], 384, 1) * (moves >= 0)[:, None]
            out['h_pool'] = np.repeat(rows[:, :1], 384, 1)
        return out


def sgf(n):
    pts = [f'{chr(97 + (i * 3) % 19)}{chr(97 + (i * 5 + i // 19) % 19)}' for i in range(n)]
    return '(;GM[1]' + ''.join(f';{"BW"[i % 2]}[{p}]' for i, p in enumerate(pts)) + ')'


def make_spec(path, n=5, colors=None, hd=0):
    lens = [30, 200, 7, 61, 40, 90, 120][:n]
    df = pd.DataFrame({'game_key': [f'g{i}' for i in range(n)],
                       'own_color': (colors or ['B', 'W'] * n)[:n],
                       'hd': hd, 'player_id': [f'p{i}' for i in range(n)],
                       'sgf': [sgf(m) for m in lens]})
    df.to_parquet(path)
    return df


def positions(spec, model=None, profiles=PROFILES, step=3, bad=None):
    return v2.extract_positions(spec, profiles, step, model or StubModel(), {}, 1, feature_iter=stub_features,
                                bad=bad)


def test_positions_match_a_plies(tmp_path):
    spec = make_spec(tmp_path / 's.parquet', n=7)
    extract.run(tmp_path / 's.parquet', ['rank_3k'], 3, tmp_path / 'a', StubModel(), feature_iter=stub_features,
                **QUIET)
    a = pd.read_parquet(tmp_path / 'a' / 'shard-00000.parquet').set_index('game_key')
    pos, emb, final = positions(spec)
    lens = dict(zip(spec.game_key, [30, 200, 7, 61, 40, 90, 120]))
    assert sorted(pos.game_key.unique()) == sorted(a.index)          # g2 is bad in both
    for key, grp in pos.groupby('game_key', sort=False):
        assert grp.ply.tolist() == list(range(0, lens[key], 3))
        own_b = spec.set_index('game_key').own_color[key] == 'B'
        black = (grp.side == 'own').to_numpy() == own_b
        assert (black == (grp.ply.to_numpy() % 2 == 0)).all()
        row = extract.game_row(grp[['rank_3k_logp']].to_numpy(), grp.ply.to_numpy(), black, own_b, ['rank_3k'])
        for c, v in row.items():
            assert v == pytest.approx(a.loc[key, c], abs=1e-6, nan_ok=True), (key, c)
    assert len(final) == 6 and set(final.columns) == {'game_key', 'win_black', 'score_black', 'last_mover', 'n_moves'}


def test_pos_columns_and_phase():
    df = pd.DataFrame({'game_key': ['x'], 'own_color': ['B'], 'hd': [0], 'sgf': [sgf(200)]})
    pos, emb, final = positions(df)
    want = ['game_key', 'ply', 'side', 'phase', 'hd'] + [f'{p}_{s}' for p in PROFILES for s in v2.SCALARS]
    assert list(pos.columns) == want
    lo = {'p0': 0, 'p1': 50, 'p2': 150}
    hi = {'p0': 50, 'p1': 150, 'p2': 10 ** 9}
    assert all(lo[ph] <= p < hi[ph] for p, ph in zip(pos.ply, pos.phase))
    assert pos.rank_3k_rank.min() >= 1 and (pos.rank_9d_gap <= 0).all()


def test_white_own_side(tmp_path):
    df = pd.DataFrame({'game_key': ['w'], 'own_color': ['W'], 'hd': [0], 'sgf': [sgf(40)]})
    pos, _, _ = positions(df, StubModel(win=0.9, score=5.0))
    white = pos.ply % 2 == 1
    assert (pos.side[white] == 'own').all() and (pos.side[~white] == 'opp').all()
    # own perspective: the own player is to move on own rows
    assert np.allclose(pos.rank_3k_win[pos.side == 'own'], 0.9, atol=1e-3)
    assert np.allclose(pos.rank_3k_win[pos.side == 'opp'], 0.1, atol=1e-3)
    assert np.allclose(pos.rank_9d_score[pos.side == 'opp'], -5.0, atol=1e-2)
    assert np.allclose(pos.rank_9d_lead[pos.side == 'own'], 2.5, atol=1e-2)


def test_hd1_inputs_match_a():
    df = pd.DataFrame({'game_key': ['b', 'w'], 'own_color': ['B', 'W'], 'hd': [1, 1], 'sgf': [sgf(61), sgf(40)]})
    seen_a = []

    class Rec(StubModel):
        def move_logp(self, bin, glob, moves, rows):
            seen_a.append((glob.copy(), np.asarray(rows).copy(), moves.copy()))
            return super().move_logp(bin, glob, moves, rows)

    names = ['rank_3k', 'rank_9d']
    extract.extract_games(df, names, extract.profile_rows(names), 3, Rec(), {}, feature_iter=stub_features)
    m = StubModel()
    positions(df, m, profiles=names)
    a_glob = np.concatenate([s[0] for s in seen_a])
    a_rows = np.concatenate([s[1] for s in seen_a])          # (n, p, 192)
    a_moves = np.concatenate([s[2] for s in seen_a])
    for j, call in enumerate(m.calls):
        play = call['moves'] >= 0
        assert np.array_equal(call['glob'][play], a_glob)
        assert np.array_equal(call['moves'][play], a_moves)
        assert np.array_equal(call['rows'][play], a_rows[:, j])
        assert (call['glob'][:, 5] == 1.5).all()                        # hd 1 reaches the model
    # both colours to move are present with their own metadata rows
    assert set(a_rows[:, 0, 2].tolist()) == {0.0, 1.0}


def test_final_row_side_to_move():
    # 61 moves: last mover Black (ply 60) -> White to move; 40 moves: last mover White -> Black to move
    df = pd.DataFrame({'game_key': ['odd', 'even'], 'own_color': ['B', 'B'], 'hd': [0, 0],
                       'sgf': [sgf(61), sgf(40)]})
    m = StubModel()
    _, _, final = positions(df, m)
    final = final.set_index('game_key')
    assert final.last_mover['odd'] == 'B' and final.last_mover['even'] == 'W'
    assert final.n_moves['odd'] == 61 and final.n_moves['even'] == 40
    emb_call = m.calls[PROFILES.index(v2.EMB_PROFILE)]
    fin = emb_call['moves'] < 0
    assert fin.sum() == 2
    assert emb_call['glob'][fin, 0].tolist() == [61, 40]
    assert emb_call['rows'][fin, 2].tolist() == [0.0, 1.0]                # next_is_black
    assert all((c['moves'] >= 0).all() for j, c in enumerate(m.calls) if j != PROFILES.index(v2.EMB_PROFILE))


def test_win_converted_to_black():
    df = pd.DataFrame({'game_key': ['odd', 'even'], 'own_color': ['W', 'W'], 'hd': [0, 0],
                       'sgf': [sgf(61), sgf(40)]})
    _, _, final = positions(df, StubModel(win=0.9, score=5.0))
    final = final.set_index('game_key')
    assert final.win_black['odd'] == pytest.approx(0.1)        # White to move, stm win 0.9
    assert final.score_black['odd'] == pytest.approx(-5.0)
    assert final.win_black['even'] == pytest.approx(0.9)
    assert final.score_black['even'] == pytest.approx(5.0)


def test_emb_shape_dtype():
    df = pd.DataFrame({'game_key': ['a', 'b'], 'own_color': ['B', 'W'], 'hd': [0, 1], 'sgf': [sgf(30), sgf(61)]})
    m = StubModel()
    pos, emb, _ = positions(df, m)
    assert emb.dtype == np.float16 and emb.shape == (len(pos), 768)
    assert np.array_equal(emb[:, 0], pos.ply.to_numpy().astype(np.float16))      # h_play row-aligned
    assert (emb[:, :384] == emb[:, :1]).all()
    assert np.array_equal(emb[:, 384], np.full(len(pos), humansl._RANKS['3k'], np.float16))  # h_pool from rank_3k
    assert [c['embed'] for c in m.calls] == [p == v2.EMB_PROFILE for p in PROFILES]


def test_batches_across_games_do_not_change_output():
    df = pd.DataFrame({'game_key': [f'g{i}' for i in range(4)], 'own_color': ['B', 'W', 'W', 'B'], 'hd': 0,
                       'sgf': [sgf(m) for m in (30, 61, 90, 40)]})
    one = v2.extract_positions(df, PROFILES, 3, StubModel(), {}, 1, feature_iter=stub_features, batch_positions=1)
    big = v2.extract_positions(df, PROFILES, 3, StubModel(), {}, 1, feature_iter=stub_features)
    pd.testing.assert_frame_equal(one[0], big[0])
    assert np.array_equal(one[1], big[1])
    pd.testing.assert_frame_equal(one[2], big[2])


def test_illegal_played_move_drops_the_game():
    df = pd.DataFrame({'game_key': ['a', 'b'], 'own_color': ['B', 'W'], 'hd': [0, 0], 'sgf': [sgf(30), sgf(61)]})
    bad = []
    pos, emb, final = positions(df, StubModel(illegal_len=61), bad=bad)
    assert set(pos.game_key) == {'a'} and len(emb) == len(pos) and final.game_key.tolist() == ['a']
    assert [b[0] for b in bad] == ['b'] and 'illegal' in bad[0][1]


def test_embedding_profile_required_and_names_checked():
    df = pd.DataFrame({'game_key': ['a'], 'own_color': ['B'], 'hd': [0], 'sgf': [sgf(30)]})
    with pytest.raises(ValueError, match='rank_3k'):
        positions(df, profiles=['rank_9d'])
    with pytest.raises(ValueError):
        positions(df, profiles=['rank_3k', 'rank_10d'])


def test_game_positions_wrapper():
    g = Game(np.array([60, 300, 61, 301, 62], np.uint16), np.array([1, -1, 1, -1, 1], np.int8))
    pos, emb, final = v2.game_positions(g, 'W', 1, PROFILES, 1, StubModel(), feature_iter=stub_features)
    assert pos.ply.tolist() == [0, 1, 2, 3, 4] and (pos.hd == 1).all()
    assert pos.side.tolist() == ['opp', 'own', 'opp', 'own', 'opp'] and len(emb) == 5
    assert final.last_mover.tolist() == ['B']


def test_even_step_refused(tmp_path):
    make_spec(tmp_path / 's.parquet')
    with pytest.raises(ValueError, match='odd'):
        v2.run(tmp_path / 's.parquet', PROFILES, 2, tmp_path / 'o', StubModel(), feature_iter=stub_features, **QUIET)
    with pytest.raises(ValueError, match='odd'):
        positions(pd.read_parquet(tmp_path / 's.parquet'), step=4)
    assert not (tmp_path / 'o').exists()


def read_run(out):
    ks = sorted(f[4:9] for f in os.listdir(out) if f.startswith('pos-'))
    pos = pd.concat([pd.read_parquet(os.path.join(out, f'pos-{k}.parquet')) for k in ks], ignore_index=True)
    emb = np.concatenate([np.load(os.path.join(out, f'emb-{k}.npy')) for k in ks])
    final = pd.concat([pd.read_parquet(os.path.join(out, f'final-{k}.parquet')) for k in ks], ignore_index=True)
    return pos, emb, final


def test_run_writes_shards_and_manifest(tmp_path):
    make_spec(tmp_path / 's.parquet', n=7)
    totals = v2.run(tmp_path / 's.parquet', PROFILES, 3, tmp_path / 'o', StubModel(), shard_size=3,
                    feature_iter=stub_features, **QUIET)
    assert totals['games'] == 7 and totals['bad'] == 1 and totals['shards'] == 3
    man = json.load(open(tmp_path / 'o' / 'manifest.json'))
    assert man['profiles'] == PROFILES and man['ply_step'] == 3 and man['code_version'] == v2.V2_VERSION == 'v2-1'
    assert man['games_sha256'] == extract._sha256(tmp_path / 's.parquet') and 'ckpt_sha256' in man
    pos, emb, final = read_run(tmp_path / 'o')
    for k in range(3):
        p = pd.read_parquet(tmp_path / 'o' / f'pos-{k:05d}.parquet')
        assert len(np.load(tmp_path / 'o' / f'emb-{k:05d}.npy')) == len(p)
    assert len(final) == 6 and len(emb) == len(pos)
    with pytest.raises(RuntimeError, match='different run'):
        v2.run(tmp_path / 's.parquet', ['rank_3k'], 3, tmp_path / 'o', StubModel(), shard_size=3,
               feature_iter=stub_features, **QUIET)


def test_resume_no_torn_set(tmp_path, monkeypatch):
    make_spec(tmp_path / 's.parquet', n=7)
    kw = dict(profiles=PROFILES, step=3, shard_size=3, feature_iter=stub_features, **QUIET)
    v2.run(tmp_path / 's.parquet', out=tmp_path / 'clean', model=StubModel(), **kw)

    class Killed(Exception):
        pass

    real = v2._write_atomic

    def dying(df, path):
        if str(path).endswith('pos-00001.parquet'):
            raise Killed                      # emb-00001 and final-00001 already written
        real(df, path)

    monkeypatch.setattr(v2, '_write_atomic', dying)
    with pytest.raises(Killed):
        v2.run(tmp_path / 's.parquet', out=tmp_path / 'res', model=StubModel(), **kw)
    files = set(os.listdir(tmp_path / 'res'))
    assert 'pos-00000.parquet' in files and 'pos-00001.parquet' not in files and 'emb-00001.npy' in files
    first = (tmp_path / 'res' / 'pos-00000.parquet').stat().st_mtime_ns
    monkeypatch.setattr(v2, '_write_atomic', real)
    v2.run(tmp_path / 's.parquet', out=tmp_path / 'res', model=StubModel(), **kw)
    assert (tmp_path / 'res' / 'pos-00000.parquet').stat().st_mtime_ns == first   # not recomputed
    a, b = read_run(tmp_path / 'clean'), read_run(tmp_path / 'res')
    pd.testing.assert_frame_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    pd.testing.assert_frame_equal(a[2], b[2])
    assert not b[0].duplicated(['game_key', 'ply']).any()
    assert not any(f.endswith('.tmp') for f in os.listdir(tmp_path / 'res'))


def test_consolidate_roundtrip(tmp_path):
    make_spec(tmp_path / 's.parquet', n=7)
    v2.run(tmp_path / 's.parquet', PROFILES, 3, tmp_path / 'o', StubModel(), shard_size=3,
           feature_iter=stub_features, **QUIET)
    pos, emb, final = read_run(tmp_path / 'o')
    v2.consolidate(tmp_path / 'o', tmp_path / 'dest', **QUIET)
    p2, e2, f2 = v2.load(tmp_path / 'dest')
    assert isinstance(e2, np.memmap) and e2.dtype == np.float16
    assert p2.row.tolist() == list(range(len(pos)))
    pd.testing.assert_frame_equal(p2.drop(columns='row'), pos)
    assert np.array_equal(np.asarray(e2), emb)
    pd.testing.assert_frame_equal(f2, final)
    p3, e3, f3 = v2.consolidate(tmp_path / 'o', None, **QUIET)          # into RAM
    pd.testing.assert_frame_equal(p3, p2)
    assert np.array_equal(e3, emb)


def test_consolidate_refuses_without_space(tmp_path, monkeypatch):
    make_spec(tmp_path / 's.parquet', n=2)
    v2.run(tmp_path / 's.parquet', PROFILES, 3, tmp_path / 'o', StubModel(), feature_iter=stub_features, **QUIET)
    import shutil
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: shutil._ntuple_diskusage(10, 10, 0))
    with pytest.raises(OSError, match='space'):
        v2.consolidate(tmp_path / 'o', tmp_path / 'dest', **QUIET)
    assert not (tmp_path / 'dest' / 'emb.npy').exists()


def test_zero_move_game_is_bad_not_a_crash():
    g = Game(np.array([], np.uint16), np.array([], np.int8))
    bad = []
    pos, emb, final = v2.game_positions(g, 'B', 0, PROFILES, 3, StubModel(), game_key='z', feature_iter=stub_features,
                                        bad=bad)
    assert len(pos) == 0 and emb.shape == (0, 768) and len(final) == 0 and bad == [('z', 'load: no moves')]
    assert list(final.columns) == ['game_key', 'win_black', 'score_black', 'last_mover', 'n_moves']


def test_a_manifest_mismatch_refused(tmp_path):
    make_spec(tmp_path / 's.parquet')
    sha = extract._sha256(tmp_path / 's.parquet')
    kw = dict(feature_iter=stub_features, **QUIET)
    for i, (gsha, step) in enumerate((('0' * 64, 3), (sha, 5))):
        man = tmp_path / f'a{i}.json'
        man.write_text(json.dumps({'games_sha256': gsha, 'ply_step': step}))
        with pytest.raises(RuntimeError, match='games spec|ply step'):
            v2.run(tmp_path / 's.parquet', PROFILES, 3, tmp_path / 'o', StubModel(), a_manifest=man, **kw)
        assert not (tmp_path / 'o').exists()
    man = tmp_path / 'ok.json'
    man.write_text(json.dumps({'games_sha256': sha, 'ply_step': 3}))
    v2.run(tmp_path / 's.parquet', PROFILES, 3, tmp_path / 'o', StubModel(), a_manifest=man, **kw)
    assert (tmp_path / 'o' / 'pos-00000.parquet').exists()


def test_default_feature_iter_gets_a_large_lookahead(tmp_path, monkeypatch):
    spec = make_spec(tmp_path / 's.parquet')
    seen = []

    def rec(jobs, workers, lookahead=None):
        seen.append((workers, lookahead))
        yield from stub_features(jobs, workers)

    monkeypatch.setattr(humansl, 'iter_features', rec)
    v2.extract_positions(spec, PROFILES, 3, StubModel(), {}, 9)
    v2.extract_positions(spec, PROFILES, 3, StubModel(), {}, 3, batch_positions=4096)
    v2.extract_positions(spec, PROFILES, 3, StubModel(), {}, 3, lookahead=50)
    assert seen == [(9, 51), (3, 102), (3, 50)]
    assert v2.default_lookahead(9, 2048) == 51 and v2.default_lookahead(30, 2048) == 120


@pytest.mark.skipif(not humansl.available(), reason='KataGo python code not installed')
def test_real_features_same_output_with_larger_lookahead(tmp_path):
    spec = make_spec(tmp_path / 's.parquet', n=7)
    a = v2.extract_positions(spec, PROFILES, 3, StubModel(), {}, 2, lookahead=4)
    b = v2.extract_positions(spec, PROFILES, 3, StubModel(), {}, 2, lookahead=16, batch_positions=64)
    pd.testing.assert_frame_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    pd.testing.assert_frame_equal(a[2], b[2])
