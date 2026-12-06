"""HumanSL wrapper. Tests that need KataGo or the checkpoint skip when those are absent."""
import gzip
import json
import os
from collections import Counter

import numpy as np
import pytest

from aicup import humansl
from aicup.sgf import Game

TRUTH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'humansl_truth.json.gz')
needs_katago = pytest.mark.skipif(not humansl.available(), reason='KataGo python code not installed')


def planes(black=(), white=(), atari=(), ko=None):
    """One position with Black to move: (n=1, 22, 19, 19) with the planes legal_mask reads."""
    b = np.zeros((1, 22, 19, 19), np.uint8)
    b[0, 0] = 1
    for r, c in black:
        b[0, 1, r, c] = 1
    for r, c in white:
        b[0, 2, r, c] = 1
    for r, c in atari:
        b[0, 3, r, c] = 1
    if ko is not None:
        b[0, 6, ko[0], ko[1]] = 1
    return b


def legal_at(mask, r, c):
    return bool(mask[0, r * 19 + c])


def test_legal_mask_empty_board_allows_everything():
    assert humansl.legal_mask(planes()).all()


def test_legal_mask_bans_stones_and_ko_keeps_pass():
    m = humansl.legal_mask(planes(black=[(3, 3)], white=[(3, 4)], ko=(10, 10)))
    assert not legal_at(m, 3, 3) and not legal_at(m, 3, 4) and not legal_at(m, 10, 10)
    assert legal_at(m, 0, 0) and m[0, 361]
    assert m.sum() == 362 - 3


def test_legal_mask_bans_suicide_in_the_corner():
    assert not legal_at(humansl.legal_mask(planes(white=[(0, 1), (1, 0)])), 0, 0)


def test_legal_mask_allows_capture_by_filling_last_liberty():
    assert legal_at(humansl.legal_mask(planes(white=[(0, 1), (1, 0)], atari=[(0, 1)])), 0, 0)


def test_legal_mask_allows_joining_a_group_with_another_liberty():
    assert legal_at(humansl.legal_mask(planes(black=[(0, 1)], white=[(1, 0), (1, 1)])), 0, 0)


def test_legal_mask_bans_filling_own_group_last_liberty():
    m = humansl.legal_mask(planes(black=[(0, 1)], white=[(1, 0), (1, 1), (0, 2)], atari=[(0, 1)]))
    assert not legal_at(m, 0, 0)


@needs_katago
def test_profile_row_follows_the_side_to_move():
    black_view = humansl.profile_row('rank', '9k', '5d', True)
    white_view = humansl.profile_row('rank', '9k', '5d', False)
    assert black_view.shape == (192,) and black_view.dtype == np.float32
    assert black_view[6:40].sum() == 18 and black_view[40:74].sum() == 5
    assert white_view[6:40].sum() == 5 and white_view[40:74].sum() == 18


@needs_katago
def test_profile_row_metadata_recipe():
    r = humansl.profile_row('rank', '1k', '1k', True)
    assert r[0] == 1 and r[1] == 1 and r[74] == 0.5
    assert r[75] == 0 and r[79] == 1
    assert r[151 + 2] == 1 and r[151:167].sum() == 1
    assert r[6:40].sum() == 10


@needs_katago
def test_profile_families_differ_only_where_they_should():
    rank = humansl.profile_row('rank', '3d', '3d', True)
    fox = humansl.profile_row('fox', '3d', '3d', True)
    preaz = humansl.profile_row('preaz', '3d', '3d', True)
    assert set(np.flatnonzero(rank != fox)) == {151 + 2, 151 + 3}
    assert set(np.flatnonzero(rank != preaz)) <= set(range(87, 151))


@needs_katago
def test_profile_row_rejects_unknown_input():
    with pytest.raises(ValueError):
        humansl.profile_row('rank', '21k', '1d', True)
    with pytest.raises(ValueError):
        humansl.profile_row('nope', '1k', '1d', True)


def game(*points, colors=None, hd=0):
    colors = colors if colors is not None else [1 if i % 2 == 0 else -1 for i in range(len(points))]
    return Game(np.array(points, np.uint16), np.array(colors, np.int8), hd)


@needs_katago
def test_position_features_are_from_the_mover_view():
    g = game(60, 300, 61, 301)
    b, gl = humansl.position_features(g, np.array([0, 1, 2, 3]), 0)
    assert b.shape == (4, 22, 19, 19) and gl.shape == (4, 19)
    assert b[0, 1:3].sum() == 0
    # ply 2: Black to move, own stone at 60, opponent at 300
    assert b[2, 1, 3, 3] == 1 and b[2, 2, 15, 15] == 1
    # ply 3: White to move, planes swap
    assert b[3, 1, 15, 15] == 1 and b[3, 2, 3, 3] == 1 and b[3, 2, 3, 4] == 1
    assert b[3, 9, 3, 4] == 1 and b[3, 10, 15, 15] == 1 and b[3, 11, 3, 3] == 1


@needs_katago
def test_position_features_komi_sign_and_hd():
    g = game(60, 300, 61, 301)
    b0, gl0 = humansl.position_features(g, np.array([0, 1, 3]), 0)
    _, gl1 = humansl.position_features(g, np.array([0, 1, 3]), 1)
    # territory rules: selfKomi moves by 1 point per stone played
    assert np.allclose(gl0[:, 5], np.array([-6.5, 7.5, 7.5]) / 20)
    assert np.allclose(gl1[:, 5], np.array([-0.5, 1.5, 1.5]) / 20)
    assert (gl0[:, 9] == 1).all() and (gl0[:, 10] == 1).all()


@needs_katago
def test_position_features_same_colour_run_clears_history():
    g = game(60, 300, 61, 62, colors=[1, -1, 1, 1])
    b, _ = humansl.position_features(g, np.array([3]), 0)
    # side comes from colors: Black moves after Black, so no opponent previous move exists
    assert b[0, 1, 3, 0].sum() == 0 and b[0, 1].sum() == 2 and b[0, 2].sum() == 1
    assert b[0, 9:14].sum() == 0


@needs_katago
def test_position_features_any_ply_order_and_reuse():
    g = game(60, 300, 61, 301, 62)
    b, gl = humansl.position_features(g, np.array([3, 1]), 0)
    b2, gl2 = humansl.position_features(g, np.array([1, 3]), 0)
    assert (b[0] == b2[1]).all() and (b[1] == b2[0]).all() and (gl[0] == gl2[1]).all()


@needs_katago
def test_position_features_rejects_bad_input():
    g = game(60, 60)
    with pytest.raises(ValueError):
        humansl.position_features(g, np.array([1]), 0)    # the played move is illegal
    with pytest.raises(ValueError):
        humansl.position_features(g, np.array([2]), 0)    # past the end
    with pytest.raises(ValueError):
        humansl.position_features(game(60), np.array([0]), 2)    # HD>=2 is not modelled


@needs_katago
def test_iter_features_keeps_order_and_marks_bad_games():
    good = game(60, 300, 61)
    jobs = [(good, np.array([1]), 0), (game(60, 60), np.array([1]), 0), (good, np.array([2]), 1)]
    for workers in (1, 2):
        out = list(humansl.iter_features(iter(jobs), workers))
        assert len(out) == 3 and out[1] is None
        assert (out[0][0] == humansl.position_features(good, np.array([1]), 0)[0]).all()
        assert (out[2][1] == humansl.position_features(good, np.array([2]), 1)[1]).all()


@pytest.fixture(scope='module')
def net():
    torch = pytest.importorskip('torch')
    device = os.environ.get('HUMANSL_TEST_DEVICE', 'cuda')     # 'cpu' runs these slowly without a GPU
    if not humansl.available() or not os.path.exists(humansl.CKPT) or (
            device == 'cuda' and not torch.cuda.is_available()):
        pytest.skip('needs KataGo, the HumanSL checkpoint and a GPU')
    return humansl.load(humansl.CKPT, device)


@pytest.fixture(scope='module')
def truth():
    if not os.path.exists(TRUTH):
        pytest.skip('saved engine output missing')
    with gzip.open(TRUTH, 'rt') as f:
        return json.load(f)


def stored_game(pos):
    return Game(np.array(pos['moves'], np.uint16), np.array(pos['colors'], np.int8), pos['hd'])


def stored_row(pos):
    return humansl.profile_row(pos['family'], pos['black_rank'], pos['white_rank'], pos['colors'][pos['ply']] == 1)


@needs_katago
def test_colour_break_reuses_the_newer_board_for_ladders(truth):
    runs = [p for p in truth if p['group'] == 'run']
    assert runs and any(sum(p['colors'][p['ply'] - 2:p['ply']]) != 0 for p in runs)
    for pos in runs:
        b, _ = humansl.position_features(stored_game(pos), np.array([pos['ply']]), pos['hd'])
        assert (b[0, 15] == b[0, 16]).all(), pos['id']


def test_logp_is_a_real_log_probability(net, truth):
    for pos in truth[::17]:
        b, gl = humansl.position_features(stored_game(pos), np.array([pos['ply']]), pos['hd'])
        legal = np.flatnonzero(humansl.legal_mask(b)[0])
        n = len(legal)
        lp = net.move_logp(np.repeat(b, n, 0), np.repeat(gl, n, 0), legal, stored_row(pos)[None])
        assert lp.shape == (n, 1)
        assert np.exp(lp).sum() == pytest.approx(1.0, abs=1e-3)


def test_played_illegal_move_is_refused(net, truth):
    pos = truth[-1]
    b, gl = humansl.position_features(stored_game(pos), np.array([pos['ply']]), pos['hd'])
    bad = np.flatnonzero(~humansl.legal_mask(b)[0])[:1]
    with pytest.raises(ValueError):
        net.move_logp(b, gl, bad, stored_row(pos)[None])


def test_profiles_change_output(net, truth):
    pos = next(p for p in truth if 50 <= p['ply'] < 150)
    b, gl = humansl.position_features(stored_game(pos), np.array([pos['ply']]), pos['hd'])
    black = pos['colors'][pos['ply']] == 1
    rows = np.stack([humansl.profile_row('rank', r, r, black) for r in ('9k', '5d')])
    lp = net.move_logp(b, gl, np.array([pos['moves'][pos['ply']]]), rows)
    assert lp.shape == (1, 2) and abs(lp[0, 0] - lp[0, 1]) > 1e-3


def test_batching_does_not_change_output(net, truth):
    ps = [p for p in truth if p['group'] == 'sample'][:8]
    fs = [humansl.position_features(stored_game(p), np.array([p['ply']]), p['hd']) for p in ps]
    b = np.concatenate([f[0] for f in fs])
    gl = np.concatenate([f[1] for f in fs])
    played = np.array([p['moves'][p['ply']] for p in ps])
    rows = np.stack([np.stack([stored_row(p)]) for p in ps])
    together = net.move_logp(b, gl, played, rows)
    alone = np.concatenate([net.move_logp(b[i:i + 1], gl[i:i + 1], played[i:i + 1], rows[i:i + 1])
                            for i in range(len(ps))])
    assert np.abs(together - alone).max() < 0.02


def test_white_to_move_uses_white_rank(net, truth):
    ps = [p for p in truth if p['group'] == 'sample' and p['colors'][p['ply']] == -1][:12]
    fs = [humansl.position_features(stored_game(p), np.array([p['ply']]), p['hd']) for p in ps]
    b = np.concatenate([f[0] for f in fs])
    gl = np.concatenate([f[1] for f in fs])
    played = np.array([p['moves'][p['ply']] for p in ps])
    rows = np.stack([humansl.profile_row('rank', br, wr, False)
                     for br, wr in (('5d', '5d'), ('18k', '5d'), ('5d', '18k'))])
    lp = net.move_logp(b, gl, played, rows)
    black_rank_effect = np.abs(lp[:, 1] - lp[:, 0]).mean()
    white_rank_effect = np.abs(lp[:, 2] - lp[:, 0]).mean()
    assert white_rank_effect > black_rank_effect


def test_truth_covers_the_required_groups(truth):
    sample = [p for p in truth if p['group'] == 'sample']
    assert len(sample) >= 100
    assert Counter(p['hd'] for p in sample).keys() == {0, 1}
    assert Counter(p['colors'][p['ply']] for p in sample).keys() == {1, -1}
    assert {p['family'] for p in sample} >= {'rank', 'preaz'}
    assert len({p['black_rank'] for p in sample}) >= 2
    assert min(p['ply'] for p in sample) < 50 and max(p['ply'] for p in sample) >= 150
    assert 50 <= sorted(p['ply'] for p in sample)[50] < 150
    assert any(p['black_rank'] != p['white_rank'] for p in sample)


def test_matches_engine_on_100_positions(net, truth):
    fs = [humansl.position_features(stored_game(p), np.array([p['ply']]), p['hd']) for p in truth]
    diffs = []
    for p, (b, gl) in zip(truth, fs):
        engine = np.array(p['human_policy'])
        mask = humansl.legal_mask(b)[0]
        assert (mask == (engine >= 0)).all(), p['id']
        played = p['moves'][p['ply']]
        ours = net.move_logp(b, gl, np.array([played]), stored_row(p)[None])[0, 0]
        diffs.append(abs(float(ours) - float(np.log(engine[played]))))
    assert max(diffs) < 0.02, sorted(diffs)[-5:]


@needs_katago
def test_final_row_is_after_the_last_move_with_the_other_side_to_move():
    g = game(60, 300, 61)                                   # last mover Black
    b, gl = humansl.position_features(g, np.array([0, 2]), 0)
    bf, glf = humansl.position_features(g, np.array([0, 2]), 0, include_final=True)
    assert bf.shape == (3, 22, 19, 19) and glf.shape == (3, 19)
    assert (bf[:2] == b).all() and (glf[:2] == gl).all()
    # White to move: own stone 300, opponent stones 60 and 61; previous move 61 on plane 9
    assert bf[2, 1, 15, 15] == 1 and bf[2, 1].sum() == 1 and bf[2, 2].sum() == 2
    assert bf[2, 9, 3, 4] == 1 and bf[2, 10, 15, 15] == 1
    only, _ = humansl.position_features(g, np.array([], np.int64), 1, include_final=True)
    assert only.shape[0] == 1 and (only[0] == bf[2]).all()


@needs_katago
def test_final_row_needs_the_whole_game_and_the_job_falls_back():
    g = game(60, 300, 60)                                   # third move illegal
    humansl.position_features(g, np.array([0, 1]), 0)
    with pytest.raises(ValueError):
        humansl.position_features(g, np.array([0, 1]), 0, include_final=True)
    b, gl = humansl._features_job((g, np.array([0, 1]), 0, True))
    assert b.shape[0] == 2                                  # no final row, plies kept as in A


def stack_positions(ps):
    fs = [humansl.position_features(stored_game(p), np.array([p['ply']]), p['hd']) for p in ps]
    b = np.concatenate([f[0] for f in fs])
    gl = np.concatenate([f[1] for f in fs])
    played = np.array([p['moves'][p['ply']] for p in ps], np.int64)
    rows = np.stack([stored_row(p) for p in ps])
    return b, gl, played, rows


def test_forward_all_logp_equals_log_policy(net, truth):
    b, gl, played, rows = stack_positions([p for p in truth if p['group'] == 'sample'][:8])
    out = net.forward_all(b, gl, rows, played)
    ref = net.log_policy(b, gl, rows)
    assert out['logp'].shape == (8, 362) and out['h_play'].shape == (8, 384) and out['h_pool'].shape == (8, 384)
    assert out['win_stm'].shape == out['score_stm'].shape == out['lead_stm'].shape == (8,)
    fin = np.isfinite(ref)
    assert (np.isfinite(out['logp']) == fin).all()
    assert np.abs(out['logp'][fin] - ref[fin]).max() < 1e-3
    assert 'h_play' not in net.forward_all(b, gl, rows, played, embed=False)


def test_forward_all_value_and_score_equal_katago_reference(net, truth):
    Board, _, _, GameState, _ = humansl._katago()
    ps = [p for p in truth if p['group'] == 'sample'
          and all(p['colors'][i] == (1 if i % 2 == 0 else -1) for i in range(p['ply']))][:8]
    assert len(ps) == 8
    b, gl, played, rows = stack_positions(ps)
    net.amp = False                                         # the reference runs in fp32
    try:
        ours = net.forward_all(b, gl, rows, played)
    finally:
        net.amp = True
    amp = net.forward_all(b, gl, rows, played)
    for i, p in enumerate(ps):
        gs = GameState(19, dict(GameState.RULES_JAPANESE, whiteKomi=humansl._KOMI[p['hd']]))
        for t in range(p['ply']):
            m = p['moves'][t]
            gs.play(Board.BLACK if p['colors'][t] == 1 else Board.WHITE, gs.board.loc(m % 19, m // 19))
        meta = humansl.profile_meta(p['family'], p['black_rank'], p['white_rank'])
        ref = gs.get_model_outputs(net.net, sgfmeta=meta)
        assert ours['win_stm'][i] == pytest.approx(ref['value'][0], abs=1e-3), p['id']
        assert ours['score_stm'][i] == pytest.approx(ref['scoremean'], abs=1e-3), p['id']
        assert ours['lead_stm'][i] == pytest.approx(ref['lead'], abs=1e-3), p['id']
        assert amp['win_stm'][i] == pytest.approx(ref['value'][0], abs=2e-2), p['id']
        assert amp['score_stm'][i] == pytest.approx(ref['scoremean'], abs=0.5), p['id']


def test_decisive_black_lead_gives_high_win_black(net):
    pts = [r * 19 + c for r in range(1, 19, 3) for c in range(1, 19, 3)]     # 36 Black stones, no White
    g = Game(np.array(pts, np.uint16), np.ones(len(pts), np.int8), 0)
    b, gl = humansl.position_features(g, np.array([], np.int64), 0, include_final=True)
    out = net.forward_all(b, gl, humansl.profile_row('rank', '3k', '3k', False)[None], np.array([-1]))
    assert 1 - out['win_stm'][0] > 0.9                      # White to move: win_black = 1 - win_stm
    assert out['score_stm'][0] < 0 and out['lead_stm'][0] < 0
    assert (out['h_play'] == 0).all() and np.abs(out['h_pool']).sum() > 0


def test_debug_trunk_shape_and_reductions(net, truth):
    b, gl, played, rows = stack_positions([p for p in truth if p['group'] == 'sample'][:4])
    out = net.forward_all(b, gl, rows, played, debug_trunk=True)
    t = out['trunk']
    assert t.shape == (4, 384, 19, 19)
    assert np.abs(out['h_pool'] - t.mean((2, 3))).max() < 1e-3
    r, c = played // 19, played % 19
    assert np.abs(out['h_play'] - t[np.arange(4), :, r, c]).max() < 1e-3


class _FakePool:
    """Runs jobs inline and records the most jobs submitted but not yet collected."""
    def __init__(self, workers):
        self.in_flight, self.max_in_flight = 0, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply_async(self, fn, args):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        pool = self

        class R:
            def get(self, timeout):
                pool.in_flight -= 1
                return args[0]
        return R()


def test_iter_features_lookahead_default_is_two_per_worker(monkeypatch):
    pools = []

    class Ctx:
        def Pool(self, workers):
            pools.append(_FakePool(workers))
            return pools[-1]

    monkeypatch.setattr(humansl.mp, 'get_context', lambda kind: Ctx())
    jobs = list(range(50))
    assert list(humansl.iter_features(jobs, 3)) == jobs
    assert list(humansl.iter_features(jobs, 3, lookahead=20)) == jobs
    assert [p.max_in_flight for p in pools] == [6, 20]


@needs_katago
def test_final_row_of_a_game_without_moves_is_refused():
    g = game()
    with pytest.raises(ValueError):
        humansl.position_features(g, np.array([], np.int64), 0, include_final=True)
    assert humansl._features_job((g, np.array([], np.int64), 0, True)) is None
