"""Cross-fit stacker and fixed log-weight blend (src/aicup/stack.py), the `stack` report, and blend / stack heads
through predict_rank."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import predict_rank  # noqa: E402
import train_rank  # noqa: E402
from aicup import aggregate, stack  # noqa: E402
from aicup.metrics import LEVELS  # noqa: E402
from test_extract import fake_profile_row, stub_features  # noqa: E402,F401
from test_predict_rank import Counting, make_tests_dir  # noqa: E402

K = len(LEVELS)


def synth_meta(n_per_rank=30, sizes=(5, 10), draws=3, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(K):
        for i in range(n_per_rank):
            pid = f'p{r}_{i}'
            for s in sizes:
                for d in range(draws):
                    recs.append({'player_id': pid, 'size': s, 'draw': d, 'y': r, 'fold': (r * 7 + i) % 5,
                                 'own_color': 'B', 'game_keys': [f'{pid}:{d}:{j}' for j in range(s)]})
    m = pd.DataFrame(recs)
    return m.iloc[rng.permutation(len(m))].reset_index(drop=True)


def signal_probs(meta, sharp=1.5, noise=1.0, seed=1):
    """Calibrated-ish: the logits peak near a noisy latent rank (per player), sharper at larger size."""
    rng = np.random.default_rng(seed)
    lat = {p: rng.normal(0, 0.7) for p in meta.player_id.unique()}
    z = meta.y.to_numpy() + meta.player_id.map(lat).to_numpy() + rng.normal(0, noise, len(meta)) / np.sqrt(meta['size'].to_numpy() / 5)
    L = -sharp * (np.arange(K)[None] - z[:, None]) ** 2 / 4
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def noise_probs(meta, seed=2):
    return np.random.default_rng(seed).dirichlet(np.ones(K), len(meta))


def frame(meta, probs):
    """OOF-file frame: key columns + p_<variant>_<k> for each variant in `probs`."""
    return pd.concat([meta.reset_index(drop=True), train_rank._prob_frame(probs)], axis=1)


def bal_score(meta, pq):
    return train_rank.balanced(train_rank.cell_scores(meta, {'m': pq}))['m']['overall']


# ---------- crossfit ----------

def test_crossfit_no_player_overlap():
    meta = synth_meta(n_per_rank=10)
    f = frame(meta, {'a': signal_probs(meta), 'b': noise_probs(meta)})
    cf = stack.crossfit({'a': f, 'b': f}, blend=('a', 'b'))
    for fold, tr in cf['train_folds'].items():
        assert fold not in tr
        test_p = set(meta.player_id[meta.fold == fold])
        assert not test_p & set(meta.player_id[meta.fold.isin(tr)])
    assert set(cf['per_query']) == {'a', 'b', 'stack', 'blend'}
    bad = f.copy()
    bad.loc[bad.player_id == bad.player_id.iloc[0], 'fold'] = np.arange((bad.player_id == bad.player_id.iloc[0]).sum()) % 5
    with pytest.raises(AssertionError, match='more than one fold'):
        stack.crossfit({'a': bad, 'b': bad})


def test_crossfit_rejects_misaligned():
    meta = synth_meta(n_per_rank=4)
    a = frame(meta, {'a': signal_probs(meta)})
    b = frame(meta, {'b': noise_probs(meta)})
    for col in ('player_id', 'size', 'draw', 'fold', 'game_keys'):
        b2 = b.copy()
        if col == 'game_keys':
            b2.at[3, col] = ['x'] * len(b2.at[3, col])
        elif col == 'player_id':
            b2.at[3, col] = 'someone'
        else:
            b2.at[3, col] = b2.at[3, col] + 1
        with pytest.raises(ValueError, match=col):
            stack.crossfit({'a': a, 'b': b2})
    with pytest.raises(ValueError, match='rows'):
        stack.crossfit({'a': a, 'b': b.iloc[:-1]})


def test_zero_probability_column_finite():
    meta = synth_meta(n_per_rank=8)
    P = signal_probs(meta)
    P[:, 0] = 0.0
    P[:5] = np.eye(K)[meta.y.to_numpy()[:5]]                 # one-hot rows: nine exact zeros
    P /= P.sum(1, keepdims=True)
    f = frame(meta, {'a': P, 'b': noise_probs(meta)})
    cf = stack.crossfit({'a': f, 'b': f}, blend=('a', 'b'))
    for n in ('stack', 'blend'):
        assert np.isfinite(cf['probs'][n]).all() and np.isfinite(cf['per_query'][n]).all()
        np.testing.assert_allclose(cf['probs'][n].sum(1), 1.0, atol=1e-9)
    assert np.isfinite(stack.safe_log(P)).all()


def test_stack_beats_noise():
    meta = synth_meta(n_per_rank=30)
    f = frame(meta, {'sig': signal_probs(meta), 'noise': noise_probs(meta)})
    alone = bal_score(meta, aggregate.per_query_score(signal_probs(meta), meta.y.to_numpy()))
    cf1 = stack.crossfit({'sig': f})
    cf2 = stack.crossfit({'sig': f, 'noise': f}, blend=('sig', 'noise'))
    s1, s2 = bal_score(meta, cf1['per_query']['stack']), bal_score(meta, cf2['per_query']['stack'])
    assert s2 >= alone - 0.005 and s2 >= s1 - 0.005
    assert bal_score(meta, cf2['per_query']['blend']) >= alone - 0.005
    for w in cf2['blend_weights'].values():                  # the noise component gets (near) no weight
        assert w[1] <= 0.2


def test_blend_weights_are_chosen_without_the_scored_fold(monkeypatch):
    meta = synth_meta(n_per_rank=6)
    f = frame(meta, {'a': signal_probs(meta), 'b': signal_probs(meta, seed=5)})
    seen = []
    orig = stack.choose_weights

    def spy(Ps, y, m, step=stack.GRID_STEP):
        seen.append(set(m.fold))
        return orig(Ps, y, m, step)
    monkeypatch.setattr(stack, 'choose_weights', spy)
    cf = stack.crossfit({'a': f, 'b': f}, blend=('a', 'b'))
    assert [len(s) for s in seen] == [4] * 5 and all(fo not in s for fo, s in zip(sorted(cf['blend_weights']), seen))


def test_blend_equals_component_at_unit_weight_and_is_log_linear():
    meta = synth_meta(n_per_rank=2)
    A, B = signal_probs(meta), noise_probs(meta)
    np.testing.assert_allclose(stack.blend([A, B], [1.0, 0.0]), np.exp(stack.safe_log(A)), atol=1e-12)
    np.testing.assert_allclose(stack.blend([A, B], [1.0, 0.0]), A, atol=1e-5)      # A clipped at 1e-6
    A, B = np.exp(stack.safe_log(A)), np.exp(stack.safe_log(B))
    want = A ** 0.3 * B ** 0.7
    np.testing.assert_allclose(stack.blend([A, B], [0.3, 0.7]), want / want.sum(1, keepdims=True), rtol=1e-5)


# ---------- inputs ----------

def test_load_oofs_variants_from_one_file_aliases_and_ambiguity(tmp_path):
    meta = synth_meta(n_per_rank=3)
    frame(meta, {'lgb': signal_probs(meta), 'm1': signal_probs(meta, seed=3)}).to_parquet(tmp_path / 'a.parquet')
    frame(meta, {'lgb': noise_probs(meta)}).to_parquet(tmp_path / 'b.parquet')
    files = [str(tmp_path / 'a.parquet'), str(tmp_path / 'b.parquet')]
    with pytest.raises(ValueError, match='more than one'):
        stack.load_oofs(files, ['lgb'])
    o = stack.load_oofs(files, [f'lgb@{files[0]}', 'm1', f'b1=lgb@{files[1]}'])
    assert list(o) == ['lgb', 'm1', 'b1']
    np.testing.assert_allclose(o['b1'][stack.prob_cols('b1')].to_numpy(), noise_probs(meta))
    with pytest.raises(ValueError, match='not in'):
        stack.load_oofs(files, ['ridge'])
    assert stack.variants_in(pd.read_parquet(files[0])) == ['lgb', 'm1']
    cf = stack.crossfit(o, blend=('lgb', 'm1'))               # game_keys survive the parquet round trip
    assert len(cf['per_query']['stack']) == len(meta)


# ---------- report ----------

def test_stack_report_with_val_and_drop_one(tmp_path):
    meta = synth_meta(n_per_rank=10)
    frame(meta, {'lgb': signal_probs(meta), 'm1': signal_probs(meta, seed=7), 'nz': noise_probs(meta)}).to_parquet(tmp_path / 'oof.parquet')
    vm = synth_meta(n_per_rank=4, sizes=(5, 10), draws=1, seed=3)
    vm['question_id'] = [f'q{i}' for i in range(len(vm))]
    v = pd.concat([vm[['question_id', 'size', 'y']], train_rank._prob_frame(
        {'lgb': signal_probs(vm), 'm1': signal_probs(vm, seed=8), 'nz': noise_probs(vm)})], axis=1)
    v.iloc[0, 3:] = 1.0 / K                                   # a fallback query (uniform in every component)
    v.to_parquet(tmp_path / 'val.parquet')
    pd.DataFrame({'question_id': vm.question_id, 'player_id': vm.player_id, 'rank': [LEVELS[y] for y in vm.y]}).to_csv(
        tmp_path / 'ans.csv', index=False)
    res = train_rank.stack_report([str(tmp_path / 'oof.parquet')], ['lgb', 'm1', 'nz'], str(tmp_path / 'r.json'),
                                  val=[str(tmp_path / 'val.parquet')], answers=str(tmp_path / 'ans.csv'),
                                  blend=('lgb', 'm1'), gate=('nz', 'm1'), n_boot=50, min_players=1, log=lambda *_: None)
    assert {'lgb', 'm1', 'nz', 'stack', 'blend'} <= set(res['variants'])
    for c in ('lgb', 'm1', 'nz', 'blend'):
        assert f'stack_vs_{c}' in res['paired']
    assert res['gate']['nz']['keep'] is False and 'ci95' in res['gate']['m1']
    assert set(res['exact_1d_4d']['stack']) == {'1D', '2D', '3D', '4D'}
    assert {'stack', 'blend', 'lgb'} <= set(res['val']['variants'])
    assert len(res['blend_weights']) == 5 and res['blend_full'] is not None
    assert os.path.exists(tmp_path / 'r.json')


# ---------- opponent shift ----------

def test_opponent_shift_flags_shifted_features():
    rng = np.random.default_rng(0)
    Xv = pd.DataFrame(rng.normal(0, 1, (500, 3)), columns=['a', 'b', 'c'])
    Xt = pd.DataFrame(rng.normal(0, 1, (400, 3)), columns=['a', 'b', 'c'])
    Xt['b'] += 0.5
    r = stack.opponent_shift(Xv, Xt, ['a', 'b'])
    assert list(r.index) == ['a', 'b'] and r.loc['b', 'flag'] and not r.loc['a', 'flag']
    assert r.loc['b', 'shift'] == pytest.approx(0.5, abs=0.15)


def test_top_gain_features_of_an_lgb_head(tmp_path):
    from test_predict_rank import write_shards
    write_shards(tmp_path / 's', n_per_rank=6, n_games=20)
    train_rank.refit(str(tmp_path / 's'), 'lgb', False, str(tmp_path / 'h.pkl'), draws=2, log=lambda *_: None)
    h = aggregate.load_head(str(tmp_path / 'h.pkl'))
    top = stack.top_gain_features(h['model'], 5)
    assert len(top) == 5 and set(top) <= set(h['names'])
    assert any('own_' in t for t in top)                     # the planted signal is on the own side


def test_shift_main_on_cache_and_val(tmp_path):
    from test_predict_rank import make_head, write_val
    head = make_head(tmp_path)                               # ridge head on tmp_path/s
    make_tests_dir(tmp_path / 't')
    predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting, 'stubckpt',
                     feature_iter=stub_features, log=lambda *_: None)
    rows = aggregate.load_shards(str(tmp_path / 's'))
    write_val(tmp_path, rows)
    h = aggregate.load_head(head)
    feats = h['names'][:4]
    r = train_rank.shift_main(str(tmp_path / 'c'), str(tmp_path / 's'), head, features=feats, val_dir=str(tmp_path),
                              log=lambda *_: None)
    assert list(r.index) == feats and {'shift', 'flag', 'n_val', 'n_test'} <= set(r.columns)
    assert (r.n_test == 20).all() and (r.n_val == 20).all()


# ---------- blend and stack heads through predict_rank ----------

def two_heads(tmp_path):
    """An A ridge head and an m1 head fitted on the same M1 shards (same profiles and ply step)."""
    from test_m1 import m1_head
    m = m1_head(tmp_path)
    a = str(tmp_path / 'a.pkl')
    train_rank.refit(str(tmp_path / 's'), 'ridge', False, a, draws=2, log=lambda *_: None)
    return a, m


def predict(tmp_path, head, name):
    return predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / f'{name}.csv'), str(tmp_path / 'c'), Counting,
                            'stubckpt', feature_iter=stub_features, log=lambda *_: None)


def test_blend_head_matches_components_at_unit_weights(tmp_path):
    a, m = two_heads(tmp_path)
    make_tests_dir(tmp_path / 't', n=20, bad=(3,))
    da, dm = predict(tmp_path, a, 'a'), predict(tmp_path, m, 'm')
    for w, want in (((1.0, 0.0), da), ((0.0, 1.0), dm)):
        out = str(tmp_path / 'b.pkl')
        train_rank.blend_head([a, m], list(w), out, log=lambda *_: None)
        h = aggregate.load_head(out)
        assert h['kind'] == 'blend' and [c['kind'] for c in h['components']] == ['ridge', 'm1']
        assert predict(tmp_path, out, 'b').equals(want)
    train_rank.blend_head([a, m], [0.3, 0.7], str(tmp_path / 'b.pkl'), log=lambda *_: None)
    d = predict(tmp_path, str(tmp_path / 'b.pkl'), 'b')
    assert len(d) == 20 and d.pred_rank.isin(LEVELS).all()


def test_blend_probs_are_the_log_linear_combination(tmp_path, monkeypatch):
    a, m = two_heads(tmp_path)
    make_tests_dir(tmp_path / 't', n=8)
    seen = {}
    orig = predict_rank.head_probs

    def spy(head, *args, **kw):
        ok, P = orig(head, *args, **kw)
        seen.setdefault(head['kind'], []).append(P)
        return ok, P
    monkeypatch.setattr(predict_rank, 'head_probs', spy)
    train_rank.blend_head([a, m], [0.3, 0.7], str(tmp_path / 'b.pkl'), log=lambda *_: None)
    import unittest.mock as um
    got = {}
    real = predict_rank.expected_score_decode

    def dec(P):
        got['P'] = P
        return real(P)
    with um.patch.object(predict_rank, 'expected_score_decode', dec):
        predict(tmp_path, str(tmp_path / 'b.pkl'), 'b')
    Pa, Pm = seen['ridge'][-1], seen['m1'][-1]
    np.testing.assert_allclose(got['P'], stack.blend([Pa, Pm], [0.3, 0.7]), atol=1e-9)


def test_blend_rejects_mismatched_profiles_and_nested(tmp_path):
    from test_predict_rank import make_head
    a, m = two_heads(tmp_path / 'x')
    other = make_head(tmp_path / 'y')                       # profiles rank_3k,rank_2d
    with pytest.raises(ValueError, match='profiles'):
        train_rank.blend_head([a, other], [0.5, 0.5], str(tmp_path / 'b.pkl'), log=lambda *_: None)
    train_rank.blend_head([a, m], [0.5, 0.5], str(tmp_path / 'b.pkl'), log=lambda *_: None)
    with pytest.raises(ValueError, match='component'):
        train_rank.blend_head([str(tmp_path / 'b.pkl'), m], [0.5, 0.5], str(tmp_path / 'b2.pkl'), log=lambda *_: None)
    with pytest.raises(ValueError, match='weights'):
        train_rank.blend_head([a, m], [0.5], str(tmp_path / 'b3.pkl'), log=lambda *_: None)


def test_stack_head_fits_on_oof_and_predicts(tmp_path):
    a, m = two_heads(tmp_path)
    meta = synth_meta(n_per_rank=8)
    frame(meta, {'ridge': signal_probs(meta), 'm1': signal_probs(meta, seed=4)}).to_parquet(tmp_path / 'oof.parquet')
    out = str(tmp_path / 'st.pkl')
    train_rank.stack_head([str(tmp_path / 'oof.parquet')], ['ridge', 'm1'], [a, m], out, log=lambda *_: None)
    h = aggregate.load_head(out)
    assert h['kind'] == 'stack' and h['model'].names == ['ridge', 'm1']
    make_tests_dir(tmp_path / 't', n=20, bad=(3,))
    d = predict(tmp_path, out, 's')
    assert len(d) == 20 and d.pred_rank.isin(LEVELS).all()


# ---------- fix round 1 ----------

def val_frame(vm, probs):
    return pd.concat([vm[['question_id', 'size', 'y']], train_rank._prob_frame(probs)], axis=1)


def oof_and_val(tmp_path):
    meta = synth_meta(n_per_rank=8)
    vm = synth_meta(n_per_rank=4, draws=1, seed=3)
    vm['question_id'] = [f'q{i}' for i in range(len(vm))]
    return meta, vm


def test_stack_report_default_variants_with_val(tmp_path):
    meta, vm = oof_and_val(tmp_path)
    frame(meta, {'lgb': signal_probs(meta), 'm1': signal_probs(meta, seed=7)}).to_parquet(tmp_path / 'oof.parquet')
    val_frame(vm, {'lgb': signal_probs(vm), 'm1': signal_probs(vm, seed=8)}).to_parquet(tmp_path / 'val.parquet')
    res = train_rank.stack_report([str(tmp_path / 'oof.parquet')], None, str(tmp_path / 'r.json'),
                                  val=[str(tmp_path / 'val.parquet')], answers=None, n_boot=20, min_players=1,
                                  log=lambda *_: None)
    assert {'lgb', 'm1', 'stack', 'blend', 'blend_valopt'} <= set(res['val']['variants'])
    vv = res['val']['variants']
    assert 0 <= vv['blend_valopt']['overall'] <= 1     # val-optimal weights: near an upper bound, not guaranteed one
    assert abs(sum(res['val']['blend_weights_valopt']) - 1) < 1e-9
    assert set(res['stack_fits']) == {'0', '1', '2', '3', '4'}
    assert all({'nit', 'converged'} <= set(v) for v in res['stack_fits'].values())


def test_stack_report_file_entries_across_two_files_map_to_val_files_in_order(tmp_path):
    meta, vm = oof_and_val(tmp_path)
    frame(meta, {'lgb': signal_probs(meta)}).to_parquet(tmp_path / 'oof_a.parquet')
    frame(meta, {'lgb': noise_probs(meta)}).to_parquet(tmp_path / 'oof_b1.parquet')
    Pa, Pb = signal_probs(vm), noise_probs(vm)
    val_frame(vm, {'lgb': Pa}).to_parquet(tmp_path / 'val_a.parquet')
    val_frame(vm, {'lgb': Pb}).to_parquet(tmp_path / 'val_b1.parquet')
    oof = [str(tmp_path / 'oof_a.parquet'), str(tmp_path / 'oof_b1.parquet')]
    val = [str(tmp_path / 'val_a.parquet'), str(tmp_path / 'val_b1.parquet')]
    ents = [f'lgb@{oof[0]}', f'b1=lgb@{oof[1]}']
    assert train_rank.val_entries(ents, oof, val) == [f'lgb=lgb@{val[0]}', f'b1=lgb@{val[1]}']
    res = train_rank.stack_report(oof, ents, str(tmp_path / 'r.json'), val=val, answers=None, n_boot=20,
                                  min_players=1, log=lambda *_: None)
    want = aggregate.per_query_score(Pb, vm.y.to_numpy())
    assert res['val']['variants']['b1']['overall'] == pytest.approx(bal_score(vm, want))
    with pytest.raises(ValueError, match='duplicate names'):          # same variant name in both files: alias needed
        train_rank.stack_report(oof, None, str(tmp_path / 'r2.json'), val=val, answers=None, log=lambda *_: None)
    with pytest.raises(ValueError, match='one --val file per --oof file'):
        train_rank.val_entries(ents, oof, val[:1])


def test_blend_weights_must_sum_to_one(tmp_path):
    a, m = two_heads(tmp_path)
    with pytest.raises(ValueError, match='sum to 1'):
        train_rank.blend_head([a, m], [0.3, 0.6], str(tmp_path / 'b.pkl'), log=lambda *_: None)
    train_rank.blend_head([a, m], [0.3, 0.7], str(tmp_path / 'b.pkl'), log=lambda *_: None)
