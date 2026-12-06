"""M1 calibrated likelihood-curve head (src/aicup/m1.py) and its cv / refit / predict_rank wiring."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import predict_rank  # noqa: E402
import train_rank  # noqa: E402
from aicup import aggregate, extract, m1  # noqa: E402
from aicup.metrics import LEVELS  # noqa: E402
from test_extract import StubModel, fake_profile_row, stub_features  # noqa: E402,F401
from test_predict_rank import Counting, make_tests_dir  # noqa: E402

NAMES = ['rank_10k', 'rank_3k', 'rank_2d', 'rank_6d']


def synth_game(rng, n_moves, step, rank, n_prof=len(NAMES)):
    """Per sampled ply logp (n_plies, n_prof) with a curve whose peak follows the rank, plus noise."""
    plies = np.arange(0, n_moves, step)
    k = np.arange(n_prof) / (n_prof - 1)
    logp = -2.0 - 3.0 * (k[None] - rank / 9) ** 2 + rng.normal(0, 1.0, (len(plies), n_prof))
    return plies, plies % 2 == 0, logp                          # Black moves on even plies (no passes in the data)


def synth_rows(n_per_rank=8, n_games=20, step=3, seed=0, names=NAMES, lens=(100, 320)):
    """Shard-like rows built through the real extract.game_row."""
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(10):
        for i in range(n_per_rank):
            pid, colour = f'p{r}_{i}', 'BW'[i % 2]
            for g in range(n_games):
                n = int(rng.integers(*lens))
                plies, black, logp = synth_game(rng, n, step, r, len(names))
                rec = {'player_id': pid, 'rank': LEVELS[r], 'fold': (r * 3 + i) % 5, 'own_color': colour,
                       'hd': int(rng.random() < 0.2), 'game_key': f'{pid}:{g}', 'n_moves': n, 'n_plies': len(plies)}
                rec.update(extract.game_row(logp, plies, black, colour == 'B', names))
                recs.append(rec)
    return pd.DataFrame(recs)


def write_m1_shards(path, rows, names=NAMES, step=3):
    os.makedirs(path, exist_ok=True)
    rows.to_parquet(f'{path}/shard-00000.parquet')
    with open(f'{path}/manifest.json', 'w') as f:
        json.dump({'profiles': list(names), 'ply_step': step, 'code_version': extract.CODE_VERSION}, f)


# ---------- per-game sums ----------

@pytest.mark.parametrize('step', [3, 5])
def test_sums_reconstruct_exactly(step):
    rng = np.random.default_rng(1)
    recs, want = [], []
    for n in (37, 49, 50, 51, 100, 149, 150, 151, 152, 263):          # shorter than 50, than 150, and longer
        for colour in 'BW':
            for hd in (0, 1):
                plies, black, logp = synth_game(rng, n, step, rng.integers(10))
                rec = {'n_moves': n, 'n_plies': len(plies), 'own_color': colour, 'hd': hd}
                rec.update(extract.game_row(logp, plies, black, colour == 'B', NAMES))
                recs.append(rec)
                own = black == (colour == 'B')
                want.append(np.concatenate([logp[own].sum(0), logp[~own].sum(0), [own.sum(), (~own).sum()]]))
    got = m1.game_sums(pd.DataFrame(recs), NAMES, step)
    cols = [f'own_sum_{p}' for p in NAMES] + [f'opp_sum_{p}' for p in NAMES] + ['own_n', 'opp_n']
    np.testing.assert_allclose(got[cols].to_numpy(), np.array(want), rtol=0, atol=1e-9)


def test_sums_match_extract_games_end_to_end():
    """Colours and plies as extract_games derives them from a real SGF (incl. games < 50 and < 150 moves)."""
    from test_extract import sgf
    seen = []

    class Rec(StubModel):
        def move_logp(self, bin, glob, moves, rows):
            out = super().move_logp(bin, glob, moves, rows)
            seen.append(out.astype(np.float64))
            return out
    lens = [40, 120, 160, 151, 233]
    spec = pd.DataFrame({'game_key': [f'g{i}' for i in range(len(lens))], 'own_color': ['B', 'W', 'B', 'W', 'W'],
                         'hd': [0, 1, 0, 1, 0], 'sgf': [sgf(n) for n in lens]})
    rows, bad = extract.extract_games(spec, NAMES, extract.profile_rows(NAMES), 3, Rec(), {}, 1, stub_features)
    assert not bad
    got = m1.game_sums(pd.DataFrame(rows), NAMES, 3)
    for i, (n, colour) in enumerate(zip(lens, spec.own_color)):
        plies = np.arange(0, n, 3)
        own = (plies % 2 == 0) == (colour == 'B')
        np.testing.assert_allclose(got.loc[i, [f'own_sum_{p}' for p in NAMES]].to_numpy(float), seen[i][own].sum(0), atol=1e-9)
        np.testing.assert_allclose(got.loc[i, [f'opp_sum_{p}' for p in NAMES]].to_numpy(float), seen[i][~own].sum(0), atol=1e-9)
        assert got.loc[i, 'own_n'] == own.sum() and got.loc[i, 'opp_n'] == (~own).sum()


def test_sums_refuse_rows_that_do_not_fit_the_ply_rule():
    rows = synth_rows(n_per_rank=1, n_games=1)
    bad = rows.copy()
    bad.loc[0, 'n_moves'] = 40                                    # phases p1/p2 have means but no plies under this rule
    with pytest.raises(ValueError, match='ply'):
        m1.game_sums(bad, NAMES, 3)
    with pytest.raises(ValueError, match='odd'):
        m1.game_sums(rows, NAMES, 4)


# ---------- query curves ----------

def test_query_curves_centred():
    rows = synth_rows(n_per_rank=1, n_games=6)
    sums = m1.game_sums(rows, NAMES, 3)
    idx = [np.array([0, 1, 2]), np.array([3, 4, 5, 6, 7]), np.array([10, 11, 12])]
    X = m1.query_curves(sums, idx)
    assert len(X) == 3 and X.shape[1] == 4 * len(NAMES)
    for side in ('own', 'opp'):
        cs = X[[f'{side}_csum_{p}' for p in NAMES]].to_numpy()
        cm = X[[f'{side}_cmean_{p}' for p in NAMES]].to_numpy()
        np.testing.assert_allclose(cs.sum(1), 0, atol=1e-9)                                  # centred over profiles
        for q, ix in enumerate(idx):
            tot = sums.iloc[ix][[f'{side}_sum_{p}' for p in NAMES]].to_numpy().sum(0)
            n = sums.iloc[ix][f'{side}_n'].sum()
            np.testing.assert_allclose(cs[q], tot - tot.mean(), atol=1e-9)
            np.testing.assert_allclose(cm[q], (tot - tot.mean()) / n, atol=1e-12)


def test_m1_model_learns_planted_curve_and_pickles(tmp_path):
    import pickle
    rows = synth_rows(n_per_rank=10, n_games=10)
    X, meta = aggregate.pseudo_queries(rows, (5,), 3, np.random.default_rng(0), return_games=True)
    Xm = m1.query_curves(m1.game_sums(rows, NAMES, 3), m1.query_index(meta.game_keys, rows.game_key))
    r = aggregate.cross_val(Xm, meta, m1.fit)
    assert r['score'] > 0.6                                     # chance is about 0.24
    model = m1.fit(Xm, meta.y.to_numpy(), meta.fold.to_numpy(), aggregate.query_weights(meta))
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(again.predict_proba(Xm), model.predict_proba(Xm))
    assert np.allclose(model.predict_proba(Xm).sum(1), 1)
    with pytest.raises(ValueError, match='columns'):
        model.predict_proba(Xm[Xm.columns[::-1]])


# ---------- cv wiring ----------

def test_m1_paired_with_a(tmp_path):
    rows = synth_rows(n_per_rank=8, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    oof = tmp_path / 'oof.parquet'
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), oof_out=str(oof), weight_modes=("cell", "player"), m1_head=True,
                        log=lambda *_: None)
    assert {'m1', 'm1_pw', 'ridge', 'ridge_pw'} <= set(res['variants'])
    assert 'm1_vs_ridge' in res['paired'] and 'm1_pw_vs_ridge_pw' in res['paired']
    assert res['variants']['m1']['overall'] > 0.5
    o = pd.read_parquet(oof)
    assert {f'p_m1_{k}' for k in range(10)} <= set(o.columns) and {f'p_ridge_{k}' for k in range(10)} <= set(o.columns)
    # same pseudo-queries as A: rebuild them and score M1 on them directly
    _, meta = aggregate.pseudo_queries(rows, (5, 10), 2, np.random.default_rng(train_rank.REPORT_SEED), return_games=True)
    assert o[['player_id', 'size', 'draw', 'y', 'fold']].equals(meta[['player_id', 'size', 'draw', 'y', 'fold']])
    assert [tuple(g) for g in o.game_keys] == list(meta.game_keys)
    Xm = m1.query_curves(m1.game_sums(rows, NAMES, 3), m1.query_index(meta.game_keys, rows.game_key))
    P = aggregate.cross_val(Xm, meta, m1.fit)['probs']
    np.testing.assert_allclose(o[[f'p_m1_{k}' for k in range(10)]].to_numpy(), P, atol=1e-9)


def test_cv_without_m1_is_unchanged(tmp_path):
    rows = synth_rows(n_per_rank=6, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), log=lambda *_: None)
    assert not any(n.startswith('m1') for n in res['variants'])


# ---------- refit and predict_rank ----------

def m1_head(tmp_path, names=NAMES):
    rows = synth_rows(n_per_rank=6, n_games=20, names=names)
    write_m1_shards(tmp_path / 's', rows, names)
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'm1', True, out, draws=2, log=lambda *_: None)
    return out


def test_m1_head_roundtrip_predict_rank(tmp_path):
    head = m1_head(tmp_path)
    h = aggregate.load_head(head)
    assert h['kind'] == 'm1' and h['profiles'] == NAMES and h['ply_step'] == 3
    assert h['names'] == list(m1.feature_names(NAMES)) and set(h['cols']) == set(m1.game_cols(NAMES))
    make_tests_dir(tmp_path / 't', n=20, bad=(3,))                    # games of 30..119 moves; query 3 has a bad game
    m = Counting()
    df = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), lambda: m,
                          'stubckpt', feature_iter=stub_features, log=lambda *_: None)
    assert len(df) == 20 and df.question_id.is_unique and df.pred_rank.isin(LEVELS).all()
    # caches written before n_moves was stored: rebuilt from the SGFs when no game is bad, else re-extracted
    for f in os.listdir(tmp_path / 'c'):
        if f.endswith('.npz'):
            z = dict(np.load(tmp_path / 'c' / f))
            assert 'n_moves' in z and 'color' in z
            np.savez(tmp_path / 'c' / f, **{k: v for k, v in z.items() if k not in ('n_moves', 'color')})
    m2 = Counting()
    df2 = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o2.csv'), str(tmp_path / 'c'), lambda: m2,
                           'stubckpt', feature_iter=stub_features, log=lambda *_: None)
    assert df2.equals(df)
    assert 0 < m2.calls < m.calls                                     # only the query with a bad game re-extracted


def test_m1_predict_matches_the_training_feature_path(tmp_path):
    """A test query's M1 features equal the ones built from the same games' shard rows."""
    head = m1_head(tmp_path)
    make_tests_dir(tmp_path / 't', n=2)
    seen = {}
    orig = m1.query_curves

    def spy(sums, idx):
        X = orig(sums, idx)
        seen['X'], seen['sums'] = X, sums
        return X
    import unittest.mock as um
    with um.patch.object(m1, 'query_curves', spy):
        predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting,
                         'stubckpt', feature_iter=stub_features, log=lambda *_: None)
    q = pd.read_csv(tmp_path / 't' / 'rank_prediction_test_public.csv', dtype=str, keep_default_na=False).iloc[0]
    spec = pd.DataFrame([{'game_key': str(i), 'own_color': q[f'color_{i}'], 'hd': 0, 'sgf': q[f'sgf_{i}']}
                         for i in range(1, int(q.num_games) + 1)])
    rows, _ = extract.extract_games(spec, NAMES, extract.profile_rows(NAMES), 3, StubModel(), {}, 1, stub_features)
    want = m1.query_curves(m1.game_sums(pd.DataFrame(rows), NAMES, 3), [np.arange(len(rows))])
    np.testing.assert_allclose(seen['X'].iloc[[0]].to_numpy(), want.to_numpy(), atol=1e-9)


def test_m1_scores_val_queries_through_the_test_path(tmp_path):
    from test_predict_rank import write_val
    rows = synth_rows(n_per_rank=8, n_games=20)
    long = rows.n_moves >= 150                                     # val rows copy row 0's n_moves with every phase filled
    rows = pd.concat([rows[long], rows[~long]], ignore_index=True)
    write_m1_shards(tmp_path / 's', rows)
    write_val(tmp_path, rows)
    vout = tmp_path / 'val.parquet'
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), val_dir=str(tmp_path), min_players=1, val_out=str(vout), m1_head=True,
                        log=lambda *_: None)
    assert res['val']['counts']['used'] == 20 and 'm1' in res['val']['variants']
    v = pd.read_parquet(vout)
    P = v[[f'p_m1_{k}' for k in range(10)]].to_numpy()
    assert np.allclose(P.sum(1), 1) and P.std(0).max() > 0          # one fitted distribution per val query


def test_m1_paired_against_every_a_variant_and_the_recommended_one(tmp_path):
    rows = synth_rows(n_per_rank=8, n_games=20)                   # hd carries nothing: the recommended variant is *_nohd
    write_m1_shards(tmp_path / 's', rows)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), m1_head=True, log=lambda *_: None)
    rec = res['recommended']['variant']
    assert rec == 'ridge_nohd'
    for a in ('ridge', 'ridge_nohd', 'ridge_own', 'ridge_per_size'):
        assert f'm1_vs_{a}' in res['paired']
    assert res['m1']['recommended'] == rec and res['m1']['m1_vs_recommended'] == res['paired'][f'm1_vs_{rec}']
    best = max(('ridge', 'ridge_nohd', 'ridge_own', 'ridge_per_size'), key=lambda n: res['variants'][n]['overall'])
    assert res['m1']['best_a'] == best and res['m1']['m1_vs_best_a'] == res['paired'][f'm1_vs_{best}']
    assert json.load(open(tmp_path / 'r.json'))['m1']['best_a'] == best


def test_m1_fit_reports_iterations_and_warns_when_not_converged(monkeypatch):
    rows = synth_rows(n_per_rank=3, n_games=10)
    _, meta = aggregate.pseudo_queries(rows, (5,), 2, np.random.default_rng(0), return_games=True)
    Xm = m1.query_curves(m1.game_sums(rows, NAMES, 3), m1.query_index(meta.game_keys, rows.game_key))
    logs = []
    model = m1.fit(Xm, meta.y.to_numpy(), meta.fold.to_numpy(), aggregate.query_weights(meta), log=logs.append)
    assert model.converged and model.nit > 0 and 'iterations' in logs[0]
    monkeypatch.setattr(m1, 'MAXITER', 2)
    with pytest.warns(UserWarning, match='converge'):
        assert not m1.fit(Xm, meta.y.to_numpy(), meta.fold.to_numpy(), aggregate.query_weights(meta)).converged


def test_m1_predict_survives_anomalous_cached_games(tmp_path):
    head = m1_head(tmp_path)
    make_tests_dir(tmp_path / 't', n=8)
    run = lambda out, logs: predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / out), str(tmp_path / 'c'),  # noqa: E731
                                             Counting, 'stubckpt', feature_iter=stub_features, log=logs.append)
    df = run('o.csv', [])
    one, every = 'pub_1', 'pub_2'                                  # one game anomalous; every game anomalous
    for q, which in ((one, [0]), (every, None)):
        f = tmp_path / 'c' / f'{q}.npz'
        z = dict(np.load(f))
        n = z['n_moves'].copy()
        n[which if which is not None else slice(None)] = 400         # games of < 150 moves: phase p2 has no mean
        z['n_moves'] = n
        np.savez(f, **z)
    logs = []
    df2 = run('o2.csv', logs)
    assert len(df2) == 8 and df2.pred_rank.isin(LEVELS).all()
    fb = LEVELS[int(aggregate.expected_score_decode(np.full((1, 10), 0.1))[0])]
    assert df2.pred_rank[2] == fb
    text = '\n'.join(map(str, logs))
    assert f'query {one}, usable game 1: dropped' in text and f'query {every}' in text
    keep = [i for i in range(8) if i not in (1, 2)]
    assert df2.pred_rank[keep].tolist() == df.pred_rank[keep].tolist()


# ---------- V14: handicap features (hd1_rate, hd1_signed, own_black) behind --m1-hd ----------

def test_hd_features_on_hand_built_queries():
    hd = np.array([1, 0, 0, 1, 1, 0, 2, 1])
    colour = np.array(['B', 'B', 'B', 'B', 'W', 'W', 'W', 'W'])
    idx = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7]), np.array([1, 2]), np.array([7])]
    X = m1.query_hd(hd, colour, idx)
    assert list(X.columns) == list(m1.HD_NAMES) == ['hd1_rate', 'hd1_signed', 'own_black']
    np.testing.assert_allclose(X.to_numpy(), [[0.5, 0.5, 1.0], [0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
    # hd1_rate is aggregate's: share of the query's games with hd == 1 (hd 2 is not 1)
    G = np.zeros((4, 1))
    names, x = aggregate.query_features(G, hd[4:], ['own_p0_mean_rank_3k'])
    assert x[names.index('hd1_rate')] == X.hd1_rate[1]


def test_cv_m1_hd_variant_next_to_m1_on_the_same_queries(tmp_path):
    rows = synth_rows(n_per_rank=8, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    kw = dict(draws=2, heads=('ridge',), n_boot=20, sizes=(5, 10), weight_modes=('cell', 'player'), m1_head=True,
              log=lambda *_: None)
    base = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r0.json'), oof_out=str(tmp_path / 'o0.parquet'), **kw)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), oof_out=str(tmp_path / 'o.parquet'), m1_hd=True,
                        **kw)
    assert {'m1', 'm1_pw', 'm1_hd', 'm1_hd_pw'} <= set(res['variants'])
    assert 'm1_hd_vs_m1' in res['paired'] and 'm1_hd_pw_vs_m1_pw' in res['paired']
    assert res['m1']['m1_hd_vs_m1'] == res['paired']['m1_hd_vs_m1']
    o0, o = pd.read_parquet(tmp_path / 'o0.parquet'), pd.read_parquet(tmp_path / 'o.parquet')
    pm = [f'p_m1_{k}' for k in range(10)]
    np.testing.assert_array_equal(o[pm].to_numpy(), o0[pm].to_numpy())          # m1 itself is unchanged
    assert res['variants']['m1'] == base['variants']['m1']
    _, meta = aggregate.pseudo_queries(rows, (5, 10), 2, np.random.default_rng(train_rank.REPORT_SEED), return_games=True)
    man = train_rank._manifest(str(tmp_path / 's'))
    Xh = train_rank.m1_matrix(rows, meta.game_keys, man, hd=True)
    assert list(Xh.columns) == m1.feature_names(NAMES) + list(m1.HD_NAMES)
    P = aggregate.cross_val(Xh, meta, m1.fit)['probs']
    np.testing.assert_allclose(o[[f'p_m1_hd_{k}' for k in range(10)]].to_numpy(), P, atol=1e-9)
    sign = np.where(meta.own_color == 'B', 1.0, -1.0)
    np.testing.assert_allclose(Xh.hd1_signed, Xh.hd1_rate * sign)
    np.testing.assert_array_equal(Xh.own_black, (meta.own_color == 'B').astype(float))


def test_cv_m1_hd_scores_val_queries(tmp_path):
    from test_predict_rank import write_val
    rows = synth_rows(n_per_rank=8, n_games=20)
    long = rows.n_moves >= 150
    rows = pd.concat([rows[long], rows[~long]], ignore_index=True)
    write_m1_shards(tmp_path / 's', rows)
    write_val(tmp_path, rows)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), val_dir=str(tmp_path), min_players=1, val_out=str(tmp_path / 'v.parquet'),
                        m1_head=True, m1_hd=True, log=lambda *_: None)
    assert {'m1', 'm1_hd'} <= set(res['val']['variants'])


def m1_hd_head(tmp_path):
    rows = synth_rows(n_per_rank=6, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    out = str(tmp_path / 'hh.pkl')
    train_rank.refit(str(tmp_path / 's'), 'm1', True, out, draws=2, m1_hd=True, log=lambda *_: None)
    return out


def test_refit_m1_hd_head_and_train_predict_feature_parity(tmp_path):
    head = m1_hd_head(tmp_path)
    h = aggregate.load_head(head)
    assert h['kind'] == 'm1' and h['m1_hd'] is True and h['names'] == m1.feature_names(NAMES) + list(m1.HD_NAMES)
    make_tests_dir(tmp_path / 't', n=4)                                # HD[1] on every 4th game, White for odd queries
    seen = []
    import unittest.mock as um
    orig = m1.M1Model.predict_proba

    def spy(self, X):
        seen.append(X.copy())
        return orig(self, X)
    with um.patch.object(m1.M1Model, 'predict_proba', spy):
        df = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting,
                              'stubckpt', feature_iter=stub_features, log=lambda *_: None)
    assert len(df) == 4 and df.pred_rank.isin(LEVELS).all()
    X = seen[0]
    for qi, grp in ((0, 'public'), (1, 'public')):                     # Black query 0 and White query 1
        q = pd.read_csv(tmp_path / 't' / f'rank_prediction_test_{grp}.csv', dtype=str, keep_default_na=False).iloc[qi]
        spec = pd.DataFrame([{'game_key': f'k{i}', 'own_color': q[f'color_{i}'], 'hd': predict_rank.hd_value(q[f'sgf_{i}']),
                              'sgf': q[f'sgf_{i}']} for i in range(1, int(q.num_games) + 1)])
        rows, _ = extract.extract_games(spec, NAMES, extract.profile_rows(NAMES), 3, StubModel(), {}, 1, stub_features)
        rows = pd.DataFrame(rows)
        want = train_rank.m1_matrix(rows, [tuple(rows.game_key)], {'profiles': NAMES, 'ply_step': 3}, hd=True)
        np.testing.assert_allclose(X.iloc[[qi]].to_numpy(), want[h['names']].to_numpy(), atol=1e-9)
        assert X.hd1_rate.iloc[qi] > 0 and X.own_black.iloc[qi] == (qi == 0)
        assert X.hd1_signed.iloc[qi] == X.hd1_rate.iloc[qi] * (1 if qi == 0 else -1)


def test_m1_head_without_the_hd_key_predicts_as_before(tmp_path):
    import pickle
    head = m1_head(tmp_path)
    h = aggregate.load_head(head)
    assert not h.get('m1_hd')
    h.pop('m1_hd', None)                                               # a head pickled before --m1-hd existed
    old = str(tmp_path / 'old.pkl')
    with open(old, 'wb') as f:
        pickle.dump(h, f)
    make_tests_dir(tmp_path / 't', n=8)
    kw = dict(feature_iter=stub_features, log=lambda *_: None)
    a = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'a.csv'), str(tmp_path / 'c'), Counting, 'stubckpt', **kw)
    b = predict_rank.run(str(tmp_path / 't'), old, str(tmp_path / 'b.csv'), str(tmp_path / 'c'), Counting, 'stubckpt', **kw)
    assert a.equals(b)
    data = {q: predict_rank.load_cached(str(tmp_path / 'c' / f'{q}.npz'),
                                        predict_rank.query_key(g, NAMES, 3, 'stubckpt'))
            for q, g in predict_rank.read_queries(str(tmp_path / 't'))}
    cols_all = predict_rank.all_columns(NAMES)
    pick = [cols_all.index(c) for c in h['cols']]
    for i, (q, d) in enumerate(data.items()):
        rows = pd.DataFrame(d['G'][:, pick], columns=h['cols']).assign(n_moves=d['n_moves'], own_color=d['color'])
        X = m1.query_curves(m1.game_sums(rows, NAMES, 3), [np.arange(len(rows))])[h['names']]
        assert b.pred_rank[i] == LEVELS[int(aggregate.expected_score_decode(h['model'].predict_proba(X))[0])]


@pytest.mark.parametrize('hd', [False, True])
def test_m1_rows_path_equals_the_extracting_path(tmp_path, hd):
    from test_predict_rank import no_model, rows_dir_from_spec
    head = m1_hd_head(tmp_path) if hd else m1_head(tmp_path)
    make_tests_dir(tmp_path / 't', n=8, bad=(2,))
    kw = dict(log=lambda *_: None)
    df = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting, 'stubckpt',
                          feature_iter=stub_features, **kw)
    rows = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')), names=NAMES)
    df2 = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o2.csv'), str(tmp_path / 'c2'), no_model, 'x',
                           rows=rows, **kw)
    assert df2.equals(df)
