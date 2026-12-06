"""Game-termination ('end') columns (aicup.endgame, scripts/end_cols.py) and their lgb / M1 / predict wiring."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import predict_rank  # noqa: E402
import train_rank  # noqa: E402
from aicup import aggregate, endgame, m1, v2feat  # noqa: E402
from aicup.metrics import LEVELS  # noqa: E402
from test_extract import fake_profile_row  # noqa: E402,F401  (autouse: no KataGo needed)
from test_m1 import NAMES, synth_rows, write_m1_shards  # noqa: E402

COLS = list(endgame.COLUMNS)


def store(keys_sides_wins, finals):
    """pos rows (game_key, ply, side, rank_3k_win) and final rows (game_key, win_black, score_black, last_mover, n_moves)."""
    recs = []
    for g, sides, wins in keys_sides_wins:
        for i, (s, w) in enumerate(zip(sides, wins)):
            recs.append({'game_key': g, 'ply': i, 'side': s, 'rank_3k_win': np.float16(w)})
    fin = pd.DataFrame(finals, columns=['game_key', 'win_black', 'score_black', 'last_mover', 'n_moves'])
    return pd.DataFrame(recs), fin


def test_game_cols_values_own_perspective():
    pos, fin = store([('a', ['own', 'opp', 'own', 'opp', 'own'], [0.5, 0.97, 0.01, 0.99, 0.03]),
                      ('b', ['opp', 'own', 'opp', 'own'], [0.5, 0.5, 0.02, 0.6])],
                     [('a', 0.8, 12.5, 'B', 150), ('b', 0.8, -250.0, 'B', 301)])
    own = pd.Series({'a': 'B', 'b': 'W'})
    out = endgame.game_cols(pos, fin, own).set_index('game_key')
    assert list(out.columns) == COLS
    a, b = out.loc['a'], out.loc['b']
    assert a.own_p0_endwin_val == pytest.approx(0.8) and b.own_p0_endwin_val == pytest.approx(0.2)
    assert a.own_p0_endscore_val == pytest.approx(0.125) and b.own_p0_endscore_val == pytest.approx(1.0)  # clipped, flipped
    assert a.own_p0_endlast_val == 1.0 and b.own_p0_endlast_val == 0.0
    assert a.own_p0_endlen_val == pytest.approx(150 / 300) and b.own_p0_endlen_val == pytest.approx(301 / 300)
    assert a.own_p0_endlostown_val == pytest.approx(2 / 3)          # own wins 0.5, 0.01, 0.03
    assert a.own_p0_endlostopp_val == pytest.approx(1.0)            # opp rows 0.97, 0.99 (own win > 0.95)
    assert b.own_p0_endlostown_val == 0.0 and b.own_p0_endlostopp_val == 0.0
    assert out.dtypes.eq(np.float32).all()


def test_game_without_final_row_has_nan_final_columns():
    pos, fin = store([('a', ['own', 'opp'], [0.01, 0.5])], [])
    out = endgame.game_cols(pos, fin, pd.Series({'a': 'B'})).set_index('game_key').loc['a']
    assert np.isnan(out.own_p0_endwin_val) and out.own_p0_endlostown_val == 1.0


def test_end_columns_plumbing_mean_only():
    assert all(aggregate._GAME_COL.match(c) for c in COLS)
    assert {v2feat.group_of(c) for c in COLS} == {'end'} and all(v2feat.is_b3(c) for c in COLS)
    q = [f'{s}__{c}' for s in aggregate.STATS for c in COLS]
    assert aggregate.select_columns(q, side='own', profiles=['rank_3k']) == q       # profile-free, own side
    a = 'own_p0_mean_rank_3k'
    rng = np.random.default_rng(0)
    G = rng.normal(size=(6, len(COLS) + 1))
    G[2, 0] = np.nan
    names, x = aggregate.query_features(G, np.zeros(6), [a, *COLS])
    want = sorted([f'{s}__{a}' for s in aggregate.STATS] + [f'mean__{c}' for c in COLS] + ['hd1_rate', 'log_n'])
    assert names == want                                             # end columns: the per-query mean only
    assert x[names.index(f'mean__{COLS[0]}')] == pytest.approx(np.nanmean(G[:, 1]))
    assert x[names.index(f'q90__{a}')] == pytest.approx(np.quantile(G[:, 0][~np.isnan(G[:, 0])], 0.9))
    rows = pd.DataFrame(np.repeat(G[:1], 40, 0), columns=[a, *COLS]).assign(
        player_id=np.repeat(['p', 'r'], 20), rank='D', own_color='B', hd=0, game_key=[f'g{i}' for i in range(40)])
    X, _ = aggregate.pseudo_queries(rows, (5,), 2, np.random.default_rng(0), cols=[a, *COLS])
    assert list(X.columns) == want


def write_store(d, pos, fin, k=0):
    os.makedirs(d, exist_ok=True)
    pos.to_parquet(f'{d}/pos-{k:05d}.parquet')
    fin.to_parquet(f'{d}/final-{k:05d}.parquet')


def test_end_cols_script_over_parts(tmp_path):
    import end_cols
    p1, f1 = store([('a', ['own', 'opp'], [0.01, 0.99]), ('b', ['opp', 'own'], [0.5, 0.5])],
                   [('a', 0.3, 5.0, 'W', 2), ('b', 0.6, -3.0, 'W', 2)])
    p2, f2 = store([('c', ['own', 'opp', 'own'], [0.2, 0.3, 0.04])], [('c', 0.1, -40.0, 'B', 3)])
    write_store(tmp_path / 'p0', p1, f1)
    write_store(tmp_path / 'p1', p2, f2, k=3)
    spec = pd.DataFrame({'game_key': ['a', 'b', 'c', 'zz'], 'own_color': ['B', 'W', 'B', 'W']})
    spec.to_parquet(tmp_path / 'g.parquet')
    out = tmp_path / 'e.parquet'
    end_cols.run([str(tmp_path / 'p0'), str(tmp_path / 'p1')], str(tmp_path / 'g.parquet'), str(out), log=lambda *_: None)
    got = pd.read_parquet(out).set_index('game_key').sort_index()
    want = endgame.game_cols(pd.concat([p1, p2]), pd.concat([f1, f2]), spec.set_index('game_key')['own_color'])
    pd.testing.assert_frame_equal(got, want.set_index('game_key').sort_index())
    write_store(tmp_path / 'p2', p2, f2)
    with pytest.raises(ValueError, match='duplicate'):
        end_cols.run([str(tmp_path / 'p1'), str(tmp_path / 'p2')], str(tmp_path / 'g.parquet'), str(out), log=lambda *_: None)
    spec.iloc[:2].to_parquet(tmp_path / 'g2.parquet')
    with pytest.raises(ValueError, match='own_color'):
        end_cols.run([str(tmp_path / 'p0'), str(tmp_path / 'p1')], str(tmp_path / 'g2.parquet'), str(out), log=lambda *_: None)


# ---------- M1 + end ----------

def end_file(path, keys, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({'game_key': list(keys), **{c: rng.random(len(keys)).astype(np.float32) for c in COLS}})
    df.to_parquet(path)
    return df


def test_query_end_is_per_query_nanmean():
    E = pd.DataFrame(np.arange(12.0).reshape(4, 3), columns=COLS[:3])
    E.iloc[1, 0] = np.nan
    X = m1.query_end(E.to_numpy(), [np.array([0, 1]), np.array([2, 3, 1]), np.array([1])])
    assert X.shape == (3, 3)
    np.testing.assert_allclose(X[0], [0.0, 2.5, 3.5])
    np.testing.assert_allclose(X[1], [7.5, 7.0, 8.0])
    assert np.isnan(X[2, 0])


def test_m1_fit_imputes_nan_with_the_training_mean():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=['a', 'b', 'c'])
    y = rng.integers(0, 10, 200)
    full = m1.fit(X, y, np.zeros(200, int), np.ones(200))
    Xn = X.copy()
    Xn.iloc[5, 1] = np.nan
    mod = m1.fit(Xn, y, np.zeros(200, int), np.ones(200))
    assert np.isfinite(mod.mu).all() and np.isfinite(mod.predict_proba(Xn)).all()
    P = mod.predict_proba(Xn.iloc[[5]])
    Xi = Xn.iloc[[5]].copy()
    Xi.iloc[0, 1] = mod.mu[1]
    np.testing.assert_allclose(P, mod.predict_proba(Xi))
    # without NaN the fit equals the old formula (mean / std, no imputation)
    Z = X.to_numpy(float)[np.ones(200, bool)]                          # as fit indexes it (C order)
    assert np.array_equal(full.mu, Z.mean(0)) and np.array_equal(full.sd, Z.std(0) + 1e-9)


def test_cv_m1_end_and_lgb_end_group(tmp_path):
    rows = synth_rows(n_per_rank=8, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    end_file(tmp_path / 'e.parquet', rows.game_key)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20, sizes=(5, 10),
                        oof_out=str(tmp_path / 'o.parquet'), extra=[str(tmp_path / 'e.parquet')], m1_hd=True, m1_end=True,
                        log=lambda *_: None)
    assert {'ridge_end', 'm1', 'm1_hd', 'm1_hd_end'} <= set(res['variants'])
    assert 'm1_hd_end_vs_m1_hd' in res['paired']
    o = pd.read_parquet(tmp_path / 'o.parquet')
    j = train_rank.join_extra(rows, [str(tmp_path / 'e.parquet')])
    _, meta = aggregate.pseudo_queries(j, (5, 10), 2, np.random.default_rng(train_rank.REPORT_SEED), return_games=True)
    man = train_rank._manifest(str(tmp_path / 's'))
    Xe = train_rank.m1_matrix(j, meta.game_keys, man, hd=True, end=True)
    assert list(Xe.columns) == m1.feature_names(NAMES) + list(m1.HD_NAMES) + list(m1.END_NAMES)
    P = aggregate.cross_val(Xe, meta, m1.fit)['probs']
    np.testing.assert_allclose(o[[f'p_m1_hd_end_{k}' for k in range(10)]].to_numpy(), P, atol=1e-9)
    with pytest.raises(ValueError, match='--m1-end needs'):
        train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r2.json'), draws=2, heads=('ridge',), n_boot=20, sizes=(5,),
                      m1_hd=True, m1_end=True, log=lambda *_: None)


def test_refit_m1_end_head_predicts_from_rows_and_extra(tmp_path):
    from test_predict_rank import make_tests_dir, no_model, rows_dir_from_spec
    rows = synth_rows(n_per_rank=6, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    end_file(tmp_path / 'e.parquet', rows.game_key)
    out = str(tmp_path / 'h.pkl')
    with pytest.raises(ValueError, match='--extra'):
        train_rank.refit(str(tmp_path / 's'), 'm1', True, out, draws=2, m1_hd=True, extra=[str(tmp_path / 'e.parquet')],
                         log=lambda *_: None)
    train_rank.refit(str(tmp_path / 's'), 'm1', True, out, draws=2, m1_hd=True, m1_end=True,
                     extra=[str(tmp_path / 'e.parquet')], log=lambda *_: None)
    h = aggregate.load_head(out)
    assert h['m1_end'] is True and set(COLS) <= set(h['cols'])
    assert h['names'] == m1.feature_names(NAMES) + list(m1.HD_NAMES) + list(m1.END_NAMES)
    make_tests_dir(tmp_path / 't', n=8)
    rdir = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')), names=NAMES)
    a = aggregate.load_shards(rdir)
    et = end_file(tmp_path / 'et.parquet', a.game_key, seed=1)
    with pytest.raises(ValueError, match='game columns'):
        predict_rank.run(str(tmp_path / 't'), out, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         log=lambda *_: None, rows=rdir)
    df = predict_rank.run(str(tmp_path / 't'), out, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                          log=lambda *_: None, rows=rdir, extra=[str(tmp_path / 'et.parquet')])
    j = a.merge(et, on='game_key')
    want = []
    for q, g in predict_rank.read_queries(str(tmp_path / 't')):
        keys = [f'{q}|{i}' for i in range(len(g))]
        X = train_rank.m1_matrix(j, [tuple(keys)], {'profiles': NAMES, 'ply_step': 3}, hd=True, end=True)[h['names']]
        want.append(LEVELS[int(aggregate.expected_score_decode(h['model'].predict_proba(X))[0])])
    assert df.pred_rank.tolist() == want


def test_game_cols_equal_the_spike_game_table(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'spikes', 'entropy'))
    end_z = pytest.importorskip('end_z')  # exploratory spike script not shipped in this repository
    rng = np.random.default_rng(3)
    recs, fins, own = [], [], {}
    for g in range(30):
        n = int(rng.integers(5, 40))
        ob = bool(rng.random() < 0.5)
        own[f'g{g}'] = 'B' if ob else 'W'
        for t in range(n):
            recs.append({'game_key': f'g{g}', 'ply': t, 'side': 'own' if (t % 2 == 0) == ob else 'opp',
                         'rank_3k_win': np.float16(rng.choice([0.01, 0.03, 0.5, 0.97, 0.99, rng.random()])),
                         'rank_3k_rank': np.int16(rng.integers(1, 5)), 'rank_3k_maxp': np.float16(rng.random())})
        fins.append({'game_key': f'g{g}', 'win_black': np.float32(rng.random()),
                     'score_black': np.float32(rng.normal(0, 80)), 'last_mover': 'BW'[(n - 1) % 2], 'n_moves': np.int16(n)})
    pos, fin = pd.DataFrame(recs), pd.DataFrame(fins)
    write_store(tmp_path / 'p', pos, fin)
    oc = pd.Series(own)
    G = end_z.game_table([str(tmp_path / 'p')], ['rank_3k'], set(oc.index), oc).reindex(oc.index)
    got = endgame.game_cols(pos, fin, oc).set_index('game_key').reindex(oc.index)
    spike = ['end_win', 'end_score', 'end_own_last', 'end_len', 'lost_own', 'lost_opp']
    np.testing.assert_allclose(got[COLS].to_numpy(np.float64), G[spike].to_numpy(np.float64), rtol=1e-6, atol=1e-7)
    assert list(m1.END_NAMES) == spike


def test_lgb_style_head_with_end_columns_predicts_mean_only_from_rows(tmp_path):
    from test_predict_rank import PROFILES, make_tests_dir, no_model, rows_dir_from_spec, write_shards
    make_tests_dir(tmp_path / 't', n=8)
    rows_tr = write_shards(tmp_path / 's', n_per_rank=6, n_games=20, profiles=PROFILES)
    end_file(tmp_path / 'e.parquet', rows_tr.game_key)
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'ridge', False, out, draws=2, extra=[str(tmp_path / 'e.parquet')], log=lambda *_: None)
    h = aggregate.load_head(out)
    assert {f'mean__{c}' for c in COLS} <= set(h['names']) and not any(f'std__{c}' in h['names'] for c in COLS)
    rdir = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')))
    a = aggregate.load_shards(rdir)
    end_file(tmp_path / 'et.parquet', a.game_key, seed=2)
    df = predict_rank.run(str(tmp_path / 't'), out, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                          log=lambda *_: None, rows=rdir, extra=[str(tmp_path / 'et.parquet')])
    j = train_rank.join_extra(a, [str(tmp_path / 'et.parquet')]).set_index('game_key')
    want = []
    for q, g in predict_rank.read_queries(str(tmp_path / 't')):
        r = j.loc[[f'{q}|{i}' for i in range(len(g))]]
        X = aggregate.query_matrix([r[h['cols']].to_numpy(float)], [r.hd.to_numpy()], h['cols'])[h['names']]
        want.append(LEVELS[int(aggregate.expected_score_decode(h['model'].predict_proba(X))[0])])
    assert df.pred_rank.tolist() == want
    end_file(tmp_path / 'bad.parquet', [f'x{k}' for k in a.game_key])               # keys that match nothing
    with pytest.raises(ValueError, match='end columns missing'):
        predict_rank.run(str(tmp_path / 't'), out, str(tmp_path / 'o2.csv'), str(tmp_path / 'c2'), no_model, 'x',
                         log=lambda *_: None, rows=rdir, extra=[str(tmp_path / 'bad.parquet')])


def test_refit_m1_end_implies_hd(tmp_path):
    rows = synth_rows(n_per_rank=4, n_games=20)
    write_m1_shards(tmp_path / 's', rows)
    end_file(tmp_path / 'e.parquet', rows.game_key)
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'm1', True, out, draws=2, m1_end=True, extra=[str(tmp_path / 'e.parquet')],
                     log=lambda *_: None)
    h = aggregate.load_head(out)
    assert h['m1_hd'] is True and h['names'][-9:] == list(m1.HD_NAMES) + list(m1.END_NAMES)


def test_cv_m1_end_scores_val_queries(tmp_path):
    from test_predict_rank import write_val
    rows = synth_rows(n_per_rank=8, n_games=20)
    long = rows.n_moves >= 150
    rows = pd.concat([rows[long], rows[~long]], ignore_index=True)
    write_m1_shards(tmp_path / 's', rows)
    write_val(tmp_path, rows)
    allrows = pd.concat([pd.read_parquet(f) for f in sorted((tmp_path / 's').glob('shard-*.parquet'))])
    end_file(tmp_path / 'e.parquet', allrows.game_key.unique())
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), val_dir=str(tmp_path), min_players=1, extra=[str(tmp_path / 'e.parquet')],
                        m1_end=True, log=lambda *_: None)
    assert {'m1_hd', 'm1_hd_end', 'ridge_end'} <= set(res['val']['variants'])
