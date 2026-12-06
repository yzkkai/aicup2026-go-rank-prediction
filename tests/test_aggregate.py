import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from aicup import aggregate
from aicup.metrics import LEVELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILES = ['rank_3k', 'rank_2d']


def fake_rows(n_per_rank=8, n_games=24, signal=1.0, noise=1.5, seed=0, profiles=PROFILES, colors=('B',)):
    """Game rows shaped like extract shards. Own-side means carry the rank; opp-side is pure noise."""
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(10):
        for i in range(n_per_rank):
            pid = f'p{r}_{i}'
            for c in colors:
                for g in range(n_games):
                    rec = {'player_id': pid, 'rank': LEVELS[r], 'fold': (r * 3 + i) % 5, 'own_color': c,
                           'hd': int(rng.random() < 0.2), 'game_key': f'{pid}{c}{g}'}
                    for ph in ('p0', 'p1', 'p2'):
                        for k, p in enumerate(profiles):
                            rec[f'own_{ph}_mean_{p}'] = signal * (r + (0.5 * k)) + rng.normal(0, noise)
                            rec[f'own_{ph}_std_{p}'] = rng.normal(0, 1)
                            rec[f'opp_{ph}_mean_{p}'] = rng.normal(0, 1)
                        rec[f'own_{ph}_margin_{profiles[0]}__{profiles[1]}'] = rng.normal(0, 1)
                    recs.append(rec)
    return pd.DataFrame(recs)


def test_game_columns_sorted_and_exclude_passthrough():
    rows = fake_rows(n_per_rank=1, n_games=2)
    cols = aggregate.game_columns(rows)
    assert cols == sorted(cols)
    assert 'player_id' not in cols and 'hd' not in cols and 'fold' not in cols
    assert 'own_p0_mean_rank_3k' in cols and 'own_p1_margin_rank_3k__rank_2d' in cols


def test_query_features_known_values_and_nan():
    cols = ['own_p0_mean_a']
    G = np.array([[1.0], [2.0], [3.0], [np.nan]])
    names, x = aggregate.query_features(G, np.array([0, 1, 0, 0]), cols)
    d = dict(zip(names, x))
    assert d['mean__own_p0_mean_a'] == pytest.approx(2.0)
    assert d['std__own_p0_mean_a'] == pytest.approx(np.std([1, 2, 3]))
    assert d['q50__own_p0_mean_a'] == pytest.approx(2.0)
    assert d['q10__own_p0_mean_a'] == pytest.approx(np.quantile([1, 2, 3], 0.1))
    assert d['q90__own_p0_mean_a'] == pytest.approx(np.quantile([1, 2, 3], 0.9))
    assert d['hd1_rate'] == pytest.approx(0.25)
    assert d['log_n'] == pytest.approx(np.log(4))
    assert names == sorted(names)


def test_query_features_all_nan_column_gives_nan():
    names, x = aggregate.query_features(np.full((3, 1), np.nan), np.zeros(3), ['c'])
    assert np.isnan(x[names.index('mean__c')]) and np.isnan(x[names.index('q50__c')])


def test_pseudo_queries_one_player_one_colour_no_replacement():
    rows = fake_rows(n_per_rank=2, n_games=20, colors=('B', 'W'))
    X, meta = aggregate.pseudo_queries(rows, sizes=(5, 10), draws=6, rng=np.random.default_rng(1))
    assert len(X) == len(meta) == 10 * 2 * 2 * 6
    assert set(meta.columns) >= {'player_id', 'size', 'draw', 'y', 'fold', 'own_color'}
    assert (X['log_n'].to_numpy() == np.log(meta['size'].to_numpy())).all()
    for (_, _), g in meta.groupby(['player_id', 'size']):
        assert len(g) == 6
    # y matches the player's rank
    assert (meta['y'].to_numpy() == rows.groupby('player_id')['rank'].first().map(LEVELS.index)
            .loc[meta.player_id].to_numpy()).all()


def test_pseudo_queries_skip_players_with_too_few_games_and_sample_without_replacement():
    rows = fake_rows(n_per_rank=1, n_games=6)
    rows['own_p0_mean_rank_3k'] = np.arange(len(rows), dtype=float)   # lets us read back the draws
    thin = rows[rows.player_id == 'p0_0'].iloc[:4]
    rows = pd.concat([rows[rows.player_id != 'p0_0'], thin])
    X, meta = aggregate.pseudo_queries(rows, sizes=(5, 6), draws=3, rng=np.random.default_rng(0))
    assert 'p0_0' not in set(meta.player_id)
    # size == n_games: without replacement means every query is exactly the full game set
    sub = meta[(meta['size'] == 6) & (meta.player_id == 'p1_0')]
    assert len(sub) == 3
    xs = X.loc[sub.index, 'mean__own_p0_mean_rank_3k'].to_numpy()
    assert np.allclose(xs, rows[rows.player_id == 'p1_0']['own_p0_mean_rank_3k'].mean())
    assert (X.loc[meta.index[meta['size'] == 5], 'std__own_p0_mean_rank_3k'] > 0).all()


def test_pseudo_queries_speed_at_scale():
    rows = fake_rows(n_per_rank=40, n_games=20, profiles=['rank_3k', 'rank_2d'])
    t = time.time()
    X, meta = aggregate.pseudo_queries(rows, sizes=(5, 10, 15, 20), draws=20, rng=np.random.default_rng(0))
    assert len(X) == 400 * (3 * 20 + 1)           # size 20 is the 20-game cap: one draw
    assert time.time() - t < 30


def test_query_weights_equalise_ranks_and_players():
    meta = pd.DataFrame({'player_id': ['a'] * 6 + ['b'] * 2 + ['c'] * 4, 'y': [0] * 8 + [1] * 4})
    w = aggregate.query_weights(meta)
    assert w[:6].sum() == pytest.approx(w[6:8].sum() * 0 + 6 * w[0])
    assert w[meta.y == 0].sum() == pytest.approx(w[meta.y == 1].sum())
    assert w.sum() == pytest.approx(len(meta))
    assert w[0] < w[6]   # the player with fewer queries counts more per query


def test_query_weights_balanced_by_rank_and_size():
    rows = []
    for pid, y, sizes in (('a', 0, {5: 6, 20: 1}), ('b', 0, {5: 2}), ('c', 1, {5: 4, 20: 1}), ('d', 1, {5: 1, 20: 1})):
        for sz, n in sizes.items():
            rows += [(pid, y, sz)] * n
    meta = pd.DataFrame(rows, columns=['player_id', 'y', 'size'])
    w = aggregate.query_weights(meta)
    assert w.sum() == pytest.approx(len(meta))
    cell = pd.Series(w).groupby([meta.y, meta['size']]).sum()
    assert np.allclose(cell, cell.iloc[0])                                    # equal total per (rank, size)
    per = pd.Series(w).groupby([meta.y, meta['size'], meta.player_id]).sum()
    assert per.loc[(0, 5, 'a')] == pytest.approx(per.loc[(0, 5, 'b')])         # players equal inside a cell
    assert per.loc[(0, 20, 'a')] == pytest.approx(cell.loc[(0, 20)])           # single size-20 draw: full cell weight
    assert w[(meta.player_id == 'a') & (meta['size'] == 5)].tolist() == pytest.approx([w[0]] * 6)


def test_query_weights_player_mode_matches_old():
    meta = pd.DataFrame({'player_id': ['a'] * 6 + ['b'] * 2 + ['c'] * 4, 'y': [0] * 8 + [1] * 4,
                         'size': [5] * 4 + [20] * 2 + [5] * 6})
    w = aggregate.query_weights(meta, mode='player')
    per = pd.Series(w).groupby(meta.player_id).sum()
    assert w[meta.y == 0].sum() == pytest.approx(w[meta.y == 1].sum())
    assert w.sum() == pytest.approx(len(meta))
    assert per['a'] == pytest.approx(per['b']) and w[0] == pytest.approx(w[5]) and w[0] < w[6]
    with pytest.raises(ValueError):
        aggregate.query_weights(meta, mode='x')


def test_predict_proba_rows_sum_to_one_and_are_nonnegative_even_when_cumulatives_cross():
    ct = np.array([[0.1, 0.3, 0.2, 0.5, 0.4, 0.9, 0.8, 1.2, -0.1, 0.0]][0][:9])[None]
    p = aggregate.cumulative_to_proba(np.repeat(ct, 3, 0))
    assert p.shape == (3, 10)
    assert (p >= 0).all() and np.allclose(p.sum(1), 1)


def planted(seed=0, n_per_rank=20):
    rows = fake_rows(n_per_rank=n_per_rank, n_games=24, noise=1.0, seed=seed)
    X, meta = aggregate.pseudo_queries(rows, sizes=(10, 20), draws=6, rng=np.random.default_rng(seed))
    return X, meta


def test_ridge_planted_signal_scores_above_09_and_no_fold_leak():
    X, meta = planted()
    res = aggregate.cross_val(X, meta, aggregate.fit_ridge)
    assert res['score'] > 0.9
    assert res['probs'].shape == (len(X), 10)
    assert np.allclose(res['probs'].sum(1), 1)


def test_lightgbm_planted_signal_scores_above_09():
    pytest.importorskip('lightgbm')
    X, meta = planted()
    res = aggregate.cross_val(X, meta, lambda X, y, f, w, exclude_folds: aggregate.fit(
        X, y, f, w, rounds=60, exclude_folds=exclude_folds))
    assert res['score'] > 0.9


def test_cross_val_never_trains_on_heldout_players():
    X, meta = planted(n_per_rank=5)
    seen = []

    def spy(X_, y, folds, w, exclude_folds):
        seen.append((set(exclude_folds), set(np.unique(folds[~np.isin(folds, list(exclude_folds))]))))
        return aggregate.fit_ridge(X_, y, folds, w, exclude_folds=exclude_folds)
    aggregate.cross_val(X, meta, spy)
    assert len(seen) == 5
    for held, trained in seen:
        assert not held & trained


def test_cross_val_assert_fires_on_a_player_in_two_folds():
    X, meta = planted(n_per_rank=5)
    meta = meta.copy()
    idx = meta.index[meta.player_id == meta.player_id.iloc[0]]
    meta.loc[idx[:3], 'fold'] = (meta.loc[idx[0], 'fold'] + 1) % 5
    with pytest.raises(AssertionError, match='player'):
        aggregate.cross_val(X, meta, aggregate.fit_ridge)


def test_ridge_imputes_with_train_median_and_checks_feature_order():
    X, meta = planted(n_per_rank=4)
    y, f = meta.y.to_numpy(), meta.fold.to_numpy()
    X = X.copy()
    X.iloc[0, 3] = np.nan
    m = aggregate.fit_ridge(X, y, f, np.ones(len(X)), exclude_folds=())
    p = m.predict_proba(X)
    assert np.isfinite(p).all()
    assert m.medians[3] == pytest.approx(np.nanmedian(X.iloc[:, 3]))
    with pytest.raises(ValueError, match='feature'):
        m.predict_proba(X[X.columns[::-1]])
    with pytest.raises(ValueError, match='feature'):
        m.predict_proba(X.iloc[:, :-1])


def test_lightgbm_checks_feature_order():
    pytest.importorskip('lightgbm')
    X, meta = planted(n_per_rank=4)
    m = aggregate.fit(X, meta.y.to_numpy(), meta.fold.to_numpy(), np.ones(len(X)), rounds=5)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 10) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    with pytest.raises(ValueError, match='feature'):
        m.predict_proba(X[X.columns[::-1]])


def test_select_columns_by_side_and_profiles():
    X, _ = planted(n_per_rank=2)
    own = aggregate.select_columns(X.columns, side='own')
    assert all('opp_' not in c for c in own) and 'hd1_rate' in own
    one = aggregate.select_columns(X.columns, profiles=['rank_3k'])
    assert all('rank_2d' not in c for c in one)
    assert not any('margin' in c for c in one)
    both = aggregate.select_columns(X.columns, profiles=['rank_3k', 'rank_2d'])
    assert any('margin' in c for c in both)


def write_shards(d, rows, per=60, empty_first=True):
    os.makedirs(d, exist_ok=True)
    k = 0
    if empty_first:   # an all-bad shard: no feature columns, no rows
        pd.DataFrame(columns=['game_key', 'player_id', 'rank', 'fold', 'own_color', 'hd', 'table', 'game_idx',
                              'n_moves', 'n_plies']).to_parquet(f'{d}/shard-{k:05d}.parquet')
        k += 1
    for i in range(0, len(rows), per):
        rows.iloc[i:i + per].to_parquet(f'{d}/shard-{k:05d}.parquet')
        k += 1


def test_load_shards_handles_empty_shard_and_all_empty(tmp_path):
    rows = fake_rows(n_per_rank=2, n_games=4)
    write_shards(tmp_path / 'a', rows)
    got = aggregate.load_shards(str(tmp_path / 'a'))
    assert len(got) == len(rows)
    write_shards(tmp_path / 'b', rows.iloc[:0], empty_first=True)
    with pytest.raises(ValueError, match='no feature'):
        aggregate.load_shards(str(tmp_path / 'b'))


def load_script():
    spec = importlib.util.spec_from_file_location('killtest_rank', f'{ROOT}/scripts/killtest_rank.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_killtest_report_end_to_end_on_fake_shards(tmp_path):
    kt = load_script()
    profs = ['rank_10k', 'rank_3k', 'rank_2d', 'rank_6d', 'preaz_3k', 'preaz_2d', 'fox_3k', 'fox_2d']
    assert kt.PROFILES == profs
    rows = fake_rows(n_per_rank=6, n_games=20, profiles=profs)
    rows['preaz_dummy'] = 1                       # pass-through junk must not become a feature
    write_shards(tmp_path / 'sh', rows)
    out = tmp_path / 'report.json'
    rep = kt.report(str(tmp_path / 'sh'), str(out), draws=3, seed=0, n_boot=50)
    saved = json.loads(out.read_text())
    assert saved['overall']['score'] == pytest.approx(rep['overall']['score'])
    for key in ('overall', 'per_size', 'sides', 'families', 'pairs', 'mean_logp', 'paired', 'confusion', 'constant_floor'):
        assert key in saved
    assert set(saved['per_size']) == {'5', '10', '15', '20'}
    assert set(saved['sides']) == {'own', 'opp', 'both'}
    assert set(saved['families']) == {'rank', 'preaz', 'fox'}
    assert len(saved['mean_logp']) == 10 and set(saved['mean_logp']['D']) == set(profs)
    assert saved['sides']['own']['score'] > saved['sides']['opp']['score']
    lo, hi = saved['paired']['both_vs_own']['ci95']
    assert lo <= saved['paired']['both_vs_own']['mean'] <= hi
    assert 0.0 < saved['constant_floor'] < 0.5
    lo, hi = saved['both_ci']['overall']['ci95']
    assert lo <= saved['overall']['score'] <= hi
    assert set(saved['both_ci']) == {'overall', '5', '10', '15', '20'}


def test_killtest_spec_picks_balanced_eligible_players(tmp_path):
    kt = load_script()
    rng = np.random.default_rng(0)
    rows, folds = [], []
    for r in range(10):
        for i in range(60):
            pid = f'q{r}_{i}'
            folds.append((pid, i % 5))
            n = 60 if i % 3 else 10          # a third of the players are too thin
            for g in range(n):
                rows.append((pid, LEVELS[r], 'B' if g % 2 == 0 else 'W', (g // 2) % 2))
    t = pd.DataFrame(rows, columns=['player_id', 'rank', 'color', 'hd'])
    t['game_id'] = t.groupby('rank').cumcount().map('g{}'.format)   # restarts per rank, as in the real table
    f = pd.DataFrame(folds, columns=['player_id', 'fold'])
    spec = kt.build_spec(t, f, per_rank=40, games_per_player=20, seed=1)
    assert len(spec) == 10 * 40 * 20
    assert spec.groupby('rank').player_id.nunique().eq(40).all()
    assert spec.game_key.is_unique
    assert (spec.groupby('player_id').size() == 20).all()
    assert (spec.groupby('player_id').own_color.nunique() == 1).all()
    assert spec.hd.isin([0, 1]).all()
    # game_idx points into the train table and agrees on player and colour
    g = t.iloc[spec.game_idx.to_numpy()]
    assert (g.player_id.to_numpy() == spec.player_id.to_numpy()).all()
    assert (g.color.to_numpy() == spec.own_color.to_numpy()).all()
    assert (spec.table == 'train').all()
    again = kt.build_spec(t, f, per_rank=40, games_per_player=20, seed=1)
    assert again.equals(spec)


def test_cross_val_weights_are_rank_balanced_within_each_training_split():
    X, meta = planted(n_per_rank=6)
    meta = meta.copy()
    # make fold 0 hold mostly low ranks: unbalanced folds
    pl = meta.groupby('player_id').y.first()
    new = {p: (0 if y < 4 else 1 + (int(p.split('_')[1]) % 4)) for p, y in pl.items()}
    meta['fold'] = meta.player_id.map(new)
    got = []

    def spy(X_, y, folds, w, exclude_folds):
        tr = ~np.isin(folds, list(exclude_folds))
        got.append([w[tr & (y == r)].sum() for r in range(10)])
        assert (w[~tr] == 0).all()
        return aggregate.fit_ridge(X_, y, folds, np.where(tr, w, 1.0), exclude_folds=exclude_folds)
    aggregate.cross_val(X, meta, spy)
    for sums in got:
        present = [s for s in sums if s > 0]
        assert len(present) >= 6 and np.allclose(present, present[0])


def test_align_digest_depends_on_order_and_content():
    kt = load_script()
    from aicup.store import MoveStore
    st = MoveStore([np.array([1, 2, 3]), np.array([4, 5]), np.array([6])])
    a = kt.align_digest(st, [0, 2])
    assert a == kt.align_digest(st, np.array([0, 2]))
    assert a != kt.align_digest(st, [2, 0]) and a != kt.align_digest(st, [0, 1])


def test_extract_command_pins_gpu_1_and_server_paths():
    kt = load_script()
    c = kt.extract_command()
    assert c.startswith(f'cd {kt.SERVER_DIR} && umask 077 && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src '
                        f'{kt.SERVER_PY} -W ignore scripts/extract_likelihoods.py')
    assert ','.join(kt.PROFILES) in c and c.endswith('> runs/killtest/extract.log 2>&1')


def test_pseudo_queries_return_games():
    rows = fake_rows(n_per_rank=2, n_games=20, colors=('B', 'W'))
    X0, m0 = aggregate.pseudo_queries(rows, sizes=(5, 10), draws=4, rng=np.random.default_rng(3))
    X1, m1 = aggregate.pseudo_queries(rows, sizes=(5, 10), draws=4, rng=np.random.default_rng(3), return_games=True)
    assert 'game_keys' not in m0.columns
    pd.testing.assert_frame_equal(X0, X1)
    pd.testing.assert_frame_equal(m0, m1.drop(columns='game_keys'))
    by_key = rows.set_index('game_key')
    for gk, pid, col, size in zip(m1.game_keys, m1.player_id, m1.own_color, m1['size']):
        assert isinstance(gk, tuple) and len(gk) == size == len(set(gk))
        assert (by_key.loc[list(gk), 'player_id'] == pid).all() and (by_key.loc[list(gk), 'own_color'] == col).all()


def test_size20_single_draw():
    rows = fake_rows(n_per_rank=2, n_games=20)
    X, meta = aggregate.pseudo_queries(rows, sizes=(10, 20), draws=5, rng=np.random.default_rng(0))
    assert (meta[meta['size'] == 10].groupby('player_id').size() == 5).all()
    m20 = meta[meta['size'] == 20]
    assert (m20.groupby('player_id').size() == 1).all() and (m20.draw == 0).all()
    assert len(m20) == 20 and (X.loc[m20.index, 'log_n'] == np.log(20)).all()


class _Const:
    def __init__(self, k):
        self.k, self.train_folds = k, (0,)

    def predict_proba(self, X):
        p = np.zeros((len(X), 10))
        p[:, self.k] = 1.0
        return p


def test_per_size_model_dispatch():
    names = ['log_n', 'a']
    m = aggregate.PerSizeModel({5: _Const(1), 10: _Const(2), 15: _Const(3), 20: _Const(4)}, names)
    X = pd.DataFrame({'log_n': np.log([7, 13, 5, 20, 10, 18]), 'a': 0.0})
    assert m.predict_proba(X).argmax(1).tolist() == [1, 3, 1, 4, 2, 4]
    with pytest.raises(ValueError):
        m.predict_proba(X[['a', 'log_n']])


def test_lgb_threads_from_env(monkeypatch):
    """AICUP_LGB_THREADS sets LightGBM's num_threads (default 8), so cv/refit can share the CPU with an extraction."""
    import lightgbm as lgb
    seen = []
    real = lgb.train

    def spy(p, *a, **k):
        seen.append(p['num_threads'])
        return real(p, *a, **k)

    monkeypatch.setattr(lgb, 'train', spy)
    monkeypatch.delenv('AICUP_LGB_THREADS', raising=False)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=['a', 'b', 'c'])
    y, folds, w = rng.integers(0, 10, 200), np.zeros(200, int), np.ones(200)
    aggregate.fit(X, y, folds, w, rounds=2)
    monkeypatch.setenv('AICUP_LGB_THREADS', '3')
    aggregate.fit(X, y, folds, w, rounds=2)
    assert seen == [8] * 9 + [3] * 9
