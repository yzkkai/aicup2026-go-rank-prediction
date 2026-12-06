"""Training tooling (scripts/train_rank.py) and one-command prediction (scripts/predict_rank.py)."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import predict_rank  # noqa: E402
import train_rank  # noqa: E402
from aicup import aggregate, extract  # noqa: E402
from aicup.metrics import LEVELS  # noqa: E402
from test_aggregate import fake_rows  # noqa: E402
from test_extract import StubModel, fake_profile_row, sgf, stub_features  # noqa: E402,F401

PROFILES = ['rank_3k', 'rank_2d']


# ---------- balanced scoring ----------

def test_balanced_score_known_toy_case():
    meta = pd.DataFrame({'player_id': ['a', 'a', 'b', 'c'], 'y': [0, 0, 0, 1], 'size': 5})
    pq = np.array([1.0, 0.0, 1.0, 0.0])          # a: 0.5, b: 1 -> cell 0.75; c: 0 -> cell 0
    cells = train_rank.cell_scores(meta, {'m': pq})
    assert train_rank.balanced(cells)['m']['overall'] == pytest.approx(0.375)
    assert pq.mean() == 0.5                      # the unweighted mean would misstate it


def test_bootstrap_is_over_players_and_paired():
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({'player_id': np.repeat(np.arange(40), 2), 'y': np.repeat(np.arange(40) % 2, 2), 'size': 5})
    a = rng.random(80)
    cells = train_rank.cell_scores(meta, {'a': a, 'b': a - 0.1})
    boot = train_rank.bootstrap(cells, n_boot=200, rng=np.random.default_rng(1))
    d = boot['overall']['a'] - boot['overall']['b']
    assert d.min() == pytest.approx(0.1) and d.max() == pytest.approx(0.1)    # identical resamples for both models


def test_bootstrap_survives_a_one_player_cell_and_small_cells_are_dropped():
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({'player_id': list(range(30)) + [0], 'y': 0, 'size': [5] * 30 + [10]})
    cells = train_rank.cell_scores(meta, {'a': rng.random(31)})         # size 10 holds one player of thirty
    boot = train_rank.bootstrap(cells, n_boot=200, rng=np.random.default_rng(1))
    assert np.isfinite(train_rank._ci(boot['overall']['a'])).all()      # draws without that player gave NaN before
    logs = []
    kept = train_rank.drop_small_cells(cells, 5, log=logs.append)
    assert set(kept.index.get_level_values('size')) == {5} and 'dropped' in ' '.join(logs)
    assert train_rank.balanced(kept)['a']['overall'] == pytest.approx(cells.xs(5, level='size')['a'].mean())
    assert train_rank.drop_small_cells(kept, 5, log=logs.append) is kept   # nothing to drop: unchanged


def test_val_matrix_scores_an_all_bad_query_with_the_fallback():
    cols = ['own_p0_mean']
    s = [sgf(40 + i) for i in range(3)]
    key = lambda x: 'val:' + hashlib.sha1(x.encode()).hexdigest()          # noqa: E731
    vrows = pd.DataFrame({'game_key': [key(s[0])], 'own_p0_mean': [0.5], 'hd': [0]})
    q = pd.DataFrame({'question_id': ['a', 'b'], 'num_games': [1, 1], 'sgf_1': [s[0], s[1]]})
    ans = pd.DataFrame({'question_id': ['a', 'b'], 'rank': ['2D', '2D'], 'player_id': ['p', 'p']})
    X, meta, cnt = train_rank.val_matrix(vrows, {key(s[1])}, q, ans, cols)
    assert cnt == {'pending': 0, 'unusable': 1, 'used': 1}
    assert meta.fb.tolist() == [False, True] and len(X) == 2


# ---------- spec builder ----------

def spec_inputs():
    rng = np.random.default_rng(0)
    rows, folds = [], []
    ranks = ['1D', '2D']

    def add(pid, colour, n, hd=0, rank='1D'):
        for _ in range(n):
            rows.append((pid, f'g{len(rows)}', rank, colour, hd))

    for i in range(20):                    # both colours >= 20 games: colour comes from the balancing draw
        add(f'both{i}', 'B', 25, rank=ranks[i % 2])
        add(f'both{i}', 'W', 22, rank=ranks[i % 2])
        folds.append((f'both{i}', i % 5))
    for i in range(6):                     # one colour, below the cap; the other colour has fewer games
        add(f'few{i}', 'W', 8 + i, rank='2D')
        add(f'few{i}', 'B', 3, rank='2D')
        folds.append((f'few{i}', i % 5))
    add('tiny', 'B', 4)                    # < 5 games: out
    add('handi', 'B', 30, hd=2)            # only HD 2 games: out
    folds += [('tiny', 0), ('handi', 1)]
    for i in range(3):                     # held-out players: 2 pid (-> heldout), 1 rank player (-> val only)
        add(f'held{i}', 'W', 30, rank='2D')
    train = pd.DataFrame(rows, columns=['player_id', 'game_id', 'rank', 'color', 'hd'])
    heldout = ['held0', 'held1', 'held2']
    players = pd.DataFrame({'player_id': ['held2'], 'rank': ['2D'], 'usable': True})
    s = [sgf(40 + i) for i in range(3)]
    q = pd.DataFrame({'question_id': ['v0', 'v1'], 'num_games': [3, 2],
                      'sgf_1': [s[0], s[1]], 'color_1': 'W', 'sgf_2': [s[1], s[2]], 'color_2': 'W',
                      'sgf_3': [s[2], ''], 'color_3': ['W', '']})      # v1 repeats two games of v0
    ans = pd.DataFrame({'question_id': ['v0', 'v1'], 'rank': ['2D', '2D'], 'player_id': ['held2', 'held2']})
    return train, pd.DataFrame(folds, columns=['player_id', 'fold']), heldout, players, q, ans


def test_spec_builder_purity_cap_split_and_balance():
    train, folds, heldout, players, q, ans = spec_inputs()
    spec = train_rank.build_full_spec(train, folds, heldout, players, q, ans, seed=3)
    assert spec.game_key.is_unique
    assert set(spec.split) == {'train', 'val', 'heldout'}
    tr = spec[spec.split == 'train']
    assert (tr.groupby('player_id').own_color.nunique() == 1).all()                    # colour purity
    assert tr.groupby('player_id').size().max() == 20                                   # cap
    assert not set(tr.player_id) & {'tiny', 'handi'}
    assert (tr.hd.isin([0, 1])).all()
    assert (spec[spec.split == 'train'].fold >= 0).all()
    assert (spec[spec.split != 'train'].fold == -1).all()
    assert not set(spec[spec.fold >= 0].player_id) & set(heldout)                       # no val/heldout in a fold
    both = tr[tr.player_id.str.startswith('both')].drop_duplicates('player_id')
    assert both.own_color.eq('B').sum() == 14      # 8 fixed White players + 20 free ones: 14 B / 14 W overall
    few = tr[tr.player_id.str.startswith('few')]
    assert (few.own_color == 'W').all()                                                  # colour with more games
    ho = spec[spec.split == 'heldout']
    assert set(ho.player_id) == {'held0', 'held1'} and ho.groupby('player_id').size().eq(20).all()
    val = spec[spec.split == 'val']
    assert len(val) == 3 and (val.sgf.str.len() > 0).all() and (val.player_id == 'held2').all()
    assert val.game_key.str.startswith('val:').all()
    assert val.game_key.iloc[0] == 'val:' + hashlib.sha1(val.sgf.iloc[0].encode()).hexdigest()
    assert (val['rank'] == '2D').all() and (val.own_color == 'W').all()
    again = train_rank.build_full_spec(train, folds, heldout, players, q, ans, seed=3)
    pd.testing.assert_frame_equal(spec, again)                                           # deterministic, shuffled
    assert spec.split.iloc[:30].nunique() > 1


def test_spec_colour_balance_over_all_players():
    train, folds, heldout, players, q, ans = spec_inputs()
    spec = train_rank.build_full_spec(train, folds, heldout, players, q, ans, seed=1)
    one = spec[spec.split != 'val'].drop_duplicates('player_id')
    c = one.own_color.value_counts()
    # 20 free players are split so that all players come out balanced as far as the fixed ones allow
    assert abs(c['B'] - c['W']) <= 1


# ---------- refit / head file ----------

def write_shards(path, **kw):
    rows = fake_rows(**kw)
    os.makedirs(path, exist_ok=True)
    rows.to_parquet(f'{path}/shard-00000.parquet')
    with open(f'{path}/manifest.json', 'w') as f:
        json.dump({'profiles': PROFILES, 'ply_step': 3, 'code_version': extract.CODE_VERSION}, f)
    return rows


@pytest.mark.parametrize('head', ['ridge', 'lgb'])
def test_refit_pickles_a_head_that_predicts(tmp_path, head):
    write_shards(tmp_path / 's', n_per_rank=6, n_games=20, colors=('B',))
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), head, True, out, draws=2, log=lambda *_: None)
    h = aggregate.load_head(out)
    assert h['profiles'] == PROFILES and h['ply_step'] == 3 and h['kind'] == head and h['no_hd']
    assert 'hd1_rate' not in h['names'] and h['names'] == sorted(h['names'])
    rows = fake_rows(n_per_rank=1, n_games=5, seed=9)
    G = rows[h['cols']].to_numpy(float)[:5]
    X = aggregate.query_matrix([G], [rows.hd.to_numpy()[:5]], h['cols'])[h['names']]
    p = h['model'].predict_proba(X)
    assert p.shape == (1, 10) and p.sum() == pytest.approx(1)


def test_refit_uses_val_and_heldout_players_and_missing_split_is_train(tmp_path):
    rows = write_shards(tmp_path / 's', n_per_rank=6, n_games=20)
    assert 'split' not in rows
    rows['split'] = np.where(rows.player_id.str.endswith('_5'), 'heldout', 'train')
    rows['fold'] = np.where(rows.split == 'heldout', -1, rows.fold)
    rows.to_parquet(tmp_path / 's' / 'shard-00000.parquet')
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'ridge', False, out, draws=2, log=lambda *_: None)
    assert aggregate.load_head(out)['model'].train_folds == (0, 1, 2, 3, 4)       # -1 players got real folds
    assert 'hd1_rate' in aggregate.load_head(out)['names']


def test_head_with_unknown_format_is_refused(tmp_path):
    import pickle
    p = tmp_path / 'h.pkl'
    with open(p, 'wb') as f:
        pickle.dump({'format': 999}, f)
    with pytest.raises(ValueError, match='format'):
        aggregate.load_head(str(p))


def test_cv_runs_on_partial_shards_and_scores_val_queries(tmp_path):
    rows = write_shards(tmp_path / 's', n_per_rank=10, n_games=20)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), log=lambda *_: None)
    assert set(res['variants']) == {'ridge', 'ridge_nohd', 'ridge_own', 'ridge_per_size'}
    assert 0 <= res['variants']['ridge']['overall'] <= 1
    assert 'ci95' in res['variants']['ridge'] and 'paired' in res and res['learning_curve']
    assert json.load(open(tmp_path / 'r.json'))['n_queries'] == res['n_queries']
    assert res['val'] is None                                                   # no split=val rows


def write_val(tmp_path, rows):
    rng = np.random.default_rng(5)
    val, qs, ans = [], [], []
    for r in range(10):
        for j in range(2):
            pid, games = f'v{r}_{j}', [sgf(30 + r * 10 + j * 3 + g) for g in range(10)]
            for s in games:
                rec = rows.iloc[0].to_dict()
                rec.update(player_id=pid, rank=LEVELS[r], fold=-1, split='val', own_color='B', hd=0,
                           game_key='val:' + hashlib.sha1(s.encode()).hexdigest())
                rec.update({c: rng.normal(r, 1) for c in aggregate.game_columns(rows)})
                val.append(rec)
            q = {'question_id': f'v{r}_{j}', 'num_games': 10}
            q.update({f'sgf_{i + 1}': s for i, s in enumerate(games)} | {f'color_{i + 1}': 'B' for i in range(10)})
            qs.append(q)
            ans.append({'question_id': f'v{r}_{j}', 'rank': LEVELS[r], 'player_id': pid})
    rows['split'] = 'train'
    pd.concat([rows, pd.DataFrame(val)], ignore_index=True).to_parquet(tmp_path / 's' / 'shard-00000.parquet')
    pd.DataFrame(qs).to_csv(tmp_path / 'rank_queries.csv', index=False)
    pd.DataFrame(ans).to_csv(tmp_path / 'rank_answers.csv', index=False)


def test_cv_scores_val_queries_through_the_test_path(tmp_path):
    rows = write_shards(tmp_path / 's', n_per_rank=10, n_games=20)
    write_val(tmp_path, rows)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), val_dir=str(tmp_path), min_players=1, log=lambda *_: None)
    assert res['val']['counts'] == {'pending': 0, 'unusable': 0, 'used': 20}
    assert set(res['val']['variants']) == {'ridge', 'ridge_nohd', 'ridge_own', 'ridge_per_size'}
    assert res['val']['variants']['ridge']['overall'] > 0.1                       # the signal is planted in the means


# ---------- predict_rank ----------

def make_tests_dir(path, n=20, bad=()):
    """n queries, half public, half private; query i has 5 + i % 4 * 5 games, White for odd i."""
    os.makedirs(path, exist_ok=True)
    for grp, rng_ in (('public', range(0, n // 2)), ('private', range(n // 2, n))):
        recs = []
        for i in rng_:
            k = 5 + (i % 4) * 5
            rec = {'question_id': f'{grp[:3]}_{i}' if grp == 'public' else f'priv_{i}', 'num_games': k}
            for j in range(1, 21):
                rec[f'sgf_{j}'] = sgf(30 + (i * 7 + j * 11) % 90, 'HD[1]' if j % 4 == 0 else 'HD[0]') if j <= k else ''
                rec[f'color_{j}'] = ('W' if i % 2 else 'B') if j <= k else ''
            if i in bad:
                rec['sgf_1'] = sgf(7)                       # marker: unreplayable
            recs.append(rec)
        pd.DataFrame(recs).to_csv(f'{path}/rank_prediction_test_{grp}.csv', index=False)


class Counting(StubModel):
    def __init__(self):
        self.calls = 0

    def move_logp(self, bin, glob, moves, rows):
        self.calls += 1
        return super().move_logp(bin, glob, moves, rows)


def make_head(tmp_path):
    write_shards(tmp_path / 's', n_per_rank=6, n_games=20, profiles=PROFILES)
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'ridge', False, out, draws=2, log=lambda *_: None)
    return out


def run_predict(tests, head, out, cache, model=None, **kw):
    model = model or Counting()
    df = predict_rank.run(str(tests), head, str(out), str(cache), lambda: model, 'stubckpt',
                          feature_iter=stub_features, log=lambda *_: None, **kw)
    return df, model


def test_twenty_queries_one_valid_row_each_and_rerun_after_cache_loss_is_identical(tmp_path):
    make_tests_dir(tmp_path / 't')
    head = make_head(tmp_path)
    df, m1 = run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c')
    assert len(df) == 20 and list(df.columns) == ['question_id', 'pred_rank']
    assert df.pred_rank.isin(LEVELS).all() and df.question_id.is_unique
    assert df.question_id.tolist()[:10] == [f'pub_{i}' for i in range(10)]              # public first, file order
    assert df.question_id.tolist()[10:] == [f'priv_{i}' for i in range(10, 20)]
    first = open(tmp_path / 'o.csv').read()
    assert pd.read_csv(tmp_path / 'o.csv').equals(df)
    files = sorted(os.listdir(tmp_path / 'c'))
    cached = [f for f in files if f.endswith('.npz')]
    assert len(cached) == 20 and not [f for f in files if f.endswith('.tmp')]
    for f in cached[::2]:
        os.remove(tmp_path / 'c' / f)
    df2, m2 = run_predict(tmp_path / 't', head, tmp_path / 'o2.csv', tmp_path / 'c')
    assert open(tmp_path / 'o2.csv').read() == first and df2.equals(df)
    assert 0 < m2.calls < m1.calls                                                      # only the lost half recomputed
    df3, m3 = run_predict(tmp_path / 't', head, tmp_path / 'o3.csv', tmp_path / 'c')
    assert m3.calls == 0 and df3.equals(df)                                              # full cache: model never used


def test_cache_is_keyed_by_content_not_by_head_or_name(tmp_path):
    make_tests_dir(tmp_path / 't')
    head = make_head(tmp_path)
    run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c')
    # same cache, another ckpt id: the stored features are not reused
    m = Counting()
    predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o2.csv'), str(tmp_path / 'c'), lambda: m, 'other',
                     feature_iter=stub_features, log=lambda *_: None)
    assert m.calls > 0


def test_white_query_own_and_opp_are_swapped_relative_to_black(tmp_path):
    games = [sgf(60 + 5 * i) for i in range(5)]
    (tmp_path / 't').mkdir()
    for grp, qid, colour in (('public', 'pub_b', 'B'), ('private', 'priv_w', 'W')):
        rec = {'question_id': qid, 'num_games': 5}
        for j in range(1, 21):
            rec[f'sgf_{j}'] = games[j - 1] if j <= 5 else ''
            rec[f'color_{j}'] = colour if j <= 5 else ''
        pd.DataFrame([rec]).to_csv(tmp_path / 't' / f'rank_prediction_test_{grp}.csv', index=False)
    head = make_head(tmp_path)
    run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c')
    b, w = (np.load(tmp_path / 'c' / f'{q}.npz') for q in ('pub_b', 'priv_w'))
    cols = [str(c) for c in b['cols']]
    own = [i for i, c in enumerate(cols) if c.startswith('own_p0_mean')]
    opp = [cols.index(cols[i].replace('own_', 'opp_', 1)) for i in own]
    assert np.allclose(b['G'][:, own], w['G'][:, opp], equal_nan=True)
    assert np.allclose(b['G'][:, opp], w['G'][:, own], equal_nan=True)
    assert not np.allclose(b['G'][:, own], b['G'][:, opp], equal_nan=True)


def test_bad_game_keeps_the_query_and_all_bad_gets_fallback(tmp_path):
    make_tests_dir(tmp_path / 't', n=4)
    pub = pd.read_csv(tmp_path / 't' / 'rank_prediction_test_public.csv', dtype=str, keep_default_na=False)
    pub.loc[1, 'num_games'] = '5'
    pub.loc[0, 'sgf_1'] = sgf(7)                                       # one bad game among five
    for j in range(1, 6):
        pub.loc[1, f'sgf_{j}'] = sgf(7)                                # every game bad
    pub.to_csv(tmp_path / 't' / 'rank_prediction_test_public.csv', index=False)
    head = make_head(tmp_path)
    logs = []
    df = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting,
                          'stubckpt', feature_iter=stub_features, log=logs.append)
    assert len(df) == 4 and df.pred_rank.isin(LEVELS).all()
    fb = LEVELS[int(aggregate.expected_score_decode(np.full((1, 10), 0.1))[0])]
    assert df.pred_rank[1] == fb
    c0 = np.load(tmp_path / 'c' / f'{pub.question_id[0]}.npz')
    assert len(c0['G']) == 4 and int(c0['n_bad']) == 1
    assert len(np.load(tmp_path / 'c' / f'{pub.question_id[1]}.npz')['G']) == 0
    text = '\n'.join(map(str, logs))
    assert 'fallback' in text and 'bad games' in text


def test_limit_queries_and_missing_columns(tmp_path):
    make_tests_dir(tmp_path / 't')
    head = make_head(tmp_path)
    df, _ = run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c', limit=7)
    assert len(df) == 7
    pd.read_csv(tmp_path / 't' / 'rank_prediction_test_public.csv').drop(columns=['sgf_2']).to_csv(
        tmp_path / 't' / 'rank_prediction_test_public.csv', index=False)
    with pytest.raises(ValueError, match='sgf_2'):
        run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c2')


def test_head_ply_step_and_profiles_come_from_the_head(tmp_path):
    make_tests_dir(tmp_path / 't', n=2)
    head = make_head(tmp_path)
    seen = []

    class Rec(Counting):
        def move_logp(self, bin, glob, moves, rows):
            seen.append(np.asarray(rows).shape[1])
            return super().move_logp(bin, glob, moves, rows)

    run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c', model=Rec())
    assert set(seen) == {2}                                                  # the head's two profiles


def test_hd_reaches_the_feature_job_and_chunks_do_not_change_the_output(tmp_path):
    make_tests_dir(tmp_path / 't')
    head = make_head(tmp_path)
    hds = []

    def spy(jobs, *a, **k):
        jobs = list(jobs)
        hds.extend(j[2] for j in jobs)
        return stub_features(jobs, *a, **k)

    df1 = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o1.csv'), str(tmp_path / 'c1'), Counting,
                           'stubckpt', feature_iter=spy, log=lambda *_: None, chunk=50)
    assert len(df1) == 20 and set(hds) == {0, 1}                                  # HD reaches the feature job
    df2 = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o2.csv'), str(tmp_path / 'c2'), Counting,
                           'stubckpt', feature_iter=stub_features, log=lambda *_: None, chunk=3)   # 20 queries: 7 chunks
    assert open(tmp_path / 'o1.csv').read() == open(tmp_path / 'o2.csv').read()
    for f in os.listdir(tmp_path / 'c1'):
        a, b = np.load(tmp_path / 'c1' / f), np.load(tmp_path / 'c2' / f)
        assert np.array_equal(a['G'], b['G'], equal_nan=True) and np.array_equal(a['hd'], b['hd'])


def test_test_queries_use_the_pseudo_query_code_path():
    rows = fake_rows(n_per_rank=1, n_games=10, seed=4)
    rows = rows[rows.player_id == 'p3_0']
    cols = aggregate.game_columns(rows)
    X, meta = aggregate.pseudo_queries(rows, sizes=(10,), draws=1, rng=np.random.default_rng(0), cols=cols)
    Xq = aggregate.query_matrix([rows[cols].to_numpy(float)], [rows.hd.to_numpy()], cols)
    assert list(Xq.columns) == list(X.columns)
    np.testing.assert_allclose(Xq.to_numpy(), X.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_head_sha_and_kind_are_logged_and_refresh_redownloads(tmp_path, monkeypatch):
    make_tests_dir(tmp_path / 't', n=2)
    head = make_head(tmp_path)
    logs = []
    predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting, 'k',
                     feature_iter=stub_features, log=logs.append)
    assert f'kind ridge, sha256 {extract._sha256(head)}' in '\n'.join(logs)
    import urllib.request
    got = []
    monkeypatch.setattr(urllib.request, 'urlretrieve', lambda u, d: (got.append(u), open(d, 'wb').write(open(head, 'rb').read())))
    os.makedirs(tmp_path / 'dl')
    for refresh, n in ((False, 1), (False, 1), (True, 2)):
        predict_rank.fetch_head('https://x/h.pkl?a=1&b=2', str(tmp_path / 'dl'), refresh)
        assert len(got) == n


def test_ckpt_identity_uses_the_pinned_sha_for_the_standard_name_only(tmp_path):
    from aicup import humansl
    pinned = [l.split('=')[1].strip() for l in open(os.path.join(predict_rank.ROOT, 'scripts', 'fetch_katago.sh'))
              if l.startswith('CKPT_SHA=')][0]
    std = tmp_path / os.path.basename(humansl.CKPT)
    std.write_bytes(b'migrated')
    assert predict_rank.ckpt_identity(str(std)) == pinned
    other = tmp_path / 'my.ckpt'
    other.write_bytes(b'abc')
    assert predict_rank.ckpt_identity(str(other)) == extract._sha256(str(other)) != pinned


def test_oof_out_columns(tmp_path):
    write_shards(tmp_path / 's', n_per_rank=10, n_games=20, colors=('B', 'W'))
    oof = str(tmp_path / 'oof.parquet')
    kw = dict(draws=2, heads=('ridge',), n_boot=20, sizes=(5, 10, 20), log=lambda *_: None)
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), oof_out=oof, **kw)
    o = pd.read_parquet(oof)
    assert list(o.columns[:7]) == ['player_id', 'size', 'draw', 'y', 'fold', 'own_color', 'game_keys']
    assert len(o) == res['n_queries']
    for v in ('ridge', 'ridge_nohd', 'ridge_own', 'ridge_per_size'):
        P = o[[f'p_{v}_{k}' for k in range(10)]].to_numpy()
        assert np.allclose(P.sum(1), 1) and (P >= 0).all()
    assert (o.groupby('player_id').fold.nunique() == 1).all()
    assert all(len(g) == s for g, s in zip(o.game_keys, o['size']))
    assert (o[o['size'] == 20].groupby(['player_id', 'own_color']).size() == 1).all()
    assert {'ridge_per_size_vs_ridge', 'ridge_own_vs_ridge'} <= set(res['paired'])
    assert np.array(res['confusion']['counts']).shape == (10, 10)
    train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r2.json'), oof_out=str(tmp_path / 'oof2.parquet'), **kw)
    o2 = pd.read_parquet(tmp_path / 'oof2.parquet')
    pd.testing.assert_frame_equal(o, o2)                                      # deterministic for a seed


def test_cv_weight_modes_add_pw_variant(tmp_path):
    rows = write_shards(tmp_path / 's', n_per_rank=10, n_games=20)
    write_val(tmp_path, rows)
    oof, vo = str(tmp_path / 'oof.parquet'), str(tmp_path / 'val.parquet')
    res = train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                        sizes=(5, 10), val_dir=str(tmp_path), min_players=1, oof_out=oof, val_out=vo,
                        weight_modes=('cell', 'player'), log=lambda *_: None)
    assert 'ridge_pw' in res['variants'] and 'ridge_pw_vs_ridge' in res['paired']
    assert 'p_ridge_pw_9' in pd.read_parquet(oof).columns and 'p_ridge_pw_9' in pd.read_parquet(vo).columns
    assert 'ridge_pw' in res['val']['variants']


def test_val_out_rows(tmp_path):
    rows = write_shards(tmp_path / 's', n_per_rank=10, n_games=20)
    write_val(tmp_path, rows)
    vo = str(tmp_path / 'val.parquet')
    train_rank.cv(str(tmp_path / 's'), str(tmp_path / 'r.json'), draws=2, heads=('ridge',), n_boot=20,
                  sizes=(5, 10), val_dir=str(tmp_path), min_players=1, val_out=vo, log=lambda *_: None)
    v = pd.read_parquet(vo)
    ids = pd.read_csv(tmp_path / 'rank_queries.csv').question_id.tolist()
    assert v.question_id.tolist() == ids and v['size'].eq(10).all() and len(v) == 20
    assert v.y.tolist() == [int(i[1]) for i in ids]
    P = v[[f'p_ridge_per_size_{k}' for k in range(10)]].to_numpy()
    assert np.allclose(P.sum(1), 1)
    assert {f'p_ridge_nohd_{k}' for k in range(10)} <= set(v.columns)


def test_refit_per_size_pickles_through_head_format_1(tmp_path):
    write_shards(tmp_path / 's', n_per_rank=6, n_games=20)
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'ridge', False, out, draws=2, per_size=True, log=lambda *_: None)
    h = aggregate.load_head(out)
    assert h['format'] == 1 and isinstance(h['model'], aggregate.PerSizeModel)
    rows = fake_rows(n_per_rank=1, n_games=7, seed=9)
    X = aggregate.query_matrix([rows[h['cols']].to_numpy(float)[:7]], [rows.hd.to_numpy()[:7]], h['cols'])[h['names']]
    assert h['model'].predict_proba(X).shape == (1, 10)


# ---------- test set through the v2 path: games spec, predict_rank --rows ----------

def rows_dir_from_spec(tmp_path, spec, names=PROFILES, step=3):
    """A-format rows of the test spec (what v2_to_a gives from the test v2 store; here A's extractor)."""
    spec.to_parquet(tmp_path / 'test_games.parquet')
    extract.run(tmp_path / 'test_games.parquet', names, step, tmp_path / 'rows', StubModel(), shard_size=7,
                feature_iter=stub_features, log=lambda *_: None)
    return str(tmp_path / 'rows')


def no_model():
    raise AssertionError('the --rows path must not load the model')


def test_test_spec_layout_keys_and_pools(tmp_path):
    make_tests_dir(tmp_path / 't', n=6)
    spec = predict_rank.spec_of_tests(str(tmp_path / 't'))
    want = ['table', 'game_idx', 'game_key', 'own_color', 'hd', 'player_id', 'rank', 'fold', 'split', 'sgf']
    assert list(spec.columns) == want + ['pool']                         # runs/rank_full/games.parquet + pool
    qs = predict_rank.read_queries(str(tmp_path / 't'))
    assert len(spec) == sum(len(g) for _, g in qs) and spec.game_key.is_unique
    q, g = qs[1]                                                         # pub_1: White, 10 games
    sub = spec[spec.player_id == q]
    assert sub.game_key.tolist() == [f'{q}|{i}' for i in range(len(g))]
    assert sub.sgf.tolist() == [s for s, _ in g] and (sub.own_color == 'W').all()
    assert sub.hd.tolist() == [predict_rank.hd_value(s) for s, _ in g] and sub.hd.max() == 1
    assert (spec.split == 'test').all() and set(spec.pool) == {'public', 'private'}
    assert (spec.pool == np.where(spec.player_id.str.startswith('pub_'), 'public', 'private')).all()
    extract._check_spec(spec)


@pytest.mark.parametrize('n_bad', [(), (3,)])
def test_rows_path_equals_the_extracting_path(tmp_path, n_bad):
    make_tests_dir(tmp_path / 't', n=20, bad=n_bad)
    head = make_head(tmp_path)
    df, _ = run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c')
    rows = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')))
    df2 = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o2.csv'), str(tmp_path / 'c2'), no_model,
                           'stubckpt', log=lambda *_: None, rows=rows)
    assert df2.equals(df)
    assert open(tmp_path / 'o2.csv').read() == open(tmp_path / 'o.csv').read()


def test_rows_path_missing_games_use_what_remains_and_none_gets_fallback(tmp_path):
    make_tests_dir(tmp_path / 't', n=4)
    head = make_head(tmp_path)
    rows = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')))
    a = aggregate.load_shards(rows)
    for f in os.listdir(rows):
        if f.startswith('shard-'):
            os.remove(os.path.join(rows, f))
    keep = a[~a.game_key.str.startswith('pub_1|') & (a.game_key != 'pub_0|2')]     # pub_1: no game; pub_0: one lost
    keep.to_parquet(os.path.join(rows, 'shard-00000.parquet'))
    logs = []
    df = predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model,
                          'stubckpt', log=logs.append, rows=rows)
    fb = LEVELS[int(aggregate.expected_score_decode(np.full((1, 10), 0.1))[0])]
    assert df.pred_rank[1] == fb
    h = aggregate.load_head(head)
    g0 = keep[keep.game_key.str.startswith('pub_0|')]
    assert len(g0) == 4
    X = aggregate.query_matrix([g0[h['cols']].to_numpy(float)], [g0.hd.to_numpy()], h['cols'])[h['names']]
    assert df.pred_rank[0] == LEVELS[int(aggregate.expected_score_decode(h['model'].predict_proba(X))[0])]
    assert 'fallback' in '\n'.join(map(str, logs))


def test_rows_path_refuses_rows_of_other_profiles_or_colours(tmp_path):
    make_tests_dir(tmp_path / 't', n=4)
    head = make_head(tmp_path)
    spec = predict_rank.spec_of_tests(str(tmp_path / 't'))
    rows = rows_dir_from_spec(tmp_path, spec, step=5)
    kw = dict(log=lambda *_: None, rows=rows)
    with pytest.raises(ValueError, match='ply step'):
        predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x', **kw)
    flipped = spec.assign(own_color=np.where(spec.own_color == 'B', 'W', 'B'))
    (tmp_path / 'x').mkdir()
    rows = rows_dir_from_spec(tmp_path / 'x', flipped)
    with pytest.raises(ValueError, match='colour'):
        predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         log=lambda *_: None, rows=rows)


# ---------- Task 11: outputs without --token-sums / --extra stay byte-identical ----------

GOLDEN = {'rows_ridge': '2cb9eefe03edeed6506ebfd8320ffbcc2738aa5803ba1545678f915e01a51255',
          'extract_stack': '85ad7a4df8a15bfcfd9659d00779b09c35d10b09fd4a4e8021d50033e197f27d'}          # sha256 of the CSVs written by the pre-Task-11 code


def golden_outputs(tmp_path):
    """CSV bytes of (a) a ridge head through --rows, (b) a ridge+m1 stack head through extraction."""
    from test_stack import frame, signal_probs, synth_meta, two_heads
    make_tests_dir(tmp_path / 't', n=12, bad=(3,))
    head = make_head(tmp_path)
    rows = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')))
    predict_rank.run(str(tmp_path / 't'), head, str(tmp_path / 'a.csv'), str(tmp_path / 'c'), no_model, 'x',
                     log=lambda *_: None, rows=rows)
    a, m = two_heads(tmp_path / 'h')
    meta = synth_meta(n_per_rank=8)
    frame(meta, {'ridge': signal_probs(meta), 'm1': signal_probs(meta, seed=4)}).to_parquet(tmp_path / 'oof.parquet')
    st = str(tmp_path / 'st.pkl')
    train_rank.stack_head([str(tmp_path / 'oof.parquet')], ['ridge', 'm1'], [a, m], st, log=lambda *_: None)
    run_predict(tmp_path / 't', st, tmp_path / 'b.csv', tmp_path / 'cb')
    return {'rows_ridge': open(tmp_path / 'a.csv', 'rb').read(), 'extract_stack': open(tmp_path / 'b.csv', 'rb').read()}


def test_outputs_without_token_sums_are_unchanged(tmp_path):
    got = {k: hashlib.sha256(v).hexdigest() for k, v in golden_outputs(tmp_path).items()}
    assert got == GOLDEN


# ---------- Task 11: stack head with an m1_tok component, --token-sums ----------

def tok_world(tmp_path, n=3, style=False):
    """Component heads ridge + m1, an m1_tok head and token OOF from the E4 toy world, a stack head over the
    three, a tests dir of n queries and token sums (and style scores) of every test game."""
    es = pytest.importorskip('eval_subset_tokens')  # exploratory module not shipped in this repository
    make_world = pytest.importorskip('test_eval_subset_tokens').make_world
    from test_eval_tokens import tok_game
    from test_stack import two_heads
    from test_train_rank_tokens import style_scores
    w = make_world()
    sty = None
    if style:
        sty = {t: style_scores(np.random.default_rng(t), s.game_key) for t, s in w['sums'].items()}
    ex = {}
    es.run(w['rows'], w['oofs'], w['sums'], w['toks'], w['halves'], 'tok_post', n_boot=5, style=sty, out_extra=ex)
    es.token_oof_frame(ex['meta'], ex['P_tok']).to_parquet(tmp_path / 'tok_oof.parquet')
    pd.concat([w['oofs']['lgb'], w['oofs']['m1_hd'][stack_cols('m1_hd')]], axis=1).to_parquet(tmp_path / 'oof.parquet')
    readout = es.th.readout_params(w['toks'][1], 'tok_post')
    es.write_token_head(str(tmp_path / 'tok.pkl'), ex['X'], ex['meta'], readout, style=style, feature_t=ex['feature_t'])
    a, m = two_heads(tmp_path / 'h')
    st = str(tmp_path / 'st.pkl')
    train_rank.stack_head([str(tmp_path / 'oof.parquet')], ['ridge=lgb', 'm1=m1_hd'], [a, m], st,
                          token_oof=str(tmp_path / 'tok_oof.parquet'), token_head=str(tmp_path / 'tok.pkl'),
                          log=lambda *_: None)
    make_tests_dir(tmp_path / 't', n=n)
    rng = np.random.default_rng(5)
    keys = [f'{q}|{i}' for q, g in predict_rank.read_queries(str(tmp_path / 't')) for i in range(len(g))]
    sums = pd.DataFrame([tok_game(rng, k, 4, 2.0) for k in keys])
    sty_t = style_scores(rng, sums.game_key) if style else None
    return dict(stack=st, sums=sums, style=sty_t, readout=readout, world=w)


def stack_cols(name):
    from aicup import stack as stk
    return stk.prob_cols(name)


def write_tok_inputs(tmp_path, tw):
    tw['sums'].to_parquet(tmp_path / 'sums.parquet')
    spec = str(tmp_path / 'sums.parquet')
    if tw['style'] is not None:
        os.makedirs(tmp_path / 'sty', exist_ok=True)
        np.savez(tmp_path / 'sty' / 'style_scores.npz', **tw['style'])
        spec += ',' + str(tmp_path / 'sty')
    return spec


def spy_parts(monkeypatch):
    seen = []
    orig = predict_rank.head_probs

    def spy(head, *a, **kw):
        ok, P = orig(head, *a, **kw)
        seen.append((head['kind'], ok, P))
        return ok, P
    monkeypatch.setattr(predict_rank, 'head_probs', spy)
    return seen


def manual_tok_probs(head, tw, queries, drop=()):
    from aicup import tokenhead as th
    P, ok = np.full((len(queries), 10), 0.1), np.zeros(len(queries), bool)
    for j, (q, g) in enumerate(queries):
        keys = tuple(f'{q}|{i}' for i in range(len(g)) if f'{q}|{i}' not in drop)
        if not keys:
            continue
        fr = tw['sums'].set_index('game_key').loc[list(keys)].reset_index()
        fr['hd'] = [predict_rank.hd_value(g[int(k.rsplit('|', 1)[1])][0]) for k in keys]
        fr['own_black'] = [g[int(k.rsplit('|', 1)[1])][1] == 'B' for k in keys]
        sty = tw['style']
        F = th.query_features(fr, [keys], tw['readout'], style=sty)
        P[j], ok[j] = head['model'].predict_proba(F[head['names']])[0], True
    return ok, P


@pytest.mark.parametrize('style', [False, True])
def test_stack_with_m1_tok_end_to_end(tmp_path, monkeypatch, style):
    tw = tok_world(tmp_path, n=3, style=style)
    h = aggregate.load_head(tw['stack'])
    assert h['kind'] == 'stack' and [c['kind'] for c in h['components']] == ['ridge', 'm1', 'm1_tok']
    assert h['model'].names == ['ridge', 'm1', 'tok'] and h['profiles'] == h['components'][0]['profiles']
    tc = h['components'][2]
    assert tc['readout']['primary'] == 'tok_post' and tc['style'] == style
    assert any(n.startswith('style_') for n in tc['names']) == style
    seen = spy_parts(monkeypatch)
    df, _ = run_predict(tmp_path / 't', tw['stack'], tmp_path / 'o.csv', tmp_path / 'c',
                        token_sums=write_tok_inputs(tmp_path, tw))
    assert len(df) == 3 and df.pred_rank.isin(LEVELS).all()
    kinds = [k for k, _, _ in seen]
    assert kinds == ['ridge', 'm1', 'm1_tok']
    _, ok, P = seen[2]
    want_ok, want_P = manual_tok_probs(tc, tw, predict_rank.read_queries(str(tmp_path / 't')))
    assert ok.all() and (ok == want_ok).all()
    np.testing.assert_allclose(P, want_P, atol=1e-12)
    n = [len(g) for _, g in predict_rank.read_queries(str(tmp_path / 't'))]
    Pst = h['model'].combine([p for _, _, p in seen], np.array(n))
    assert df.pred_rank.tolist() == [LEVELS[int(c)] for c in aggregate.expected_score_decode(Pst)]


def drop_world(tmp_path):
    tw = tok_world(tmp_path, n=3)
    qs = predict_rank.read_queries(str(tmp_path / 't'))
    q0, q1 = qs[0][0], qs[1][0]
    drop = {f'{q0}|1', f'{q0}|3'} | {f'{q1}|{i}' for i in range(len(qs[1][1]))}
    tw['sums'] = tw['sums'][~tw['sums'].game_key.isin(drop)].reset_index(drop=True)
    return tw, qs, drop


def test_missing_token_sums_raise_by_default(tmp_path):
    tw, qs, _ = drop_world(tmp_path)
    with pytest.raises(ValueError, match='allow-missing-token-sums'):
        run_predict(tmp_path / 't', tw['stack'], tmp_path / 'o.csv', tmp_path / 'c',
                    token_sums=write_tok_inputs(tmp_path, tw))
    (tmp_path / 'one').mkdir()
    one = tok_world(tmp_path / 'one', n=3)                               # a single missing game is enough
    one['sums'] = one['sums'][one['sums'].game_key != f'{qs[2][0]}|0'].reset_index(drop=True)
    with pytest.raises(ValueError, match=qs[2][0]):
        run_predict(tmp_path / 'one' / 't', one['stack'], tmp_path / 'o.csv', tmp_path / 'c1',
                    token_sums=write_tok_inputs(tmp_path / 'one', one))


def test_token_sums_join_missing_game_keeps_query(tmp_path, monkeypatch):
    """Opt-in: partial coverage (q0) is scored from the games it has; zero coverage (q1) takes the stack's
    row-only path (the full-data stacker over the row components)."""
    tw, qs, drop = drop_world(tmp_path)
    seen = spy_parts(monkeypatch)
    logs = []
    df = predict_rank.run(str(tmp_path / 't'), tw['stack'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting,
                          'stubckpt', feature_iter=stub_features, log=logs.append,
                          token_sums=write_tok_inputs(tmp_path, tw), allow_missing_token_sums=True)
    _, ok, P = seen[2]
    assert np.isfinite(P).all() and ok.tolist() == [True, False, True]
    h = aggregate.load_head(tw['stack'])
    want_ok, want_P = manual_tok_probs(h['components'][2], tw, qs, drop)
    np.testing.assert_allclose(P, want_P, atol=1e-12)
    n = np.array([len(g) for _, g in qs])
    full = h['model'].combine([p for _, _, p in seen], n)
    rowonly = h['row_only_model'].combine([seen[0][2], seen[1][2]], n)
    want = [full[0], rowonly[1], full[2]]
    assert df.pred_rank.tolist() == [LEVELS[int(c)] for c in aggregate.expected_score_decode(np.array(want))]
    text = '\n'.join(map(str, logs))
    assert qs[0][0] in text and qs[1][0] in text and 'row-only' in text


def test_zero_token_coverage_errors_without_a_row_only_path(tmp_path):
    import pickle
    tw, _, _ = drop_world(tmp_path)
    h = aggregate.load_head(tw['stack'])
    del h['row_only_model']
    with open(tw['stack'], 'wb') as f:
        pickle.dump(h, f)
    with pytest.raises(ValueError, match='row-only'):
        run_predict(tmp_path / 't', tw['stack'], tmp_path / 'o.csv', tmp_path / 'c',
                    token_sums=write_tok_inputs(tmp_path, tw), allow_missing_token_sums=True)


def test_feature_t_is_recorded_and_a_different_test_t_warns(tmp_path):
    import pickle
    tw = tok_world(tmp_path, n=3)
    h = aggregate.load_head(tw['stack'])
    tc = h['components'][2]
    assert tc['feature_t'] == [tw['world']['toks'][1]['t'], tw['world']['toks'][2]['t']]
    kw = dict(feature_iter=stub_features, token_sums=write_tok_inputs(tmp_path, tw))
    logs = []
    predict_rank.run(str(tmp_path / 't'), tw['stack'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting,
                     'stubckpt', log=logs.append, **kw)
    assert not any('WARNING' in str(x) for x in logs)
    tc['readout']['t'] = tc['readout']['t'] * 2
    with open(tw['stack'], 'wb') as f:
        pickle.dump(h, f)
    logs = []
    predict_rank.run(str(tmp_path / 't'), tw['stack'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), Counting,
                     'stubckpt', log=logs.append, **kw)
    assert any('WARNING' in str(x) and 'feature' in str(x) for x in logs)


def test_token_sums_needed_by_m1_tok_and_refused_without_it(tmp_path):
    tw = tok_world(tmp_path, n=3)
    with pytest.raises(ValueError, match='token-sums'):
        run_predict(tmp_path / 't', tw['stack'], tmp_path / 'o.csv', tmp_path / 'c')
    head = make_head(tmp_path / 'r')
    with pytest.raises(ValueError, match='m1_tok'):
        run_predict(tmp_path / 't', head, tmp_path / 'o.csv', tmp_path / 'c', token_sums=write_tok_inputs(tmp_path, tw))


# ---------- Task 11: drift (or any per-game extra columns) through refit --extra / predict --extra ----------

def test_extra_columns_reach_refit_and_rows_predict(tmp_path):
    make_tests_dir(tmp_path / 't', n=8)
    rows_tr = write_shards(tmp_path / 's', n_per_rank=6, n_games=20, profiles=PROFILES)
    rng = np.random.default_rng(0)
    dcol = 'own_p0_driftmean_rank_3k'
    pd.DataFrame({'game_key': rows_tr.game_key, dcol: rng.normal(size=len(rows_tr))}).to_parquet(tmp_path / 'd.parquet')
    out = str(tmp_path / 'h.pkl')
    train_rank.refit(str(tmp_path / 's'), 'ridge', False, out, draws=2, extra=[str(tmp_path / 'd.parquet')],
                     log=lambda *_: None)
    h = aggregate.load_head(out)
    assert dcol in h['cols']
    rows = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')))
    a = aggregate.load_shards(rows)
    dt = pd.DataFrame({'game_key': a.game_key, dcol: rng.normal(size=len(a))})
    dt = dt[dt.game_key != 'pub_0|0']                                   # a game without drift -> NaN, as in cv
    dt.to_parquet(tmp_path / 'dt.parquet')
    with pytest.raises(ValueError, match='game columns'):
        predict_rank.run(str(tmp_path / 't'), out, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         log=lambda *_: None, rows=rows)
    df = predict_rank.run(str(tmp_path / 't'), out, str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                          log=lambda *_: None, rows=rows, extra=[str(tmp_path / 'dt.parquet')])
    j = train_rank.join_extra(a, [str(tmp_path / 'dt.parquet')])
    want = []
    for q, g in predict_rank.read_queries(str(tmp_path / 't')):
        r = j.set_index('game_key').loc[[f'{q}|{i}' for i in range(len(g))]]
        X = aggregate.query_matrix([r[h['cols']].to_numpy(float)], [r.hd.to_numpy()], h['cols'])[h['names']]
        want.append(LEVELS[int(aggregate.expected_score_decode(h['model'].predict_proba(X))[0])])
    assert df.pred_rank.tolist() == want


# ---------- AEN component (plan 2026-11-10-evidence-net Task 7) ----------

def _train_aen_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('train_aen', os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'scripts', 'train_aen.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_aen(tmp_path, queries, n_models=2, drop=(), seed=0):
    """Synthetic AEN params and test game vectors (no training): (head path, vectors path, params, gv)."""
    from aicup import aen
    rng = np.random.default_rng(seed)
    params = [{'alpha': rng.normal(size=2).tolist(), 'gamma1': [0.6, 0.6], 'gamma2': rng.uniform(0.3, 0.8, 2).tolist(),
               'bias': rng.normal(size=10).tolist(), 'state_digest': f'd{i}'} for i in range(n_models)]
    keys = [f'{q}|{i}' for q, g in queries for i in range(len(g))]
    keys = [k for k in keys if k not in set(drop)]
    gv = {'game_key': keys, 'n_own': np.full(len(keys), 50), 'n_opp': np.full(len(keys), 50)}
    for p in params:
        mid = aen.model_id(p)
        for s in aen.SIDE_NAMES:
            for c in range(10):
                gv[f'g{mid}_{s}_{c}'] = rng.normal(size=len(keys)).astype(np.float32)
    gv = pd.DataFrame(gv)
    gv['model_set_id'] = aen.model_set_id(params)
    gv.to_parquet(tmp_path / 'gv.parquet')
    head = str(tmp_path / 'aen.pkl')
    _train_aen_module().write_head(head, params, {'arm': 't0t1'})
    return head, str(tmp_path / 'gv.parquet'), params, gv


def aen_world(tmp_path, drop=()):
    make_tests_dir(tmp_path / 't', n=6)
    ridge = make_head(tmp_path)
    rows = rows_dir_from_spec(tmp_path, predict_rank.spec_of_tests(str(tmp_path / 't')))
    qs = predict_rank.read_queries(str(tmp_path / 't'))
    ah, gvp, params, gv = fake_aen(tmp_path, qs, drop=drop)
    bl = str(tmp_path / 'bl.pkl')
    train_rank.blend_head([ridge, ah], [0.4, 0.6], bl, log=lambda *_: None)
    return dict(ridge=ridge, aen=ah, gv=gvp, params=params, gvf=gv, blend=bl, rows=rows, queries=qs)


def test_blend_with_aen_component_end_to_end(tmp_path, monkeypatch):
    from aicup import aen, stack
    w = aen_world(tmp_path)
    h = aggregate.load_head(w['blend'])
    assert [c['kind'] for c in h['components']] == ['ridge', 'aen']
    seen = spy_parts(monkeypatch)
    df = predict_rank.run(str(tmp_path / 't'), w['blend'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model,
                          'x', log=lambda *_: None, rows=w['rows'], aen_vectors=w['gv'])
    assert [k for k, _, _ in seen] == ['ridge', 'aen']
    keys = [tuple(f'{q}|{i}' for i in range(len(g))) for q, g in w['queries']]
    want = aen.probs(aen.query_logits(w['gvf'], keys, w['params']))
    _, ok, P = seen[1]
    assert ok.all()
    np.testing.assert_allclose(P, want, atol=1e-12)
    Pb = stack.blend([seen[0][2], want], [0.4, 0.6])
    assert df.pred_rank.tolist() == [LEVELS[int(c)] for c in aggregate.expected_score_decode(Pb)]


def test_aen_missing_game_keeps_query(tmp_path, monkeypatch):
    from aicup import aen
    make_tests_dir(tmp_path / 't', n=6)
    qs = predict_rank.read_queries(str(tmp_path / 't'))
    q0, g0 = qs[0]
    q1, g1 = qs[1]
    drop = [f'{q0}|0'] + [f'{q1}|{i}' for i in range(len(g1))]          # q0 loses one game, q1 all of them
    w = aen_world(tmp_path, drop=drop)
    seen = spy_parts(monkeypatch)
    with pytest.raises(ValueError, match='no AEN vector'):
        predict_rank.run(str(tmp_path / 't'), w['blend'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         log=lambda *_: None, rows=w['rows'], aen_vectors=w['gv'])
    seen.clear()
    predict_rank.run(str(tmp_path / 't'), w['blend'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                     log=lambda *_: None, rows=w['rows'], aen_vectors=w['gv'], allow_missing_aen_vectors=True)
    _, ok, P = seen[1]
    assert ok[0] and not ok[1] and ok[2:].all()
    want0 = aen.probs(aen.query_logits(w['gvf'], [tuple(f'{q0}|{i}' for i in range(1, len(g0)))], w['params']))
    np.testing.assert_allclose(P[0], want0[0], atol=1e-12)
    np.testing.assert_allclose(P[1], np.full(10, 0.1))


def test_aen_model_set_mismatch_raises(tmp_path):
    w = aen_world(tmp_path)
    gv = pd.read_parquet(w['gv'])
    gv['model_set_id'] = 'other'
    gv.to_parquet(tmp_path / 'gv2.parquet')
    kw = dict(log=lambda *_: None, rows=w['rows'])
    with pytest.raises(ValueError, match='model_set_id'):
        predict_rank.run(str(tmp_path / 't'), w['blend'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         aen_vectors=str(tmp_path / 'gv2.parquet'), **kw)
    with pytest.raises(ValueError, match='aen-vectors'):
        predict_rank.run(str(tmp_path / 't'), w['blend'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         **kw)
    with pytest.raises(ValueError, match='aen'):
        predict_rank.run(str(tmp_path / 't'), w['ridge'], str(tmp_path / 'o.csv'), str(tmp_path / 'c'), no_model, 'x',
                         aen_vectors=w['gv'], **kw)
