"""scripts/train_aen.py: OOF / val / held-out alignment and fold-correct scoring of the AEN cross-fit."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f'{ROOT}/src', f'{ROOT}/tests']
from aicup import aen, aggregate  # noqa: E402
from test_aen import toy_store  # noqa: E402

_spec = importlib.util.spec_from_file_location('train_aen', f'{ROOT}/scripts/train_aen.py')
TA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TA)


def toy(n_players=20, folds=2):
    store, ix = toy_store(n_players=n_players, games_per=8, signal=0.5, extra_splits=('heldout',) * 4 + ('val',) * 4)
    ix.loc[ix.split == 'train', 'fold'] = ix.loc[ix.split == 'train', 'player_id'].str[1:].astype(int) % folds
    tr = ix[ix.split == 'train'].reset_index(drop=True)
    _, oof = aggregate.pseudo_queries(tr.assign(dummy=0.0), (5,), 2, np.random.default_rng(0), cols=['dummy'],
                                      return_games=True)
    oof['game_keys'] = [list(g) for g in oof.game_keys]
    ho = ix[ix.split == 'heldout'].reset_index(drop=True).assign(fold=0)
    _, mh = aggregate.pseudo_queries(ho.assign(dummy=0.0), (5,), 1, np.random.default_rng(1), cols=['dummy'],
                                     return_games=True)
    mh['game_keys'] = [list(g) for g in mh.game_keys]
    vg = ix[ix.split == 'val'].groupby('player_id').game_key.apply(list)
    vfile = pd.DataFrame({'question_id': [f'q{i}' for i in range(len(vg))], 'size': [len(g) for g in vg],
                          'y': 0})
    return store, ix, oof, mh, vfile, list(vg)


CFG = aen.AENConfig(arm='t0', epochs=1, seeds=(0,), batch_bags=16, refit_steps=5)


def test_oof_alignment_raises_on_mismatch():
    store, ix, oof, *_ = toy()
    TA.check_oof(oof, ix)                                  # consistent: no error
    bad = oof.copy()
    bad.loc[0, 'fold'] = 1 - bad.loc[0, 'fold']
    with pytest.raises(ValueError, match='fold'):
        TA.check_oof(bad, ix)
    bad = oof.copy()
    bad.at[0, 'game_keys'] = ['nope:0'] + list(bad.at[0, 'game_keys'][1:])
    with pytest.raises(ValueError, match='store'):
        TA.check_oof(bad, ix)
    bad = oof.copy()
    other = oof.player_id[oof.player_id != oof.player_id[0]].iloc[0]
    bad.at[0, 'game_keys'] = list(oof.game_keys[oof.player_id == other].iloc[0])
    with pytest.raises(ValueError, match='player'):
        TA.check_oof(bad, ix)


def test_val_alignment_on_question_id_size():
    vfile = pd.DataFrame({'question_id': ['a', 'b', 'c'], 'size': [5, 10, 5]})
    keys = TA.align_val(vfile, ['c', 'a', 'b'], [5, 5, 10], [('c1',), ('a1',), ('b1',)])
    assert keys == [('a1',), ('b1',), ('c1',)]
    with pytest.raises(ValueError):
        TA.align_val(vfile, ['a', 'b'], [5, 10], [('a1',), ('b1',)])                 # one missing
    with pytest.raises(ValueError):
        TA.align_val(vfile, ['a', 'b', 'c'], [5, 5, 5], [('a1',), ('b1',), ('c1',)])  # size differs


def test_oof_rows_scored_by_their_fold_model_only(tmp_path):
    store, ix, oof, mh, vfile, vkeys = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=None, seeds=None, log=lambda *a: None)
    models = TA.load_models(str(tmp_path))
    assert sorted(models) == [0, 1]
    res = TA.score(store, ix, oof, vkeys, mh, models, CFG, 'cpu')
    for f, ms in models.items():
        states, params = [s for s, _ in ms], [p for _, p in ms]
        q = np.flatnonzero(oof.fold.to_numpy() == f)
        games = sorted({g for i in q for g in oof.game_keys[i]})
        gv = aen.game_vectors(store, ix, games, states, params, CFG, 'cpu')
        want = aen.probs(aen.query_logits(gv, [oof.game_keys[i] for i in q], params))
        np.testing.assert_allclose(res['oof'][q], want, rtol=1e-6, atol=1e-8)
        other = [p for g, m in models.items() if g != f for _, p in m]
        with pytest.raises(KeyError):                      # the other fold's models are not in those vectors
            aen.query_logits(gv, [oof.game_keys[q[0]]], other)


def test_val_and_heldout_use_mean_of_fold_models(tmp_path):
    store, ix, oof, mh, vfile, vkeys = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=None, seeds=None, log=lambda *a: None)
    models = TA.load_models(str(tmp_path))
    res = TA.score(store, ix, oof, vkeys, mh, models, CFG, 'cpu')
    for name, keys in (('val', vkeys), ('heldout', list(mh.game_keys))):
        L = 0
        for ms in models.values():
            states, params = [s for s, _ in ms], [p for _, p in ms]
            games = sorted({g for k in keys for g in k})
            gv = aen.game_vectors(store, ix, games, states, params, CFG, 'cpu')
            L = L + aen.query_logits(gv, keys, params)
        np.testing.assert_allclose(res[name], aen.probs(L / len(models)), rtol=1e-6, atol=1e-8)


def test_train_models_resumes_and_writes_frames(tmp_path):
    store, ix, oof, mh, vfile, vkeys = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=[0], seeds=None, log=lambda *a: None)
    first = os.path.getmtime(tmp_path / 'models' / 'fold0_seed0.pt')
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=None, seeds=None, log=lambda *a: None)
    assert os.path.getmtime(tmp_path / 'models' / 'fold0_seed0.pt') == first          # not retrained
    assert (tmp_path / 'models' / 'fold1_seed0.pt').exists()
    models = TA.load_models(str(tmp_path))
    res = TA.score(store, ix, oof, vkeys, mh, models, CFG, 'cpu')
    TA.write_frames(str(tmp_path), oof, vfile, mh, res, models, CFG)
    o = pd.read_parquet(tmp_path / 'oof_aen.parquet')
    assert list(o.player_id) == list(oof.player_id) and [f'p_aen_{k}' for k in range(10)] <= list(o.columns)
    v = pd.read_parquet(tmp_path / 'val_aen.parquet')
    assert list(v.question_id) == list(vfile.question_id) and list(v['size']) == list(vfile['size'])
    import json
    p = json.load(open(tmp_path / 'params.json'))
    assert p['model_set_id'] == aen.model_set_id([pp for f in sorted(models) for _, pp in models[f]])


def test_epochs_check_scores_inner_players_at_checkpoints(tmp_path):
    store, ix, oof, *_ = toy(n_players=30)
    cfg = aen.AENConfig(arm='t0', epochs=3, seeds=(0,), batch_bags=16, refit_steps=5)
    curve = TA.epochs_check(store, ix, oof, cfg, 'cpu', str(tmp_path), fold=0, every=2, log=lambda *a: None)
    assert [c['epoch'] for c in curve] == [2, 3]
    assert all(0 <= c['score'] <= 1 and c['n_queries'] > 0 for c in curve)


def test_resume_refuses_models_of_another_config(tmp_path):
    store, ix, oof, *_ = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=[0], seeds=None, log=lambda *a: None)
    other = aen.AENConfig(arm='t0', epochs=2, seeds=(0,), batch_bags=16, refit_steps=5)
    with pytest.raises(ValueError, match='config'):
        TA.train_models(store, ix, oof, other, 'cpu', str(tmp_path), folds=[0], seeds=None, log=lambda *a: None)


def test_load_models_refuses_mixed_configs_and_uneven_seed_sets(tmp_path):
    store, ix, oof, *_ = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=[0], seeds=[0], log=lambda *a: None)
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=[1], seeds=[1], log=lambda *a: None)
    with pytest.raises(ValueError, match='seed'):
        TA.load_models(str(tmp_path))
    d = tmp_path / 'models'
    m = torch.load(d / 'fold1_seed1.pt', weights_only=False)
    os.remove(d / 'fold1_seed1.pt')
    m['cfg']['epochs'] = 5
    m['seed'] = 0
    torch.save(m, d / 'fold1_seed0.pt')
    with pytest.raises(ValueError, match='config'):
        TA.load_models(str(tmp_path))


def test_score_skips_games_missing_from_the_store(tmp_path):
    store, ix, oof, mh, vfile, vkeys = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=None, seeds=None, log=lambda *a: None)
    models = TA.load_models(str(tmp_path))
    vk = [tuple(vkeys[0]) + ('val:missing',), ('val:missing2',)] + [tuple(k) for k in vkeys[2:]]
    res = TA.score(store, ix, oof, vk, mh, models, CFG, 'cpu')
    ref = TA.score(store, ix, oof, [tuple(vkeys[0])], None, models, CFG, 'cpu')
    np.testing.assert_allclose(res['val'][0], ref['val'][0], rtol=1e-6)
    np.testing.assert_allclose(res['val'][1], np.full(10, 0.1))                  # no game left: uniform


def test_head_and_test_vectors_share_the_model_set(tmp_path, monkeypatch):
    import sys as _s
    store, ix, oof, mh, vfile, vkeys = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), log=lambda *a: None)
    with pytest.raises(ValueError, match='params.json'):
        TA.checked_models(str(tmp_path))
    models = TA.load_models(str(tmp_path))
    TA.write_frames(str(tmp_path), oof, None, None, {'oof': np.full((len(oof), 10), 0.1)}, models, CFG)
    d = tmp_path / 'store'
    d.mkdir()
    ix.to_parquet(d / 'index.parquet')
    for k in ('z', 's', 'side'):
        np.save(d / f'{k}.npy', np.asarray(store[k]))
    for cmd, out in (('head', 'h.pkl'), ('test', 'gv.parquet')):
        monkeypatch.setattr(_s, 'argv', ['train_aen.py', cmd, '--store', str(d), '--cv', str(tmp_path),
                                          '--out', str(tmp_path / out), '--device', 'cpu'])
        TA.main()
    h = aggregate.load_head(str(tmp_path / 'h.pkl'))
    gv = pd.read_parquet(tmp_path / 'gv.parquet')
    assert h['kind'] == 'aen' and set(gv.model_set_id) == {h['model_set_id']} and len(gv) == len(ix)
    sys.path.insert(0, f'{ROOT}/scripts')
    import predict_rank
    predict_rank.load_aen_vectors(str(tmp_path / 'gv.parquet'), [h])                 # accepted
    L = aen.query_logits(gv, [tuple(ix.game_key[:3])], h['params'])
    assert np.isfinite(L).all()


def test_train_full_uses_all_pool_players(tmp_path, monkeypatch):
    store, ix, oof, mh, vfile, vkeys = toy()
    seen = []
    real = aen.train_fold

    def spy(store_, ix_, players, cfg, device, **kw):
        seen.append(list(players))
        return real(store_, ix_, players, cfg, device, **kw)

    monkeypatch.setattr(aen, 'train_fold', spy)
    TA.train_full(store, ix, CFG, 'cpu', str(tmp_path), log=lambda *a: None)
    train_players = sorted(ix[ix.split == 'train'].player_id.unique())
    assert seen == [train_players]                                       # one model, every train-split player
    assert not set(seen[0]) & set(ix[ix.split != 'train'].player_id)     # none from val / held-out splits
    assert (tmp_path / 'models' / 'fold0_seed0.pt').exists()
    first = os.path.getmtime(tmp_path / 'models' / 'fold0_seed0.pt')
    TA.train_full(store, ix, CFG, 'cpu', str(tmp_path), log=lambda *a: None)
    assert len(seen) == 1 and os.path.getmtime(tmp_path / 'models' / 'fold0_seed0.pt') == first   # resume
    # score writes val / held-out only; head and test work on the full-pool model dir
    models = TA.load_models(str(tmp_path))
    assert TA.is_full(str(tmp_path)) and sorted(models) == [0]
    res = TA.score_full(store, ix, vkeys, mh, models, CFG, 'cpu')
    assert set(res) == {'val', 'heldout'}
    TA.write_frames(str(tmp_path), None, vfile, mh, res, models, CFG)
    assert (tmp_path / 'val_aen.parquet').exists() and (tmp_path / 'heldout_aen.parquet').exists()
    assert not (tmp_path / 'oof_aen.parquet').exists()
    allp = [p for f in sorted(models) for _, p in models[f]]
    assert TA.checked_models(str(tmp_path))                              # model_set_id of params.json holds
    import json
    assert json.load(open(tmp_path / 'params.json'))['model_set_id'] == aen.model_set_id(allp)
    # same result as scoring through the fold path with the single model
    want = TA.score(store, ix, oof.assign(fold=0), vkeys, mh, models, CFG, 'cpu')
    np.testing.assert_allclose(res['val'], want['val'], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(res['heldout'], want['heldout'], rtol=1e-6, atol=1e-8)


def test_train_full_refuses_other_config(tmp_path):
    store, ix, *_ = toy()
    TA.train_full(store, ix, CFG, 'cpu', str(tmp_path), log=lambda *a: None)
    import dataclasses
    with pytest.raises(ValueError, match='config'):
        TA.train_full(store, ix, dataclasses.replace(CFG, epochs=2), 'cpu', str(tmp_path),
                      log=lambda *a: None)


def test_train_full_refuses_fold_model_dir(tmp_path):
    store, ix, oof, *_ = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=[0], seeds=None, log=lambda *a: None)
    with pytest.raises(ValueError, match='separate'):
        TA.train_full(store, ix, CFG, 'cpu', str(tmp_path), log=lambda *a: None)


def test_load_models_refuses_mixed_full_and_fold(tmp_path):
    store, ix, oof, *_ = toy()
    TA.train_models(store, ix, oof, CFG, 'cpu', str(tmp_path), folds=[0], seeds=None, log=lambda *a: None)
    m = torch.load(tmp_path / 'models' / 'fold0_seed0.pt', weights_only=False)
    m.update(full=True, seed=1)                                          # a full model in fold 0, other seed
    torch.save(m, tmp_path / 'models' / 'fold0_seed1.pt')
    with pytest.raises(ValueError, match='mixes full-pool and fold'):
        TA.load_models(str(tmp_path))


def test_train_full_refuses_player_in_other_split(tmp_path):
    store, ix, *_ = toy()
    ix = ix.copy()
    ix.loc[ix.split == 'val', 'player_id'] = ix.loc[ix.split == 'train', 'player_id'].iloc[0]
    with pytest.raises(ValueError, match='non-train'):
        TA.train_full(store, ix, CFG, 'cpu', str(tmp_path), log=lambda *a: None)
