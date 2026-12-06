"""Per-ply AEN store (aicup.aenstore, scripts/aen_store.py): shared PCA basis, standardised scalars, game-ordered store."""
import os

import numpy as np
import pandas as pd
import pytest

from aicup import aenstore

PROFILES = ('rank_10k', 'rank_3k', 'rank_2d', 'rank_6d')


def synth_emb(n, seed=0, pass_share=0.05):
    rng = np.random.default_rng(seed)
    scales = np.linspace(3.0, 0.05, 384)
    play = rng.normal(size=(n, 384)) * scales + 0.5
    pool = rng.normal(size=(n, 384)) * scales[::-1] - 0.2
    is_pass = rng.random(n) < pass_share
    play[is_pass] = 0.0
    return np.concatenate([play, pool], 1).astype(np.float16), is_pass


def synth_pos(n, game='g', seed=0, ply0=0):
    rng = np.random.default_rng(seed)
    plies = np.arange(ply0, ply0 + n)
    d = {'game_key': game, 'ply': plies.astype(np.int16), 'side': np.where(plies % 2 == 0, 'own', 'opp'),
         'phase': np.where(plies < 50, 'p0', np.where(plies < 150, 'p1', 'p2')), 'hd': np.int8(1)}
    for p in PROFILES:
        d[f'{p}_logp'] = rng.normal(-2, 1, n).astype(np.float32)
        d[f'{p}_entropy'] = rng.random(n).astype(np.float16) * 3
        d[f'{p}_gap'] = -np.abs(rng.normal(0, 2, n)).astype(np.float32)
        d[f'{p}_win'] = rng.random(n).astype(np.float16)
        d[f'{p}_lead'] = rng.normal(0, 15, n).astype(np.float16)
    return pd.DataFrame(d)


@pytest.fixture(scope='module')
def basis():
    emb, is_pass = synth_emb(6000)
    pos = synth_pos(6000)
    return aenstore.fit_basis(pos, emb, is_pass, np.ones(6000, bool), seed=0), emb, is_pass, pos


def test_basis_dims_scale_and_pass_rows(basis):
    b, emb, is_pass, _ = basis
    assert b['play_comp'].shape == (aenstore.PLAY_DIM, 384) and b['pool_comp'].shape == (aenstore.POOL_DIM, 384)
    play = emb[~is_pass, :384].astype(np.float64)                  # pass rows are left out of the h_play fit
    lam = np.sort(np.linalg.eigvalsh(np.cov(play.T)))[::-1]
    np.testing.assert_allclose(b['play_mu'], play.mean(0), atol=1e-6)
    np.testing.assert_allclose(b['play_scale'], 1 / np.sqrt(lam[:aenstore.PLAY_DIM] + np.median(lam)), rtol=1e-3)


def test_project_zeroes_pass_and_matches_formula(basis):
    b, emb, is_pass, _ = basis
    z = aenstore.project(emb, is_pass, b)
    assert z.shape == (len(emb), 256) and z.dtype == np.float16 and np.isfinite(z).all()
    assert (z[is_pass, :aenstore.PLAY_DIM] == 0).all()
    e = emb.astype(np.float64)
    want = ((e[~is_pass, :384] - b['play_mu']) @ b['play_comp'].T) * b['play_scale']
    np.testing.assert_allclose(z[~is_pass, :aenstore.PLAY_DIM].astype(np.float64), want, atol=2e-2)
    wpool = ((e[:, 384:] - b['pool_mu']) @ b['pool_comp'].T) * b['pool_scale']
    np.testing.assert_allclose(z[:, aenstore.PLAY_DIM:].astype(np.float64), wpool, atol=2e-2)


def test_ply_scalars_order_clip_standardise_nan(basis):
    b, _, _, _ = basis
    pos = synth_pos(6)
    pos.loc[1, 'rank_3k_lead'] = 50.0
    pos.loc[2, 'rank_3k_entropy'] = np.nan
    raw = aenstore.raw_scalars(pos, np.zeros(6, bool), np.array([0, 0, 0, 1, 0, 0], bool))
    assert raw.shape == (6, len(aenstore.SCALARS)) and list(aenstore.SCALARS[:8])[:4] == ['lp_c_rank_10k', 'lp_c_rank_3k',
                                                                                            'lp_c_rank_2d', 'lp_c_rank_6d']
    np.testing.assert_allclose(raw[:, :4].sum(1), 0, atol=1e-5)    # centred over the profiles
    i = aenstore.SCALARS.index
    assert raw[1, i('lead')] == 30.0                               # clipped to +-30
    assert raw[3, i('is_pass')] == 1 and raw[0, i('side_own')] == 1 and raw[1, i('side_own')] == 0
    assert raw[0, i('own_black')] == 0 and raw[0, i('hd')] == 1
    assert raw[4, i('ply300')] == pytest.approx(4 / 300) and raw[4, i('ph0')] == 1 and raw[4, i('ph1')] == 0
    s = aenstore.ply_scalars(pos, np.zeros(6, bool), np.array([0, 0, 0, 1, 0, 0], bool), b)
    assert s.shape == (6, len(aenstore.SCALARS)) and s.dtype == np.float32 and np.isfinite(s).all()
    assert s[2, i('entropy')] == 0                                 # NaN -> 0 after standardising
    for c in aenstore.BINARY:                                      # binary columns are not rescaled
        np.testing.assert_array_equal(s[:, i(c)], raw[:, i(c)])
    k = i('lead')
    assert s[1, k] == pytest.approx((30 - b['s_mu'][k]) / b['s_sd'][k], rel=1e-5)


def write_dir(d, games, k=0, seed=0):
    """games: list of (game_key, n_plies); writes pos-k.parquet / emb-k.npy row-aligned."""
    os.makedirs(d, exist_ok=True)
    pos = pd.concat([synth_pos(n, g, seed + j) for j, (g, n) in enumerate(games)], ignore_index=True)
    emb, _ = synth_emb(len(pos), seed)
    pos.to_parquet(os.path.join(d, f'pos-{k:05d}.parquet'))
    np.save(os.path.join(d, f'emb-{k:05d}.npy'), emb)
    return pos, emb


def spec(path, keys, colours):
    pd.DataFrame({'game_key': keys, 'own_color': colours, 'hd': 1, 'player_id': [f'p{i % 2}' for i in range(len(keys))],
                  'rank': '1D', 'fold': [i % 2 for i in range(len(keys))], 'split': 'train'}).to_parquet(path)


def test_build_index_columns_order_and_empty_side(tmp_path, basis):
    b = basis[0]
    p0, e0 = write_dir(tmp_path / 'd0', [('g0', 30), ('g1', 1)])
    p1, e1 = write_dir(tmp_path / 'd1', [('g2', 21)], seed=5)
    spec(tmp_path / 's.parquet', ['g0', 'g1', 'g2'], ['B', 'W', 'B'])
    out = tmp_path / 'store'
    aenstore.build([str(tmp_path / 'd0'), str(tmp_path / 'd1')], str(tmp_path / 's.parquet'), b, str(out), log=lambda *_: None)
    ix = pd.read_parquet(out / 'index.parquet')
    assert list(ix.columns) == ['game_key', 'start', 'n_own', 'n_opp', 'own_color', 'hd', 'player_id', 'rank', 'fold', 'split']
    side = np.load(out / 'side.npy')
    z, s = np.load(out / 'z.npy', mmap_mode='r'), np.load(out / 's.npy', mmap_mode='r')
    assert len(side) == len(z) == len(s) == 52 and ix.start.is_monotonic_increasing
    assert (ix.n_own + ix.n_opp).sum() == 52
    g1 = ix.set_index('game_key').loc['g1']
    assert g1.n_own == 1 and g1.n_opp == 0                         # one ply only: no opponent plies
    g2 = ix.set_index('game_key').loc['g2']
    is_pass = ~(e1[:, :384] != 0).any(1)
    np.testing.assert_allclose(np.asarray(z[g2.start:g2.start + 21], np.float32),
                               aenstore.project(e1, is_pass, b).astype(np.float32), rtol=2e-3, atol=2e-3)   # fp16; BLAS blocking
    np.testing.assert_array_equal(side[g2.start:g2.start + 21], (p1.side == 'own').to_numpy().astype(np.int8))
    own_black = np.ones(21, bool)
    np.testing.assert_allclose(np.asarray(s[g2.start:g2.start + 21]), aenstore.ply_scalars(p1, own_black, is_pass, b))


def test_build_rejects_duplicate_game_and_missing_colour(tmp_path, basis):
    b = basis[0]
    write_dir(tmp_path / 'd0', [('g0', 10)])
    write_dir(tmp_path / 'd1', [('g0', 10)])
    spec(tmp_path / 's.parquet', ['g0'], ['B'])
    with pytest.raises(ValueError, match='g0'):
        aenstore.build([str(tmp_path / 'd0'), str(tmp_path / 'd1')], str(tmp_path / 's.parquet'), b, str(tmp_path / 'o'),
                       log=lambda *_: None)
    write_dir(tmp_path / 'd2', [('gx', 10)])
    with pytest.raises(ValueError, match='gx'):
        aenstore.build([str(tmp_path / 'd2')], str(tmp_path / 's.parquet'), b, str(tmp_path / 'o2'), log=lambda *_: None)
    assert not os.path.exists(tmp_path / 'o') and not os.path.exists(tmp_path / 'o2')


def test_build_sorts_an_unsorted_shard(tmp_path, basis):
    b = basis[0]
    pos, emb = write_dir(tmp_path / 'd0', [('g0', 30), ('g1', 25)])
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(pos))
    pos.iloc[perm].reset_index(drop=True).to_parquet(tmp_path / 'd0' / 'pos-00000.parquet')
    np.save(tmp_path / 'd0' / 'emb-00000.npy', emb[perm])
    spec(tmp_path / 's.parquet', ['g0', 'g1'], ['B', 'W'])
    out = tmp_path / 'store'
    aenstore.build([str(tmp_path / 'd0')], str(tmp_path / 's.parquet'), b, str(out), log=lambda *_: None)
    ix = pd.read_parquet(out / 'index.parquet').set_index('game_key')
    z, side = np.load(out / 'z.npy'), np.load(out / 'side.npy')
    for g in ('g0', 'g1'):
        m = (pos.game_key == g).to_numpy()
        lo, n = ix.loc[g, 'start'], int(m.sum())
        np.testing.assert_allclose(z[lo:lo + n].astype(np.float32),
                                   aenstore.project(emb[m], aenstore.is_pass_of(emb[m]), b).astype(np.float32),
                                   rtol=2e-3, atol=2e-3)
        assert side[lo:lo + n].sum() == ix.loc[g, 'n_own']


def test_non_finite_embeddings_dropped_from_basis_and_zeroed_in_project(basis):
    b, emb, is_pass, pos = basis
    e = emb.copy()
    e[5, 3] = np.nan
    e[9, 500] = np.inf
    b2 = aenstore.fit_basis(pos, e, aenstore.is_pass_of(e), np.ones(len(e), bool), seed=0)
    assert all(np.isfinite(v).all() for k, v in b2.items() if k != 'seed')
    z = aenstore.project(e, aenstore.is_pass_of(e), b2)
    assert np.isfinite(z).all() and (z[5] == 0).all() and (z[9] == 0).all()


def test_build_checks_emb_rows_before_writing_and_keeps_pool(tmp_path, basis):
    b = basis[0]
    write_dir(tmp_path / 'd0', [('g0', 10)])
    np.save(tmp_path / 'd0' / 'emb-00000.npy', synth_emb(9)[0])                    # one row short
    spec(tmp_path / 's.parquet', ['g0'], ['B'])
    with pytest.raises(ValueError, match='embedding rows'):
        aenstore.build([str(tmp_path / 'd0')], str(tmp_path / 's.parquet'), b, str(tmp_path / 'o'), log=lambda *_: None)
    assert not os.path.exists(tmp_path / 'o.tmp')
    write_dir(tmp_path / 'd1', [('pub_q|0', 10), ('priv_q|0', 8)])
    pd.DataFrame({'game_key': ['pub_q|0', 'priv_q|0'], 'own_color': ['B', 'W'], 'hd': 0, 'player_id': ['pub_q', 'priv_q'],
                  'rank': '', 'fold': -1, 'split': 'test', 'pool': ['public', 'private']}).to_parquet(tmp_path / 't.parquet')
    aenstore.build([str(tmp_path / 'd1')], str(tmp_path / 't.parquet'), b, str(tmp_path / 'o2'), log=lambda *_: None)
    assert pd.read_parquet(tmp_path / 'o2' / 'index.parquet')['pool'].tolist() == ['public', 'private']


def test_residual_share_zero_inside_basis(basis):
    b = basis[0]
    rng = np.random.default_rng(1)
    c = rng.normal(size=(500, aenstore.PLAY_DIM))
    inside = np.concatenate([b['play_mu'] + c @ b['play_comp'],
                             b['pool_mu'] + rng.normal(size=(500, aenstore.POOL_DIM)) @ b['pool_comp']], 1)
    assert aenstore.residual_share(inside.astype(np.float32), np.zeros(500, bool), b) < 1e-3
    outside = inside + rng.normal(size=inside.shape) * 5
    assert aenstore.residual_share(outside.astype(np.float32), np.zeros(500, bool), b) > 0.3


def test_cli_fit_basis_samples_train_split_only(tmp_path):
    import subprocess
    import sys
    write_dir(tmp_path / 'd0', [('g0', 300), ('g1', 300)])
    pd.DataFrame({'game_key': ['g0', 'g1'], 'own_color': ['B', 'W'], 'hd': 1, 'player_id': ['a', 'b'], 'rank': '1D',
                  'fold': [0, 1], 'split': ['train', 'val']}).to_parquet(tmp_path / 's.parquet')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, f'{root}/scripts/aen_store.py', 'fit-basis', '--v2', str(tmp_path / 'd0'),
                        '--games', str(tmp_path / 's.parquet'), '--sample', '250', '--out', str(tmp_path / 'b.npz')],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert 'from 250 positions' in r.stdout                        # all from g0 (300 train rows), none from val game g1
    b = aenstore.load_basis(str(tmp_path / 'b.npz'))
    assert b['play_comp'].shape == (aenstore.PLAY_DIM, 384)


# ---------- full side counts and append (track F) ----------

def test_build_carries_full_counts(tmp_path, basis):
    b = basis[0]
    write_dir(tmp_path / 'd0', [('g0', 30), ('g1', 21), ('g2', 11)])
    spec(tmp_path / 's.parquet', ['g0', 'g1', 'g2'], ['B', 'W', 'B'])
    sp = pd.read_parquet(tmp_path / 's.parquet')
    sp['n_own_full'] = [45.0, np.nan, 17.0]
    sp['n_opp_full'] = [44.0, np.nan, 16.0]
    sp.to_parquet(tmp_path / 's.parquet')
    out = tmp_path / 'store'
    aenstore.build([str(tmp_path / 'd0')], str(tmp_path / 's.parquet'), b, str(out), log=lambda *_: None)
    ix = pd.read_parquet(out / 'index.parquet')
    assert list(ix.columns) == aenstore.INDEX_COLS + ['n_own_full', 'n_opp_full']      # appended after the old columns
    ix = ix.set_index('game_key')
    assert ix.loc['g0', ['n_own_full', 'n_opp_full']].tolist() == [45, 44]
    assert ix.loc['g2', ['n_own_full', 'n_opp_full']].tolist() == [17, 16]
    assert ix.loc['g1', 'n_own_full'] == ix.loc['g1', 'n_own'] and ix.loc['g1', 'n_opp_full'] == ix.loc['g1', 'n_opp']
    assert ix['n_own_full'].dtype == np.int64 and ix['n_opp_full'].dtype == np.int64


def test_append_keeps_old_rows(tmp_path, basis):
    b = basis[0]
    log = lambda *_: None                                                        # noqa: E731
    write_dir(tmp_path / 'd0', [('g0', 30), ('g1', 21)], seed=1)
    write_dir(tmp_path / 'd1', [('g2', 25), ('g3', 12)], seed=7)
    spec(tmp_path / 's.parquet', ['g0', 'g1', 'g2', 'g3'], ['B', 'W', 'B', 'W'])
    sp = pd.read_parquet(tmp_path / 's.parquet')
    sp['n_own_full'] = [np.nan, np.nan, 38.0, 17.0]                              # old games: NaN, new: full counts
    sp['n_opp_full'] = [np.nan, np.nan, 37.0, 18.0]
    sp.to_parquet(tmp_path / 's.parquet')
    s = str(tmp_path / 's.parquet')
    old, fresh, out = str(tmp_path / 'old'), str(tmp_path / 'fresh'), str(tmp_path / 'out')
    aenstore.build([str(tmp_path / 'd0')], s, b, old, log=log)
    aenstore.build([str(tmp_path / 'd1')], s, b, fresh, log=log)
    aenstore.save_basis(os.path.join(old, 'basis.npz'), b)
    aenstore.append(old, [str(tmp_path / 'd1')], s, out, log=log)
    n_old = 51
    for f in ('z.npy', 's.npy', 'side.npy'):
        o, n, fr = (np.load(os.path.join(d, f)) for d in (old, out, fresh))
        assert len(n) == n_old + len(fr)
        assert n[:n_old].tobytes() == o.tobytes()                                # old rows byte-equal
        assert n[n_old:].tobytes() == fr.tobytes()                               # new rows = a fresh build, same basis
    assert open(os.path.join(out, 'basis.npz'), 'rb').read() == open(os.path.join(old, 'basis.npz'), 'rb').read()
    ix, ixo, ixf = (pd.read_parquet(os.path.join(d, 'index.parquet')) for d in (out, old, fresh))
    assert ix['game_key'].tolist() == ['g0', 'g1', 'g2', 'g3']
    assert ix['start'].tolist() == ixo['start'].tolist() + (ixf['start'] + n_old).tolist()
    assert ix['n_own_full'].tolist()[2:] == [38, 17] and ix['n_opp_full'].tolist()[2:] == [37, 18]
    assert ix['n_own_full'].tolist()[:2] == ixo['n_own'].tolist() and ix['n_opp_full'].tolist()[:2] == ixo['n_opp'].tolist()
    assert list(ix.columns) == list(ixf.columns)
    with pytest.raises(ValueError, match='already'):                             # a game already in the old store
        aenstore.append(old, [str(tmp_path / 'd0')], s, str(tmp_path / 'bad'), log=log)
    assert not os.path.exists(tmp_path / 'bad') and not os.path.exists(tmp_path / 'bad.tmp')


def test_append_to_an_old_store_without_full_counts(tmp_path, basis):
    b = basis[0]
    log = lambda *_: None                                                        # noqa: E731
    write_dir(tmp_path / 'd0', [('g0', 30)], seed=1)
    write_dir(tmp_path / 'd1', [('g1', 25)], seed=7)
    spec(tmp_path / 's0.parquet', ['g0'], ['B'])                                 # today's spec: no n_*_full
    spec(tmp_path / 's.parquet', ['g0', 'g1'], ['B', 'W'])
    sp = pd.read_parquet(tmp_path / 's.parquet')
    sp['n_own_full'], sp['n_opp_full'] = [np.nan, 40.0], [np.nan, 39.0]
    sp.to_parquet(tmp_path / 's.parquet')
    aenstore.build([str(tmp_path / 'd0')], str(tmp_path / 's0.parquet'), b, str(tmp_path / 'old'), log=log)
    assert list(pd.read_parquet(tmp_path / 'old' / 'index.parquet').columns) == aenstore.INDEX_COLS
    aenstore.append(str(tmp_path / 'old'), [str(tmp_path / 'd1')], str(tmp_path / 's.parquet'), str(tmp_path / 'out'), log=log)
    ix = pd.read_parquet(tmp_path / 'out' / 'index.parquet')
    assert list(ix.columns) == aenstore.INDEX_COLS + ['n_own_full', 'n_opp_full']
    assert ix['n_own_full'].tolist() == [15, 40] and ix['n_opp_full'].tolist() == [15, 39]
    assert ix['n_own_full'].dtype == np.int64


def _append_fixture(tmp_path, basis, full):
    b = basis[0]
    log = lambda *_: None                                                        # noqa: E731
    write_dir(tmp_path / 'd0', [('g0', 30)], seed=1)
    write_dir(tmp_path / 'd1', [('g1', 25)], seed=7)
    spec(tmp_path / 's0.parquet', ['g0'], ['B'])
    spec(tmp_path / 's.parquet', ['g0', 'g1'], ['B', 'W'])
    if full is not None:
        sp = pd.read_parquet(tmp_path / 's.parquet')
        sp['n_own_full'], sp['n_opp_full'] = full, full
        sp.to_parquet(tmp_path / 's.parquet')
    aenstore.build([str(tmp_path / 'd0')], str(tmp_path / 's0.parquet'), b, str(tmp_path / 'old'), log=log)
    return log


def test_append_refuses_spec_without_full_counts(tmp_path, basis):
    log = _append_fixture(tmp_path, basis, None)
    with pytest.raises(ValueError, match='n_own_full'):
        aenstore.append(str(tmp_path / 'old'), [str(tmp_path / 'd1')], str(tmp_path / 's.parquet'), str(tmp_path / 'out'), log=log)
    assert not os.path.exists(tmp_path / 'out') and not os.path.exists(tmp_path / 'out.tmp')


def test_append_refuses_new_game_with_nan_full_counts(tmp_path, basis):
    log = _append_fixture(tmp_path, basis, [np.nan, np.nan])
    with pytest.raises(ValueError, match='without full counts'):
        aenstore.append(str(tmp_path / 'old'), [str(tmp_path / 'd1')], str(tmp_path / 's.parquet'), str(tmp_path / 'out'), log=log)
    assert not os.path.exists(tmp_path / 'out') and not os.path.exists(tmp_path / 'out.tmp')


def test_append_refuses_out_equal_old(tmp_path, basis):
    log = _append_fixture(tmp_path, basis, [np.nan, 40.0])
    before = open(tmp_path / 'old' / 'index.parquet', 'rb').read()
    with pytest.raises(ValueError, match='old store'):
        aenstore.append(str(tmp_path / 'old'), [str(tmp_path / 'd1')], str(tmp_path / 's.parquet'), str(tmp_path / 'old') + '/', log=log)
    assert open(tmp_path / 'old' / 'index.parquet', 'rb').read() == before
