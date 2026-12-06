"""AEN core (aicup.aen): pooling, sampled estimator, loss, bag sampler, training, scoring."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
from aicup import aen, aenstore, aggregate  # noqa: E402
from aicup.metrics import LEVELS  # noqa: E402

D_Z = aenstore.PLAY_DIM + aenstore.POOL_DIM
D_S = len(aenstore.SCALARS)


def toy_store(n_players=40, games_per=12, plies=(20, 40), seed=0, signal=0.0, n_classes=10, extra_splits=()):
    """Store dict (z, s, side) + index; player p has class p % n_classes; z[:, 0] = signal * class + noise."""
    rng = np.random.default_rng(seed)
    Z, S, SIDE, rows, at = [], [], [], [], 0
    players = [(f'p{i}', i % n_classes, 'train') for i in range(n_players)]
    players += [(f'x{i}', i % n_classes, sp) for i, sp in enumerate(extra_splits)]
    for pid, y, split in players:
        colour = 'BW'[int(pid[1:]) % 2]                  # deterministic (str hash is salted per process)
        for g in range(games_per):
            n = int(rng.integers(*plies))
            side = (np.arange(n) % 2 == (0 if colour == 'B' else 1)).astype(np.int8)
            z = rng.normal(size=(n, D_Z)).astype(np.float16)
            z[:, 0] += np.float16(signal * y)
            Z.append(z)
            S.append(rng.normal(size=(n, D_S)).astype(np.float32))
            SIDE.append(side)
            rows.append({'game_key': f'{pid}:{g}', 'start': at, 'n_own': int(side.sum()), 'n_opp': int(n - side.sum()),
                         'own_color': colour, 'hd': 0, 'player_id': pid, 'rank': LEVELS[y],
                         'fold': int(pid[1:]) % 5 if split == 'train' else -1, 'split': split})
            at += n
    store = {'z': np.concatenate(Z), 's': np.concatenate(S), 'side': np.concatenate(SIDE)}
    return store, pd.DataFrame(rows)


def test_pooling_formula_against_bruteforce():
    torch.manual_seed(0)
    net = aen.AENet(d=4)
    with torch.no_grad():
        net.gamma1.copy_(torch.tensor([0.5, 0.3]))
        net.gamma2.copy_(torch.tensor([0.7, 0.2]))
    e = torch.randn(9, 10)
    side = torch.tensor([1, 0, 1, 0, 1, 1, 0, 0, 1])
    game_of = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    n_true = torch.tensor([[2.0, 1.0], [2.0, 1.0], [1.0, 2.0]])          # (G, own/opp) = the counts given: all plies
    bag_of_game = torch.tensor([0, 0, 0])
    bag, games = net.pool(e, side, game_of, n_true, bag_of_game, 1)
    want = net.bias.detach().clone()
    for s, si in ((1, 0), (0, 1)):
        acc = torch.zeros(10)
        for g in range(3):
            m = (game_of == g) & (side == s)
            acc += n_true[g, si] ** (-net.gamma1[si]) * e[m].sum(0)
        want = want + torch.nn.functional.softplus(net.alpha[si]) * 3 ** (-net.gamma2[si]) * acc
    torch.testing.assert_close(bag[0], want, atol=1e-5, rtol=1e-5)
    assert games.shape == (3, 10)


def test_sampled_estimator_unbiased_and_exact_on_all_plies():
    torch.manual_seed(1)
    net = aen.AENet(d=4)
    e = torch.randn(40, 10)
    side = torch.ones(40, dtype=torch.long)
    game_of = torch.zeros(40, dtype=torch.long)
    full, _ = net.pool(e, side, game_of, torch.tensor([[40.0, 0.0]]), torch.tensor([0]), 1)
    rng = np.random.default_rng(0)
    est = []
    for _ in range(3000):
        k = torch.from_numpy(rng.integers(0, 40, 8))
        b, _ = net.pool(e[k], side[k], game_of[k], torch.tensor([[40.0, 0.0]]), torch.tensor([0]), 1)
        est.append(b[0])
    torch.testing.assert_close(torch.stack(est).mean(0), full[0], atol=0.05, rtol=0.02)


def test_side_without_plies_contributes_zero_and_is_finite():
    net = aen.AENet(d=4)
    e = torch.randn(3, 10)
    side = torch.ones(3, dtype=torch.long)                  # own only, no opponent plies
    bag, games = net.pool(e, side, torch.zeros(3, dtype=torch.long), torch.tensor([[3.0, 0.0]]), torch.tensor([0]), 1)
    assert torch.isfinite(bag).all() and torch.isfinite(games).all()
    only_own = net.bias + torch.nn.functional.softplus(net.alpha[0]) * 3.0 ** (-net.gamma1[0]) * e.sum(0)
    torch.testing.assert_close(bag[0], only_own, atol=1e-5, rtol=1e-5)


def test_loss_value_on_toy_bag():
    bag = torch.tensor([[2.0, 0.0] + [0.0] * 8, [0.0, 1.0] + [0.0] * 8])
    games = torch.tensor([[1.0] + [0.0] * 9, [0.0] * 10, [0.0, 3.0] + [0.0] * 8])
    y_bag, y_game = torch.tensor([0, 1]), torch.tensor([0, 0, 1])
    w = torch.tensor([1.0, 3.0])
    ce = torch.nn.functional.cross_entropy
    want = (w * ce(bag, y_bag, reduction='none')).mean() + 0.3 * ce(games, y_game)   # w already epoch-normalised
    torch.testing.assert_close(aen.loss(bag, games, y_bag, y_game, w, aux=0.3), want)


def test_bags_follow_pseudo_query_rules_and_cell_weights():
    store, ix = toy_store(n_players=20, games_per=12)
    ix.loc[ix.player_id == 'p3', 'own_color'] = np.where(np.arange(12) < 6, 'B', 'W')     # 6 + 6: no colour has 10
    bags = aen.sample_bags(ix, sorted(ix.player_id.unique()), np.random.default_rng(0), bags_per_player=4)
    for pid, size, rows in bags:
        g = ix.iloc[rows]
        assert len(rows) == size == len(set(rows)) and (g.player_id == pid).all() and g.own_color.nunique() == 1
    assert {s for p, s, _ in bags if p == 'p3'} <= {5}                              # sizes 10/15/20 not fillable
    meta = pd.DataFrame({'player_id': [p for p, _, _ in bags], 'size': [s for _, s, _ in bags],
                         'y': [LEVELS.index(ix.set_index('player_id')['rank'].groupby(level=0).first()[p]) for p, _, _ in bags]})
    np.testing.assert_allclose(aen.bag_weights(bags, ix), aggregate.query_weights(meta, 'cell'))


def test_val_heldout_test_rows_never_in_training_bags():
    store, ix = toy_store(n_players=20, extra_splits=('val', 'heldout', 'test'))
    seen = []
    orig = aen.sample_bags

    def spy(index, players, rng, **kw):
        out = orig(index, players, rng, **kw)
        seen.extend(index.iloc[r].split.unique().tolist() + index.iloc[r].player_id.unique().tolist() for _, _, r in out)
        return out
    import unittest.mock as um
    train_players = [f'p{i}' for i in range(10)]
    with um.patch.object(aen, 'sample_bags', spy):
        aen.train_fold(store, ix, train_players, aen.AENConfig(arm='t0t1', epochs=1, seeds=(0,), bags_per_player=1,
                                                               batch_bags=8, refit_steps=5), 'cpu', log=lambda *_: None)
    flat = {v for s in seen for v in s}
    assert flat <= {'train', *train_players}


def _shift_params(states, params):
    """Move alpha / gammas well away from their init in both the states and the params."""
    for j, (st, p) in enumerate(zip(states, params)):
        st['gamma1'] = torch.tensor([0.4, 0.6 + 0.1 * j]); st['gamma2'] = torch.tensor([0.6, 0.3])
        st['alpha'] = torch.tensor([0.2, -0.3])
        p.update(aen.params_of(aen.build_net(aen.AENConfig(arm='t0t1', epochs=1), st)))
        p['state_digest'] = aen.state_digest(st)


def test_query_logits_equals_forward_with_all_plies():
    store, ix = toy_store(n_players=10, games_per=6)
    ix.loc[0, ['n_own', 'n_opp']] = [ix.loc[0, 'n_own'] + ix.loc[0, 'n_opp'], 0]      # game 0: no opponent plies
    n0 = int(ix.loc[0, 'n_own'])
    store['side'][int(ix.loc[0, 'start']):int(ix.loc[0, 'start']) + n0] = 1
    cfg = aen.AENConfig(arm='t0t1', epochs=1, seeds=(0, 1), bags_per_player=1, batch_bags=4, refit_steps=3)
    states, params = aen.train_fold(store, ix, sorted(ix.player_id.unique()), cfg, 'cpu', log=lambda *_: None)
    _shift_params(states, params)
    games = ix.game_key.tolist()[:5]
    gv = aen.game_vectors(store, ix, games, states, params, cfg, 'cpu')
    L = aen.query_logits(gv, [tuple(games)], params)
    want = np.mean([aen.forward_games(aen.build_net(cfg, st), store, ix.set_index('game_key').loc[games], cfg, 'cpu')
                    for st in states], 0)
    np.testing.assert_allclose(L[0], want, atol=1e-4)


def test_query_logits_refuses_models_not_in_the_vectors():
    store, ix = toy_store(n_players=10, games_per=6)
    cfg = aen.AENConfig(arm='t0', epochs=1, seeds=(0, 1), bags_per_player=1, batch_bags=4, refit_steps=3)
    states, params = aen.train_fold(store, ix, sorted(ix.player_id.unique()), cfg, 'cpu', log=lambda *_: None)
    gv = aen.game_vectors(store, ix, ix.game_key.tolist()[:4], states[:1], params[:1], cfg, 'cpu')
    with pytest.raises(KeyError, match='model'):
        aen.query_logits(gv, [tuple(ix.game_key[:4])], params[1:])                  # a model the vectors lack
    gv2 = aen.game_vectors(store, ix, ix.game_key.tolist()[:4], states, params, cfg, 'cpu')
    np.testing.assert_allclose(aen.query_logits(gv2, [tuple(ix.game_key[:4])], params[:1]),
                               aen.query_logits(gv, [tuple(ix.game_key[:4])], params[:1]))   # picks by id, not position
    assert aen.model_id(params[0]) != aen.model_id(params[1])


def test_inner_players_never_in_training_bags():
    store, ix = toy_store(n_players=40)
    players = sorted(ix.player_id.unique())
    inner, fit = aen.split_inner(players, seed=0, frac=0.1)
    assert len(inner) == 4 and not set(inner) & set(fit) and sorted(inner + fit) == players
    calls = []
    orig = aen.sample_bags

    def spy(index, pl, rng, **kw):
        calls.append(set(pl))
        return orig(index, pl, rng, **kw)
    import unittest.mock as um
    cfg = aen.AENConfig(arm='t0', epochs=2, seeds=(0,), bags_per_player=1, batch_bags=8, refit_steps=2)
    with um.patch.object(aen, 'sample_bags', spy):
        aen.train_fold(store, ix, players, cfg, 'cpu', log=lambda *_: None)
    assert calls[:-1] == [set(fit)] * 2 and calls[-1] == set(inner)              # 2 training epochs, then the refit


def test_vectorised_sampling_takes_own_side_rows_and_respects_counts():
    store, ix = toy_store(n_players=6, games_per=4, plies=(5, 140))
    prep = aen.prepare(store, ix)
    rng = np.random.default_rng(0)
    g = np.arange(len(ix))
    for sv, col in ((1, 'n_own'), (0, 'n_opp')):
        rows, game_of = prep.sample_side(g, sv, 48, rng)
        assert (store['side'][rows] == sv).all()
        cnt = np.bincount(game_of, minlength=len(g))
        np.testing.assert_array_equal(cnt, np.minimum(ix[col].to_numpy(), 48))
        for gi in g:                                                               # rows inside the game, no repeats
            r = rows[game_of == gi]
            lo = ix.start[gi]
            assert ((r >= lo) & (r < lo + ix.n_own[gi] + ix.n_opp[gi])).all() and len(set(r)) == len(r)
    all_rows, _ = prep.sample_side(g, 1, None, None)
    assert len(all_rows) == ix.n_own.sum()


def test_missing_game_skipped_and_empty_query_uniform():
    store, ix = toy_store(n_players=10, games_per=6)
    cfg = aen.AENConfig(arm='t0', epochs=1, seeds=(0,), bags_per_player=1, batch_bags=4, refit_steps=3)
    states, params = aen.train_fold(store, ix, sorted(ix.player_id.unique()), cfg, 'cpu', log=lambda *_: None)
    gv = aen.game_vectors(store, ix, ix.game_key.tolist()[:3], states, params, cfg, 'cpu')
    L = aen.query_logits(gv, [tuple(ix.game_key[:3]) + ('nope',), tuple(ix.game_key[:3]), ('nope',)], params)
    np.testing.assert_allclose(L[0], L[1])
    assert np.isnan(L[2]).all()
    P = aen.probs(L)
    np.testing.assert_allclose(P[2], np.full(10, 0.1))
    np.testing.assert_allclose(P.sum(1), 1)
    assert aen.model_set_id(params) == aen.model_set_id([dict(p) for p in params])


def test_planted_signal_learned():
    store, ix = toy_store(n_players=80, games_per=12, signal=1.0, seed=3)
    tr = [f'p{i}' for i in range(20, 80)]                     # 6 players per class
    te = [f'p{i}' for i in range(20)]                         # two held-out players per class
    cfg = aen.AENConfig(arm='t0t1_pool', epochs=4, seeds=(0,), bags_per_player=8, batch_bags=16, refit_steps=20, lr=3e-3)
    torch.manual_seed(0)
    states, params = aen.train_fold(store, ix, tr, cfg, 'cpu', log=lambda *_: None)
    tix = ix[ix.player_id.isin(te)]
    gv = aen.game_vectors(store, ix, tix.game_key.tolist(), states, params, cfg, 'cpu')
    qs = [tuple(g.game_key[:10]) for _, g in tix.groupby('player_id')]
    y = np.array([LEVELS.index(g['rank'].iloc[0]) for _, g in tix.groupby('player_id')])
    P = aen.probs(aen.query_logits(gv, qs, params))
    sc = aggregate.score_probs(P, y)
    print("planted score", sc)
    assert sc > 0.6


# ---------- full side counts (track F: step-3 games in the store) ----------

def _old_gather(prep, game_ilocs, cfg, rng, device):
    """Frozen copy of aen._gather before the full counts existed (n_true from the stored counts)."""
    torch = aen._torch()
    zc, sc = aen.columns(cfg.arm)
    g = np.asarray(game_ilocs, np.int64)
    r1, g1 = prep.sample_side(g, 1, cfg.plies, rng)
    r0, g0 = prep.sample_side(g, 0, cfg.plies, rng)
    pos = np.concatenate([r1, r0])
    order = np.argsort(pos, kind='stable')
    pos, game_of = pos[order], np.concatenate([g1, g0])[order]
    side = np.concatenate([np.ones(len(r1), np.int64), np.zeros(len(r0), np.int64)])[order]
    parts = [np.asarray(prep.store['s'][pos][:, sc], np.float32)]
    if zc:
        parts.insert(0, np.asarray(prep.store['z'][pos, :len(zc)], np.float32))
    x = np.concatenate(parts, 1)
    n_true = np.stack([prep.n[1][g], prep.n[0][g]], 1).astype(np.float32)
    t = lambda a, dt=None: torch.as_tensor(a, dtype=dt, device=device)   # noqa: E731
    return t(x), t(side), t(game_of), t(n_true)


def _with_full(ix, mult=3):
    ix = ix.copy()
    ix['n_own_full'] = ix['n_own'] * mult
    ix['n_opp_full'] = ix['n_opp'] * mult
    return ix


def test_prep_uses_full_counts():
    store, ix = toy_store(n_players=10, games_per=6)
    cfg = aen.AENConfig(arm='t0t1', epochs=1, plies=8)
    g = np.arange(12)
    for make in (lambda s, i: aen.prepare(s, i), lambda s, i: aen.prepare_subset(s, i)):
        old = make(store, ix)                                         # no full-count columns: today's output
        assert old.n_true[1] is old.n[1] and old.n_true[0] is old.n[0]
        for rng_of in (lambda: None, lambda: np.random.default_rng(3)):
            got, want = aen._gather(old, g, cfg, rng_of(), 'cpu'), _old_gather(old, g, cfg, rng_of(), 'cpu')
            for a, b in zip(got, want):
                assert a.dtype == b.dtype and (a == b).all()
        full = make(store, _with_full(ix))
        got = aen._gather(full, g, cfg, np.random.default_rng(3), 'cpu')
        want = _old_gather(full, g, cfg, np.random.default_rng(3), 'cpu')
        assert (got[3] == 3 * want[3]).all() and got[3].shape == (12, 2)
        for a, b in zip(got[:3], want[:3]):                           # plies drawn from the stored rows, unchanged
            assert (a == b).all()
        assert (full.n[1] == ix['n_own'].to_numpy()).all()


def test_mg_from_sums_formula_and_exact_when_counts_full():
    torch = aen._torch()
    net = aen.AENet(d=4)
    with torch.no_grad():
        net.gamma1.copy_(torch.tensor([0.4, 0.7]))
    S = torch.randn(3, 2, 10)
    cnt = torch.tensor([[5.0, 4.0], [3.0, 0.0], [6.0, 2.0]])
    N = torch.tensor([[15.0, 12.0], [3.0, 0.0], [6.0, 7.0]])
    mg = aen._mg_from_sums(net, S, cnt, N)
    g1 = net.gamma1.detach()
    for i in range(3):
        for si in range(2):
            want = torch.zeros(10) if cnt[i, si] == 0 else S[i, si] / cnt[i, si] * N[i, si] ** (1 - g1[si])
            torch.testing.assert_close(mg[i, si], want, atol=1e-6, rtol=1e-6)
    full = aen._mg_from_sums(net, S, N, N)                            # cnt = N: bitwise today's S * N^-gamma1
    old = S * torch.where(N > 0, N.clamp(min=1) ** (-g1[None, :]), torch.zeros_like(N))[:, :, None]
    assert torch.equal(full, old)


def test_step3_game_vectors_equal_forward():
    store, ix = toy_store(n_players=10, games_per=6)
    ix = _with_full(ix)                                               # every game "extracted at step 3"
    ix.loc[0, ['n_own', 'n_opp', 'n_own_full', 'n_opp_full']] = [ix.loc[0, 'n_own'] + ix.loc[0, 'n_opp'], 0,
                                                                  3 * (ix.loc[0, 'n_own'] + ix.loc[0, 'n_opp']), 0]
    n0 = int(ix.loc[0, 'n_own'])
    store['side'][int(ix.loc[0, 'start']):int(ix.loc[0, 'start']) + n0] = 1
    cfg = aen.AENConfig(arm='t0t1', epochs=1, seeds=(0, 1), bags_per_player=1, batch_bags=4, refit_steps=3)
    states, params = aen.train_fold(store, ix, sorted(ix.player_id.unique()), cfg, 'cpu', log=lambda *_: None)
    _shift_params(states, params)
    games = ix.game_key.tolist()[:5]
    gv = aen.game_vectors(store, ix, games, states, params, cfg, 'cpu')
    L = aen.query_logits(gv, [tuple(games)], params)
    want = np.mean([aen.forward_games(aen.build_net(cfg, st), store, ix.set_index('game_key').loc[games], cfg, 'cpu')
                    for st in states], 0)
    np.testing.assert_allclose(L[0], want, atol=1e-4)
    # the full counts matter: with stored counts as N the vectors differ
    gv0 = aen.game_vectors(store, ix.drop(columns=['n_own_full', 'n_opp_full']), games, states, params, cfg, 'cpu')
    assert not np.allclose(gv.filter(like='_own_').to_numpy(), gv0.filter(like='_own_').to_numpy())


def test_refit_uses_step1_games_only():
    import unittest.mock as um
    store, ix = toy_store(n_players=20, games_per=8)
    step3 = (np.arange(len(ix)) % 3 == 0)
    ix['n_own_full'] = np.where(step3, ix['n_own'] * 3, ix['n_own'])
    ix['n_opp_full'] = np.where(step3, ix['n_opp'] * 3, ix['n_opp'])
    cfg = aen.AENConfig(arm='t0', epochs=1, seeds=(0,), refit_bags=4, refit_steps=2)
    prep = aen.prepare(store, ix)
    net = aen.build_net(cfg)
    seen = []
    orig = aen._game_sums

    def spy(net_, prep_, games, *a, **k):
        seen.append(np.asarray(games))
        return orig(net_, prep_, games, *a, **k)
    with um.patch.object(aen, '_game_sums', spy):
        aen._refit(net, prep, sorted(ix.player_id.unique())[:6], cfg, np.random.default_rng(0), 'cpu', lambda *_: None)
    assert len(seen) == 1 and len(seen[0]) > 0
    assert not step3[seen[0]].any()                                   # only games with stored count == full count
    # all-step-1 index: identical bags (same rng stream) to sampling over the whole index
    bags_a = aen.sample_bags(prep.index, sorted(ix.player_id.unique())[:6], np.random.default_rng(0), bags_per_player=4)
    plain = aen.prepare(store, ix.drop(columns=['n_own_full', 'n_opp_full']))
    seen.clear()
    with um.patch.object(aen, '_game_sums', spy):
        aen._refit(aen.build_net(cfg), plain, sorted(ix.player_id.unique())[:6], cfg, np.random.default_rng(0), 'cpu',
                   lambda *_: None)
    assert (seen[0] == np.unique(np.concatenate([r for _, _, r in bags_a]))).all()
