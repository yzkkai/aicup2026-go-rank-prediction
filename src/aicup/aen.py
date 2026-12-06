"""Additive evidence network (AEN) on the per-ply store of aicup.aenstore.

Per ply t: e_t = head_side(MLP(x_t)) in R^10 (x_t = the arm's z columns + scalars). Per game g and side s:
m_gs = N_gs^(-gamma1_s) * sum_t e_t, estimated from the stored plies as N_gs^(1-gamma1_s) * mean (exact when all
plies are stored; a side with no plies gives 0). N_gs is the game's full per-side move count: the index's
n_own_full / n_opp_full when it has them (games extracted at ply step 3 store about a third of their plies),
else the stored count. Per bag (query) of K games:
logit(c) = bias_c + sum_s softplus(alpha_s) * K^(-gamma2_s) * sum_g m_gs[c]; per game the same with K = 1.
Loss: weighted CE of the bag + aux x CE of each game. Spec docs/superpowers/specs/2026-11-10-evidence-net-design.md.
"""
import dataclasses
import hashlib
import json
import math

import numpy as np
import pandas as pd

from . import aenstore, aggregate
from .metrics import LEVELS

SIZES = (5, 10, 15, 20)
_S = aenstore.SCALARS
_PLAY = list(range(0, aenstore.PLAY_DIM))
_POOL = list(range(aenstore.PLAY_DIM, aenstore.PLAY_DIM + aenstore.POOL_DIM))
_idx = lambda names: [_S.index(n) for n in names]       # noqa: E731
ARMS = {
    't0': ([], _idx(aenstore.T0)),
    't0t1': (_PLAY, _idx(aenstore.T0 + aenstore.T1)),
    't0t1_pool': (_PLAY + _POOL, _idx(aenstore.T0 + aenstore.T1)),
    't0t1_course': (_PLAY, _idx(aenstore.T0 + aenstore.T1 + aenstore.T2)),
    'all': (_PLAY + _POOL, _idx(_S)),
}
SIDE_NAMES = ('own', 'opp')                               # parameter index 0 = own (side == 1), 1 = opponent
ALPHA0 = math.log(math.e - 1.0)                           # softplus(ALPHA0) = 1


@dataclasses.dataclass
class AENConfig:
    arm: str
    epochs: int
    seeds: tuple = (0, 1, 2)
    plies: int = 48
    aux: float = 0.3
    lr: float = 1e-3
    wd: float = 1e-2
    batch_bags: int = 64
    bags_per_player: int = 4
    refit_steps: int = 200
    refit_bags: int = 8
    inner_frac: float = 0.1


def columns(arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm {arm!r}; one of {sorted(ARMS)}')
    return ARMS[arm]


def _torch():
    import torch
    return torch


def _module():
    torch = _torch()
    nn = torch.nn

    class AENet(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.GELU())
            self.head_own, self.head_opp = nn.Linear(256, 10), nn.Linear(256, 10)
            self.alpha = nn.Parameter(torch.full((2,), ALPHA0))
            self.gamma1 = nn.Parameter(torch.ones(2))
            self.gamma2 = nn.Parameter(torch.zeros(2))
            self.bias = nn.Parameter(torch.zeros(10))

        def evidence(self, x, side):
            h = self.mlp(x)
            return torch.where(side[:, None] == 1, self.head_own(h), self.head_opp(h))

        def game_pooled(self, e, side, game_of, n_true):
            """(G, 2, 10) m_gs from ply evidence of a sample (or all) of each game's plies."""
            G = n_true.shape[0]
            out = []
            for si, sv in enumerate((1, 0)):
                m = side == sv
                sums = torch.zeros(G, e.shape[1], dtype=e.dtype, device=e.device).index_add(0, game_of[m], e[m])
                cnt = torch.bincount(game_of[m], minlength=G).to(e.dtype)
                n = n_true[:, si].to(e.dtype)
                scale = torch.where((n > 0) & (cnt > 0), n.clamp(min=1) ** (1 - self.gamma1[si]) / cnt.clamp(min=1),
                                    torch.zeros_like(n))
                out.append(sums * scale[:, None])
            return torch.stack(out, 1)

        def combine(self, mg, bag_of_game, n_bags):
            """bag logits (B, 10) and game logits (G, 10) from m_gs (G, 2, 10)."""
            a = torch.nn.functional.softplus(self.alpha)
            K = torch.bincount(bag_of_game, minlength=n_bags).to(mg.dtype).clamp(min=1)
            bag = self.bias.expand(n_bags, -1).clone()
            for si in range(2):
                s = torch.zeros(n_bags, mg.shape[2], dtype=mg.dtype, device=mg.device).index_add(0, bag_of_game, mg[:, si])
                bag = bag + a[si] * K[:, None] ** (-self.gamma2[si]) * s
            games = self.bias + (a[None, :, None] * mg).sum(1)
            return bag, games

        def pool(self, e, side, game_of, n_true, bag_of_game, n_bags):
            return self.combine(self.game_pooled(e, side, game_of, n_true), bag_of_game, n_bags)

        def forward(self, x, side, game_of, n_true, bag_of_game, n_bags):
            return self.pool(self.evidence(x, side), side, game_of, n_true, bag_of_game, n_bags)

    return AENet


def AENet(d):                                             # noqa: N802 (class factory: torch imported lazily)
    return _module()(d)


def loss(bag_logits, game_logits, y_bag, y_game, w_bag, aux=0.3):
    """mean(w * CE(bag)) + aux * mean CE(game); w_bag are the epoch's cell weights (mean 1 over the epoch), so a
    batch does not renormalise them."""
    torch = _torch()
    ce = torch.nn.functional.cross_entropy
    return (w_bag.to(bag_logits.dtype) * ce(bag_logits, y_bag, reduction='none')).mean() + aux * ce(game_logits, y_game)


# ---------- bags ----------

def _class_of(index):
    return index.groupby('player_id')['rank'].first().map(LEVELS.index)


def sample_bags(index, players, rng, bags_per_player=4, sizes=SIZES):
    """Bags drawn like aggregate.pseudo_queries: per player `bags_per_player` bags, sizes cycling `sizes`, each of
    distinct games of one colour (a colour with enough games, drawn at random); a size no colour can fill is skipped.
    Only split=train rows of `players`. Returns [(player_id, size, iloc positions in index)]."""
    ok = index['player_id'].isin(set(players)).to_numpy().copy()
    if 'split' in index:
        ok &= (index['split'].fillna('__missing__') == 'train').to_numpy()
    sub = np.flatnonzero(ok)
    groups = {}
    for (pid, _), pos in index.iloc[sub].groupby(['player_id', 'own_color'], sort=True).indices.items():
        groups.setdefault(pid, []).append(sub[pos])
    out = []
    for pid in sorted(groups):
        gl = groups[pid]
        for b in range(bags_per_player):
            size = sizes[b % len(sizes)]
            elig = [g for g in gl if len(g) >= size]
            if not elig:
                continue
            g = elig[int(rng.integers(len(elig)))]
            out.append((pid, size, np.sort(rng.choice(g, size, replace=False))))
    return out


def bag_weights(bags, index, y_of=None):
    y = _class_of(index) if y_of is None else y_of
    meta = pd.DataFrame({'player_id': [p for p, _, _ in bags], 'size': [s for _, s, _ in bags],
                         'y': [int(y[p]) for p, _, _ in bags]})
    return aggregate.query_weights(meta, 'cell')


def split_inner(players, seed, frac=0.1):
    """(inner, fit): a seeded `frac` of the players held out of training for the calibration refit."""
    perm = np.random.default_rng(seed).permutation(sorted(set(players)))
    n_in = int(round(frac * len(perm))) if len(perm) >= 10 else 0
    return sorted(perm[:n_in].tolist()), sorted(perm[n_in:].tolist())


# ---------- store access (vectorised) ----------

def _true_counts(index, n):
    """{1: own, 0: opp} full per-side move counts: n_own_full / n_opp_full of the index when it has both, else the
    stored counts `n` (the very arrays)."""
    if 'n_own_full' in index and 'n_opp_full' in index:
        return {1: index['n_own_full'].to_numpy(np.int64), 0: index['n_opp_full'].to_numpy(np.int64)}
    return n


class Prep:
    """Per-game arrays of the store for fast sampling: own / opp row lists in game order with offsets."""

    def __init__(self, store, index):
        self.store, self.index = store, index.reset_index(drop=True)
        self.start = self.index['start'].to_numpy(np.int64)
        self.n = {1: self.index['n_own'].to_numpy(np.int64), 0: self.index['n_opp'].to_numpy(np.int64)}
        self.n_true = _true_counts(self.index, self.n)
        side = np.asarray(store['side'])
        self.rows = {sv: np.flatnonzero(side == sv).astype(np.int64) for sv in (1, 0)}
        self.off = {sv: np.concatenate([[0], np.cumsum(self.n[sv])[:-1]]) for sv in (1, 0)}
        for sv in (1, 0):
            if len(self.rows[sv]) != self.n[sv].sum():
                raise ValueError('store side counts differ from the index')
        self.y_of = _class_of(self.index) if 'rank' in self.index and self.index['rank'].isin(LEVELS).all() else None
        self.at = pd.Series(np.arange(len(self.index)), index=self.index['game_key'])

    def step1_games(self):
        """Bool per game: stored plies = all its plies (extracted at ply step 1)."""
        return (self.n_true[1] == self.n[1]) & (self.n_true[0] == self.n[0])

    def sample_side(self, games, sv, k, rng):
        """(store rows, local game index) of side sv for the games (index positions): up to k plies per game drawn
        without replacement (all when rng is None or the game has <= k)."""
        n = self.n[sv][games]
        off = self.off[sv][games]
        if rng is None or k is None or n.max(initial=0) <= k:
            m = n
            loc = np.repeat(off - np.concatenate([[0], np.cumsum(m)[:-1]]), m) + np.arange(m.sum())
            return self.rows[sv][loc], np.repeat(np.arange(len(games)), m)
        nmax = int(n.max())
        u = rng.random((len(games), nmax))
        u[np.arange(nmax)[None, :] >= n[:, None]] = 2.0                  # invalid slots sort last
        kk = min(k, nmax)
        pick = np.argsort(u, axis=1)[:, :kk]
        valid = np.arange(kk)[None, :] < np.minimum(n, k)[:, None]
        loc = (off[:, None] + pick)[valid]
        return self.rows[sv][loc], np.repeat(np.arange(len(games)), valid.sum(1))


def prepare(store, index):
    return Prep(store, index)


def _gather(prep, game_ilocs, cfg, rng, device):
    """Tensors for games at index positions game_ilocs: x, side, game_of (local), n_true (G, 2: full per-side counts)."""
    torch = _torch()
    zc, sc = columns(cfg.arm)
    g = np.asarray(game_ilocs, np.int64)
    r1, g1 = prep.sample_side(g, 1, cfg.plies, rng)
    r0, g0 = prep.sample_side(g, 0, cfg.plies, rng)
    pos = np.concatenate([r1, r0])
    order = np.argsort(pos, kind='stable')                            # sequential reads of the memmaps
    pos, game_of = pos[order], np.concatenate([g1, g0])[order]
    side = np.concatenate([np.ones(len(r1), np.int64), np.zeros(len(r0), np.int64)])[order]
    parts = [np.asarray(prep.store['s'][pos][:, sc], np.float32)]
    if zc:
        parts.insert(0, np.asarray(prep.store['z'][pos, :len(zc)], np.float32))   # arms use a prefix of z
    x = np.concatenate(parts, 1)
    n_true = np.stack([prep.n_true[1][g], prep.n_true[0][g]], 1).astype(np.float32)
    t = lambda a, dt=None: torch.as_tensor(a, dtype=dt, device=device)   # noqa: E731
    return t(x), t(side), t(game_of), t(n_true)


def _batch_arrays(prep, bags, cfg, rng, w):
    games = np.concatenate([r for _, _, r in bags])
    bog = np.repeat(np.arange(len(bags)), [len(r) for _, _, r in bags])
    yb = np.array([int(prep.y_of[p]) for p, _, _ in bags])
    return games, bog, yb, np.asarray(w, np.float32), rng.integers(1 << 62)


def _batch_tensors(prep, arrays, cfg, device):
    torch = _torch()
    games, bog, yb, w, seed = arrays
    x, side, game_of, n_true = _gather(prep, games, cfg, np.random.default_rng(seed), device)
    t = lambda a: torch.as_tensor(a, device=device)        # noqa: E731
    return x, side, game_of, n_true, t(bog), t(yb), t(yb[bog]), t(w)


# ---------- training ----------

def build_net(cfg, state=None, device='cpu'):
    zc, sc = columns(cfg.arm)
    net = AENet(len(zc) + len(sc)).to(device)
    if state is not None:
        net.load_state_dict(state)
    return net.eval()


def _game_sums(net, prep, game_ilocs, cfg, device, chunk_games=4096):
    """Evidence sums S (G, 2, 10) over every stored ply, the number of stored plies cnt (G, 2) and the full counts
    N (G, 2) as tensors (no grad)."""
    torch = _torch()
    S, C, N = [], [], []
    with torch.no_grad():
        for a in range(0, len(game_ilocs), chunk_games):
            g = game_ilocs[a:a + chunk_games]
            x, side, game_of, n_true = _gather(prep, g, cfg, None, device)
            e = net.evidence(x, side)
            out = []
            for sv in (1, 0):
                m = side == sv
                out.append(torch.zeros(len(g), 10, device=device).index_add(0, game_of[m], e[m]))
            S.append(torch.stack(out, 1))
            C.append(torch.as_tensor(np.stack([prep.n[1][g], prep.n[0][g]], 1).astype(np.float32), device=device))
            N.append(n_true)
    cat = lambda a, shape: torch.cat(a) if a else torch.zeros(*shape)      # noqa: E731
    return cat(S, (0, 2, 10)), cat(C, (0, 2)), cat(N, (0, 2))


def _mg_from_sums(net, S, cnt, N):
    """m_gs = S / cnt * N^(1-gamma1) (0 where cnt = 0), computed as S * N^-gamma1 * (N / cnt) so that cnt = N gives
    exactly the all-ply S * N^-gamma1."""
    torch = _torch()
    g1 = net.gamma1[None, :]
    scale = torch.where(cnt > 0, N.clamp(min=1) ** (-g1) * (N / cnt.clamp(min=1)), torch.zeros_like(N))
    return S * scale[:, :, None]


SCALAR_PARAMS = ('alpha', 'gamma1', 'gamma2', 'bias')


def _refit(net, prep, inner, cfg, rng, device, log):
    """alpha, gamma1, gamma2, bias on the inner players' bags with all-ply scoring; everything else frozen."""
    torch = _torch()
    ok = prep.step1_games()          # scored queries are step 1: calibrate at that noise level, not on step-3 games
    if ok.all():
        bags = sample_bags(prep.index, inner, rng, bags_per_player=cfg.refit_bags)
    else:
        keep = np.flatnonzero(ok)
        bags = [(p, k, keep[r]) for p, k, r in
                sample_bags(prep.index.iloc[keep], inner, rng, bags_per_player=cfg.refit_bags)]
    if not bags:
        return
    games = np.unique(np.concatenate([r for _, _, r in bags]))
    S, cnt, N = _game_sums(net, prep, games, cfg, device)
    loc = {g: i for i, g in enumerate(games)}
    gi = torch.as_tensor(np.concatenate([[loc[g] for g in r] for _, _, r in bags]), device=device)
    bog = torch.as_tensor(np.repeat(np.arange(len(bags)), [len(r) for _, _, r in bags]), device=device)
    yb = torch.as_tensor([int(prep.y_of[p]) for p, _, _ in bags], device=device)
    w = torch.as_tensor(np.asarray(bag_weights(bags, prep.index, prep.y_of), np.float32), device=device)
    opt = torch.optim.Adam([getattr(net, k) for k in SCALAR_PARAMS], lr=0.05)
    for _ in range(cfg.refit_steps):
        bag, _ = net.combine(_mg_from_sums(net, S, cnt, N)[gi], bog, len(bags))
        lo = (w * torch.nn.functional.cross_entropy(bag, yb, reduction='none')).mean()
        opt.zero_grad()
        lo.backward()
        opt.step()
    log(f'refit on {len(inner)} inner players, {len(bags)} bags: loss {lo.item():.4f}, '
        f'gamma1 {net.gamma1.detach().cpu().numpy().round(3)}, gamma2 {net.gamma2.detach().cpu().numpy().round(3)}')


def state_digest(state):
    h = hashlib.sha1()
    for k in sorted(state):
        h.update(k.encode())
        h.update(np.ascontiguousarray(state[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


def params_of(net):
    return {k: getattr(net, k).detach().cpu().numpy().astype(float).tolist() for k in SCALAR_PARAMS}


def train_fold(store, index, players_train, cfg, device, log=print, prep=None, on_epoch=None):
    """One model per seed on `players_train` minus a seeded inner share (split_inner) used only for the refit of
    alpha, gammas, bias. Batches are built in a background thread. on_epoch(seed, epoch, net, inner): called after
    each epoch (net in train mode; the callback must not change it). Returns (state_dicts, params)."""
    import concurrent.futures as cf
    torch = _torch()
    prep = prep or prepare(store, index)
    states, params = [], []
    for seed in cfg.seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        inner, fit = split_inner(players_train, seed, cfg.inner_frac)
        net = build_net(cfg, device=device).train()
        scal = [getattr(net, k) for k in SCALAR_PARAMS]
        rest = [p for n_, p in net.named_parameters() if n_ not in SCALAR_PARAMS]
        opt = torch.optim.AdamW([{'params': rest, 'weight_decay': cfg.wd}, {'params': scal, 'weight_decay': 0.0}], lr=cfg.lr)
        sched, ex = None, cf.ThreadPoolExecutor(1)
        for ep in range(cfg.epochs):
            bags = sample_bags(index, fit, rng, bags_per_player=cfg.bags_per_player)
            if sched is None:
                steps = cfg.epochs * max(1, math.ceil(len(bags) / cfg.batch_bags))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            w = bag_weights(bags, index, prep.y_of)
            order = rng.permutation(len(bags))
            chunks = [order[a:a + cfg.batch_bags] for a in range(0, len(order), cfg.batch_bags)]
            mk = lambda sel: _batch_arrays(prep, [bags[i] for i in sel], cfg, rng, w[sel])   # noqa: E731
            tot, nb = 0.0, 0
            nxt = ex.submit(_batch_tensors, prep, mk(chunks[0]), cfg, device) if chunks else None
            for i in range(len(chunks)):
                batch = nxt.result()
                nxt = ex.submit(_batch_tensors, prep, mk(chunks[i + 1]), cfg, device) if i + 1 < len(chunks) else None
                x, side, game_of, n_true, bog, yb, yg, wb = batch
                bag, games = net(x, side, game_of, n_true, bog, len(chunks[i]))
                lo = loss(bag, games, yb, yg, wb, cfg.aux)
                opt.zero_grad()
                lo.backward()
                opt.step()
                sched.step()
                tot, nb = tot + lo.item(), nb + 1
            log(f'seed {seed} epoch {ep + 1}/{cfg.epochs}: loss {tot / max(nb, 1):.4f} ({len(bags)} bags)')
            if on_epoch is not None:
                on_epoch(seed, ep + 1, net, inner)
        ex.shutdown()
        net.eval()
        _refit(net, prep, inner, cfg, rng, device, log)
        st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        states.append(st)
        params.append({**params_of(net), 'state_digest': state_digest(st)})
    return states, params


# ---------- scoring ----------

def model_id(p):
    keep = {k: np.round(np.asarray(p[k], float), 6).tolist() for k in SCALAR_PARAMS}
    keep['state_digest'] = p.get('state_digest', '')
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]


def model_set_id(params):
    return hashlib.sha1('|'.join(model_id(p) for p in params).encode()).hexdigest()[:16]


def game_vectors(store, index, games, states, params, cfg, device, prep=None):
    """Per game (game_key list `games`) and model: m_gs over all plies, columns g{model_id}_{own|opp}_{c}; n_own, n_opp.
    ValueError for a game not in the index."""
    prep = prep or prepare(store, index)
    gi = prep.at.reindex(list(games))
    if gi.isna().any():
        raise ValueError(f'games not in the store: {list(gi[gi.isna()].index[:3])}')
    gi = gi.to_numpy(np.int64)
    out = {'game_key': list(games), 'n_own': prep.n[1][gi], 'n_opp': prep.n[0][gi]}
    for st, p in zip(states, params):
        net = build_net(cfg, st, device)
        S, cnt, N = _game_sums(net, prep, gi, cfg, device)
        mg = _mg_from_sums(net, S, cnt, N).detach().cpu().numpy()
        mid = model_id(p)
        for si, s in enumerate(SIDE_NAMES):
            for c in range(10):
                out[f'g{mid}_{s}_{c}'] = mg[:, si, c].astype(np.float32)
    return pd.DataFrame(out)


def _softplus(x):
    x = np.asarray(x, float)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def query_logits(gv, game_keys, params):
    """(q, 10) logits: mean over the models `params` (looked up in gv by model_id; KeyError if gv lacks one) of
    bias + sum_s softplus(alpha_s) K^-gamma2_s sum_g m_gs; games absent from gv are skipped; a query with none is a
    NaN row."""
    at = pd.Series(np.arange(len(gv)), index=gv['game_key'])
    q = len(game_keys)
    out = np.zeros((q, 10))
    idx = [at.reindex(list(k)).dropna().to_numpy(np.int64) for k in game_keys]
    lens = np.array([len(i) for i in idx])
    for p in params:
        mid = model_id(p)
        cols = [[f'g{mid}_{s}_{c}' for c in range(10)] for s in SIDE_NAMES]
        if cols[0][0] not in gv:
            raise KeyError(f'game vectors lack model {mid}')
        M = np.stack([gv[c].to_numpy(np.float64) for c in cols], 1)                     # (G, 2, 10)
        a = _softplus(p['alpha'])
        L = np.tile(np.asarray(p['bias'], float), (q, 1))
        for k in np.unique(lens[lens > 0]):
            qi = np.flatnonzero(lens == k)
            tot = M[np.stack([idx[i] for i in qi])].sum(1)
            L[qi] += sum(a[s] * k ** (-p['gamma2'][s]) * tot[:, s] for s in range(2))
        out += L
    out /= len(params)
    out[lens == 0] = np.nan
    return out


def forward_games(net, store, rows, cfg, device):
    """Logits (10,) of one query made of the games `rows` (index rows), all plies, through the training forward."""
    torch = _torch()
    ix = rows.reset_index()
    prep = prepare_subset(store, ix)
    with torch.no_grad():
        x, side, game_of, n_true = _gather(prep, np.arange(len(ix)), cfg, None, device)
        bag, _ = net(x, side, game_of, n_true, torch.zeros(len(ix), dtype=torch.long, device=device), 1)
    return bag[0].cpu().numpy()


def prepare_subset(store, rows):
    """A Prep over the given index rows only (their plies keep their store positions)."""
    pr = Prep.__new__(Prep)
    pr.store, pr.index = store, rows.reset_index(drop=True)
    pr.start = pr.index['start'].to_numpy(np.int64)
    pr.n = {1: pr.index['n_own'].to_numpy(np.int64), 0: pr.index['n_opp'].to_numpy(np.int64)}
    pr.n_true = _true_counts(pr.index, pr.n)
    side = np.asarray(store['side'])
    rws = {1: [], 0: []}
    for lo, n in zip(pr.start, pr.n[1] + pr.n[0]):
        sd = side[lo:lo + n]
        for sv in (1, 0):
            rws[sv].append(lo + np.flatnonzero(sd == sv))
    pr.rows = {sv: np.concatenate(rws[sv]).astype(np.int64) if rws[sv] else np.zeros(0, np.int64) for sv in (1, 0)}
    pr.off = {sv: np.concatenate([[0], np.cumsum(pr.n[sv])[:-1]]) for sv in (1, 0)}
    pr.y_of, pr.at = None, pd.Series(np.arange(len(pr.index)), index=pr.index['game_key'])
    return pr


def probs(logits):
    L = np.asarray(logits, float)
    out = np.full(L.shape, 1.0 / L.shape[1])
    ok = ~np.isnan(L).any(1)
    z = L[ok] - L[ok].max(1, keepdims=True)
    e = np.exp(z)
    out[ok] = e / e.sum(1, keepdims=True)
    return out
