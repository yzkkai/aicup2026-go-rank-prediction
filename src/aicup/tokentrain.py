"""Class-token trainer: stage 1a (supervised x_c, opponent tokens y_c) and stage 1b (tempered EM, one token set,
opponents as unlabelled players under the tri-diagonal matchmaking prior). Spec sections 5.1-5.2 of
docs/superpowers/specs/2026-11-08-class-tokens-design.md; CLI in scripts/train_tokens.py.

Policy access goes through `logp_fn(batch, x_rows) -> (b,)` log p(played move) with x_rows (b, D) torch
rows (grad flows to them); `batch` is a featcache.iter_batches dict (possibly row-indexed). `humansl_logp_fn`
wraps tokens.logp_played; tests inject a toy policy. If logp_fn has a `prepare(batch)` attribute it is called
once per streamed batch before any row expansion (the HumanSL wrapper adds the legal-move mask there).

Objective, in per-position units (the loss of a step is reduced by **sum** and the penalty multiplied by the
step's position count, so lam_s/lam_d are per-move nats whatever the batch and data size; AMP needs the sum,
see tokens.py):
  mean_pos[-log p(m | x_tok)] + lam_s sum_c |x_{c+1} - 2x_c + x_{c-1}|^2 + lam_d sum_c |x_c - xhat_c|^2
  (+ disc_weight * query CE on a disc step).
xhat = per-dimension least-squares cubic in c of the current tokens, recomputed (detached) at each epoch start.
1a has two token sets, x (own moves) and y (opponent moves of a class-c player), each penalised; 1b has x only.

Tempering: sums over a game at an effective ply step s (lcm of the cache step and the ply step used) are
scaled by s to step-1 equivalents before t is applied, so t keeps its step-1 meaning (spec 5.2).

1b round: E-step (no grad) per opponent position of a labelled game of own class c, log p under x_{c-1}, x_c,
x_{c+1} summed per game into L (G,10) (-inf off the support); q = tokenhead.posterior_opp with the current
pi and t; then tokenhead.fit_rho_kappa (it reads only the support columns); then `epochs` M-step epochs of
  own -log p(x_c) + sum_o q_g(o) (-log p(opp | x_o)) + penalties.
After the last M-step a final E-step refits rho, kappa (and the profile) at the final tokens.

Held-out players never enter a gradient: training streams, the disc buffer and the E-step read training
players only; held-out players are scored under no_grad (per-epoch own log-lik per move, and at the end
per-game class sums at `query_step` for the query generative log-loss).
A training game whose game_key also belongs to a held-out player is dropped from every training path (guard;
the data have none).

Non-finite values: a no-grad logp (held-out scoring, E-step, opponent sums) that is not finite raises
FloatingPointError with the rows' player/game/ply; a grad step whose loss or gradient is not finite is skipped,
and the run aborts once skipped steps exceed max_skip_frac of all steps (after skip_check_after steps); a
non-finite disc term is dropped for that step and the NLL gradient kept (counts 'skipped', 'disc_dropped').
Host RAM: with disc_weight > 0 the disc buffer holds disc_positions positions per training player (~8.7 KB each:
about 1.1 GB for 8,000 players at 16)."""
import collections
import dataclasses
import itertools
import json
import math
import os
import time
import zlib

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import tokenhead
from .featcache import iter_batches

K = 10
_HAT = None


@dataclasses.dataclass
class Config:
    lam_s: float
    lam_d: float
    disc_weight: float = 0.0
    disc_every: int = 20
    disc_positions: int = 16
    t: float = 0.1
    rounds: int = 3
    epochs: int = 2              # 1a: epochs; 1b: M-step epochs per EM round (0: E-step / rho fit only)
    lr: float = 1e-3
    batch: int = 256             # positions per step; also the row chunk per grad call
    seed: int = 0
    ply_step: int = 3
    # beyond the brief's fields
    disc_players: int = 8
    rho0: float = 0.1            # 1b initial rho (both bands); kappa starts at kappa0
    kappa0: float = 0.0
    q_min: float = 0.0           # 1b M-step: skip opponent rows with q below this (0: all 3 support rows)
    query_games: int = 10
    query_step: int = 1
    eval_rows: int = 2048        # rows per no-grad logp_fn call
    amp_scale: float = 1024.0
    device: str = 'cpu'
    max_steps: int | None = None  # training steps per epoch (smoke runs)
    log_every: int = 200
    max_skip_frac: float = 0.01  # abort when skipped / steps passes this (after skip_check_after steps)
    skip_check_after: int = 100


@dataclasses.dataclass
class Result:
    x: np.ndarray
    y: np.ndarray | None
    rho_kyu: float
    rho_dan: float
    kappa: float
    t: float
    rho_profile: dict
    history: list
    heldout_own_ll: float
    query_logloss: float
    heldout_sums: pd.DataFrame
    counts: dict
    cfg: Config
    stage: str


# ---------------------------------------------------------------- numpy helpers

def cubic_hat(x):
    """Per-column least-squares cubic over the 10 classes (rows): the ordinal-smooth fit xhat of (10, D)."""
    global _HAT
    if _HAT is None:
        B = np.vander(np.arange(K, dtype=float) - 4.5, 4)
        _HAT = B @ np.linalg.pinv(B)
    return _HAT @ np.asarray(x, float)


def split_heldout(games, frac):
    """Held-out player ids: per class, the round(frac * n_c) labelled players with the smallest crc32 of their
    id (deterministic, order-free, class-balanced)."""
    g = games[games['y'] >= 0][['player_id', 'y']].copy()
    g['player_id'] = g['player_id'].astype(str)
    p = g.groupby('player_id')['y'].first().reset_index()
    p['h'] = [zlib.crc32(s.encode()) for s in p['player_id']]
    out = set()
    for _, grp in p.groupby('y'):
        out |= set(grp.sort_values(['h', 'player_id'])['player_id'].head(int(round(frac * len(grp)))))
    return out


def sums_frame(player_id, y, hd, own_black, own, opp, own_n, opp_n, step, game_key=None):
    """Per-game class sums: own_sum_tok<c>, opp_sum_tok<c> (raw sums at effective ply step `step`)."""
    d = {'game_key': game_key if game_key is not None else np.arange(len(y)),
         'player_id': np.asarray(player_id, object), 'y': np.asarray(y, int), 'hd': np.asarray(hd, int),
         'own_black': np.asarray(own_black, bool), 'own_n': np.asarray(own_n, int),
         'opp_n': np.asarray(opp_n, int), 'step': np.broadcast_to(np.asarray(step, int), (len(y),))}
    own, opp = np.asarray(own, float), np.asarray(opp, float)
    for c in range(K):
        d[f'own_sum_tok{c}'] = own[:, c]
    for c in range(K):
        d[f'opp_sum_tok{c}'] = opp[:, c]
    return pd.DataFrame(d)


def _queries(sums, query_games):
    """Row-index arrays: each player's games in order, consecutive chunks of query_games (a short remainder
    is dropped unless it is the player's only chunk)."""
    out = []
    for _, ix in sums.groupby('player_id', sort=True).indices.items():
        ix = np.sort(ix)
        chunks = [ix[s:s + query_games] for s in range(0, len(ix), query_games)]
        out += [ch for ch in chunks if len(ch) == query_games] or chunks[:1]
    return out


def query_scores(sums, stage, t, rho_kyu=None, rho_dan=None, kappa=None, query_games=10):
    """(Q,10) tempered generative log-scores t * S_q(c) and the (Q,) true classes. S_q(c) = sum over the query's
    games of own(c) + (1a) opp(c) | (1b) tempered_opp(opp, pi, t)(c), sums scaled to step 1."""
    cols = lambda s: sums[[f'{s}_sum_tok{c}' for c in range(K)]].to_numpy(float)   # noqa: E731
    scale = sums['step'].to_numpy(float)[:, None]
    own, opp = cols('own') * scale, cols('opp') * scale
    if stage == '1a':
        per = own + opp
    elif stage == '1b':
        pi = tokenhead.pi_rows(rho_kyu, rho_dan, kappa, sums['hd'].to_numpy(), sums['own_black'].to_numpy())
        per = own + tokenhead.tempered_opp(opp, pi, t)
    else:
        raise ValueError(f"stage must be '1a' or '1b', got {stage!r}")
    qs = _queries(sums, query_games)
    S = np.stack([per[ix].sum(0) for ix in qs]) * t
    y = np.array([sums['y'].to_numpy()[ix[0]] for ix in qs])
    return S, y


def query_logloss(sums, stage, t, rho_kyu=None, rho_dan=None, kappa=None, query_games=10):
    """Mean over queries of -log softmax_c(t S_q(c))[true class] (uniform class prior)."""
    S, y = query_scores(sums, stage, t, rho_kyu, rho_dan, kappa, query_games)
    return float(-(S[np.arange(len(y)), y] - logsumexp(S, axis=1)).mean())


GRID_KEYS = {f.name: f.type for f in dataclasses.fields(Config)}


def parse_grid(spec):
    """'lam_s=0,0.1;lam_d=0.01;t=0.05,0.1' -> {'lam_s': [0.0, 0.1], ...} (keys: Config fields)."""
    out = {}
    for part in filter(None, (p.strip() for p in (spec or '').split(';'))):
        k, _, v = part.partition('=')
        k = k.strip()
        if k not in GRID_KEYS or k == 'device':
            raise ValueError(f'unknown grid key {k!r}')
        cast = int if GRID_KEYS[k] in (int, 'int') else float
        out[k] = [cast(s) for s in v.split(',') if s.strip()]
        if not out[k]:
            raise ValueError(f'grid key {k!r} has no values')
    return out


def select_grid(runs, lam_keys=('lam_s', 'lam_d')):
    """runs: dicts params, own_ll (held-out own log-lik per move), qll {t: held-out query log-loss}. The lambda
    pair with the best own_ll (max within its group) wins; then, among that pair's runs and their scored t's,
    the lowest query log-loss. Returns (run index, t)."""
    key = lambda r: tuple(r['params'].get(k) for k in lam_keys)      # noqa: E731
    fin = lambda v, bad: v if v is not None and np.isfinite(v) else bad   # noqa: E731  (nan: never chosen)
    best = {}
    for r in runs:
        best[key(r)] = max(best.get(key(r), -np.inf), fin(r['own_ll'], -np.inf))
    lam = max(best, key=lambda k: best[k])
    cand = [(fin(v, np.inf), i, t) for i, r in enumerate(runs) if key(r) == lam for t, v in r['qll'].items()]
    v, i, t = min(cand, key=lambda z: (z[0], z[1]))
    return i, t


# ---------------------------------------------------------------- data plumbing

def _take(batch, idx):
    return {k: v[idx] for k, v in batch.items()}


def _stack(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


class _Cache:
    def __init__(self, path, ply_step):
        self.path = path
        self.games = pd.read_parquet(os.path.join(path, 'games.parquet'))
        self.pid = self.games['player_id'].astype(str).to_numpy(object)
        with open(os.path.join(path, 'manifest.json')) as f:
            self.step = int(json.load(f)['step'])
        self.eff = self.eff_step(ply_step)

    def eff_step(self, ply_step):
        return int(np.lcm(self.step, ply_step))


def _nograd_logp(torch, fn, table, eval_rows, batch, pos, tok, check=True, counts=None):
    """No-grad logp of rows (pos, tok): position pos of `batch` under token row table[tok]; chunks of eval_rows.
    A non-finite value raises FloatingPointError carrying the rows' player/game/ply (check=False: returned)."""
    out = np.empty(len(pos), np.float64)
    with torch.no_grad():
        for s in range(0, len(pos), eval_rows):
            sl = slice(s, s + eval_rows)
            sub = _take(batch, pos[sl])
            if counts is not None:
                counts['rows_nograd'] += len(sub['move'])
            idx = torch.as_tensor(tok[sl], dtype=torch.long, device=table.device)
            out[sl] = fn(sub, table[idx]).float().cpu().numpy()
    if check and not np.isfinite(out).all():
        bad = np.flatnonzero(~np.isfinite(out))[:5]
        raise FloatingPointError(
            f'non-finite logp (no grad) at {len(np.flatnonzero(~np.isfinite(out)))} of {len(out)} rows; first: '
            + ', '.join(f"player {batch['player_id'][pos[i]]} game {batch['game'][pos[i]]} ply "
                        f"{batch['ply'][pos[i]]} token {tok[i]} logp {out[i]}" for i in bad))
    return out


def humansl_logp_fn(model, amp=True, chunk=1024):
    """logp_fn over the real net: tokens.logp_played with the legal mask computed once per streamed batch."""
    from . import humansl, tokens

    def fn(batch, x_rows):
        return tokens.logp_played(model, batch['bin'], batch['glob'], x_rows, batch['move'], amp=amp,
                                  legal=batch.get('legal'), chunk=chunk)

    def prepare(batch):
        if 'legal' not in batch:
            batch['legal'] = humansl.legal_mask(batch['bin'])
    fn.prepare = prepare
    return fn


# ---------------------------------------------------------------- trainer

class _Trainer:
    def __init__(self, logp_fn, cache_dirs, init, stage, cfg, heldout, log):
        import torch
        if stage not in ('1a', '1b'):
            raise ValueError(f"stage must be '1a' or '1b', got {stage!r}")
        self.torch, self.fn, self.cfg, self.stage, self.log = torch, logp_fn, cfg, stage, log
        self.prep = getattr(logp_fn, 'prepare', None)
        self.heldout = {str(p) for p in heldout}
        self.caches = [_Cache(d, cfg.ply_step) for d in cache_dirs]
        self.train = [set(c.pid) - self.heldout for c in self.caches]
        self.held = [set(c.pid) & self.heldout for c in self.caches]
        if not any(self.train):
            raise ValueError('no training players')
        self.drop = self._leak_guard()
        init = np.asarray(init, np.float32)
        if init.ndim != 2 or init.shape[0] != K:
            raise ValueError(f'init must be (10, D), got {init.shape}')
        self.n_sets = 2 if stage == '1a' else 1
        torch.manual_seed(cfg.seed)
        self.P = torch.tensor(np.concatenate([init] * self.n_sets), device=cfg.device, requires_grad=True)
        self.opt = torch.optim.Adam([self.P], lr=cfg.lr)
        self.rng = np.random.default_rng(cfg.seed)
        self.rho_kyu = self.rho_dan = float(cfg.rho0)
        self.kappa = float(cfg.kappa0)
        self.profile = {}
        self.q3 = None
        self.hist = []
        self.counts = collections.Counter()
        self.step = 0
        self.n_pass = 0
        self.buf = collections.defaultdict(lambda: collections.deque(maxlen=cfg.disc_positions))

    # ---- logp plumbing
    def _rows(self, batch, pos, tok, grad):
        sub = _take(batch, pos)
        self.counts['rows_grad' if grad else 'rows_nograd'] += len(pos)
        idx = self.torch.as_tensor(tok, dtype=self.torch.long, device=self.P.device)
        return sub, self.P[idx] if grad else self.P.detach()[idx]

    def _logp_nograd(self, batch, pos, tok, check=True):
        """No-grad logp of rows (pos, tok); raises FloatingPointError on a non-finite value (check=False:
        return it, the caller decides)."""
        return _nograd_logp(self.torch, self.fn, self.P.detach(), self.cfg.eval_rows, batch, pos, tok, check,
                            self.counts)

    def _backward_rows(self, batch, pos, tok, coef):
        """Accumulate d/dP of sum_rows coef * logp(row) (coef = -weight for an NLL); False if not finite."""
        from .tokens import scaled_backward
        ok, tot = True, 0.0
        for s in range(0, len(pos), self.cfg.batch):
            sl = slice(s, s + self.cfg.batch)
            sub, xr = self._rows(batch, pos[sl], tok[sl], True)
            lp = self.fn(sub, xr).float()
            c = self.torch.as_tensor(coef[sl], dtype=self.torch.float32, device=lp.device)
            loss = (c * lp).sum()
            if not bool(self.torch.isfinite(loss.detach())):        # a non-finite logp can have a finite grad
                ok = False
                continue
            ok &= bool(scaled_backward(loss, self.P, self.cfg.amp_scale))
            tot += float(loss.detach())
        return ok, tot

    def _leak_guard(self):
        """Per cache, games dropped from every training path: a game_key that also belongs to a held-out player
        (in any cache) — the same game seen from both sides would put held-out moves into the opponent channel.
        The data have no such games (task-4 report, fix round 1); this guard keeps it true for any cache."""
        held_keys = set()
        for c in self.caches:
            held_keys |= set(c.games['game_key'].astype(str)[np.isin(c.pid, list(self.heldout))])
        drop = []
        for c in self.caches:
            d = c.games['game_key'].astype(str).isin(held_keys).to_numpy() & ~np.isin(c.pid, list(self.heldout))
            if d.any():
                self.log(f'{c.path}: {int(d.sum())} training game(s) share a game_key with a held-out player: dropped')
            drop.append(d)
        return drop

    def _stream(self, ci, players, side=None, shuffle=False, ply_step=None, train=False):
        self.n_pass += 1
        seed = None
        if shuffle:
            seed = int(self.cfg.seed) * 1_000_003 + self.n_pass * 7919 + ci
        if not players:
            return
        for b in iter_batches(self.caches[ci].path, self.cfg.batch, side=side, players=players,
                              shuffle_seed=seed, ply_step=ply_step or self.cfg.ply_step):
            keep = b['y'] >= 0
            if train:
                keep &= ~self.drop[ci][b['game']]
            if not keep.all():
                b = _take(b, np.flatnonzero(keep))
            if len(b['move']) == 0:
                continue
            b['player_id'] = b['player_id'].astype(str)
            if self.prep is not None:
                self.prep(b)
            yield b

    # ---- penalties
    def _hats(self):
        P = self.P.detach().cpu().numpy()
        return [self.torch.as_tensor(cubic_hat(P[s * K:(s + 1) * K]), dtype=self.torch.float32, device=self.P.device)
                for s in range(self.n_sets)]

    def _penalty(self, hats):
        cfg, tot = self.cfg, 0.0
        for s in range(self.n_sets):
            x = self.P[s * K:(s + 1) * K]
            d2 = x[2:] - 2 * x[1:-1] + x[:-2]
            tot = tot + cfg.lam_s * (d2 ** 2).sum() + cfg.lam_d * ((x - hats[s]) ** 2).sum()
        return tot

    # ---- training rows of a batch
    def _train_rows(self, b, ci):
        c = b['y'].astype(np.int64)
        own = b['own']
        pos_o = np.flatnonzero(own)
        pos_p = np.flatnonzero(~own)
        if self.stage == '1a':
            pos = np.concatenate([pos_o, pos_p])
            tok = np.concatenate([c[pos_o], K + c[pos_p]])
            w = np.ones(len(pos))
        else:
            q3 = self.q3[ci][b['game'][pos_p]]                         # (n_opp, 3) over c-1, c, c+1
            o = c[pos_p][:, None] + np.arange(-1, 2)[None, :]
            m = (q3 > self.cfg.q_min) & (o >= 0) & (o < K)
            r, j = np.nonzero(m)
            pos = np.concatenate([pos_o, pos_p[r]])
            tok = np.concatenate([c[pos_o], o[r, j]])
            w = np.concatenate([np.ones(len(pos_o)), q3[r, j]])
        return pos, tok, w

    def _disc_step(self, n_b):
        """Returns (ok, ce); ok False: the disc gradient was not finite (the caller drops the disc term only).
        Two-pass exact gradient of disc_weight * n_b * mean_q CE(softmax_c(t S_q)) with memory bounded by the
        row chunk: pass 1 (no grad) gives S and dCE/dS, pass 2 backpropagates sum_rows G[q, c] logp(row)."""
        cfg = self.cfg
        elig = [p for p, dq in self.buf.items() if len(dq) == cfg.disc_positions]
        if len(elig) < 2:
            return True, None
        pick = self.rng.choice(len(elig), min(cfg.disc_players, len(elig)), replace=False)
        rows, labels = [], []
        for i in pick:
            rows += list(self.buf[elig[i]])
            labels.append(int(rows[-1]['y'][0]))
        base = _stack(rows)
        base['is_disc'] = np.ones(len(base['move']), bool)      # marker only (lets tests target the disc rows)
        nq, n = len(pick), cfg.disc_positions
        pos = np.repeat(np.arange(nq * n), K)
        tok = np.tile(np.arange(K), nq * n)
        qid = np.repeat(np.arange(nq), n * K)
        lp = self._logp_nograd(base, pos, tok, check=False)
        if not np.isfinite(lp).all():
            return False, None
        S = np.zeros((nq, K))
        np.add.at(S, (qid, tok), lp)
        Z = cfg.t * S
        lz = logsumexp(Z, axis=1, keepdims=True)
        y = np.array(labels)
        ce = float(-(Z[np.arange(nq), y] - lz[:, 0]).mean())
        G = cfg.t * (np.exp(Z - lz) - np.eye(K)[y]) / nq * cfg.disc_weight * n_b
        ok, _ = self._backward_rows(base, pos, tok, G[qid, tok])
        return ok, ce

    def _buffer(self, b):
        own = np.flatnonzero(b['own'])
        for i in own:
            self.buf[b['player_id'][i]].append({k: v[i:i + 1].copy() for k, v in b.items()})   # copy: no batch kept alive

    def _epoch(self, tag):
        cfg, torch = self.cfg, self.torch
        hats = self._hats()
        t0, nll, npos, pen_sum, ce, skipped, steps = time.time(), 0.0, 0, 0.0, [], 0, 0
        order = self.rng.permutation(len(self.caches))
        for ci in order:
            if cfg.max_steps is not None and steps >= cfg.max_steps:
                break
            for b in self._stream(ci, self.train[ci], shuffle=True, train=True):
                if cfg.max_steps is not None and steps >= cfg.max_steps:
                    break
                pos, tok, w = self._train_rows(b, ci)
                n_b = len(b['move'])
                self.opt.zero_grad(set_to_none=True)
                ok, tot = self._backward_rows(b, pos, tok, -w)
                if cfg.disc_weight > 0:
                    self._buffer(b)
                    if ok and self.step % cfg.disc_every == 0:
                        g_nll = None if self.P.grad is None else self.P.grad.clone()
                        ok_d, c_e = self._disc_step(n_b)
                        if not ok_d:                                 # drop the disc term, keep the NLL gradient
                            self.P.grad = g_nll
                            self.counts['disc_dropped'] += 1
                        elif c_e is not None:
                            ce.append(c_e)
                pen = self._penalty(hats)
                if cfg.lam_s or cfg.lam_d:
                    (g,) = torch.autograd.grad(pen * n_b, [self.P])
                    self.P.grad = g if self.P.grad is None else self.P.grad + g
                if ok:
                    self.opt.step()
                else:
                    skipped += 1
                    self.counts['skipped'] += 1
                nll += tot
                npos += n_b
                pen_sum += float(pen.detach()) if hasattr(pen, 'detach') else float(pen)
                steps += 1
                self.step += 1
                if cfg.log_every and steps % cfg.log_every == 0:
                    self.log(f'{tag} step {steps}: nll/pos {nll / max(npos, 1):.4f} skipped {skipped} '
                             f"(run {self.counts['skipped']}/{self.step}), disc dropped {self.counts['disc_dropped']}")
                if self.step >= cfg.skip_check_after and self.counts['skipped'] > cfg.max_skip_frac * self.step:
                    raise RuntimeError(f"{tag}: {self.counts['skipped']} of {self.step} steps skipped (non-finite "
                                       f'gradient), above max_skip_frac={cfg.max_skip_frac}: aborting')
        h = dict(kind='epoch', tag=tag, train_nll=nll / max(npos, 1), pen=pen_sum / max(steps, 1),
                 disc_ce=float(np.mean(ce)) if ce else None, steps=steps, skipped=skipped, positions=npos,
                 heldout_own_ll=self._heldout_own(), seconds=time.time() - t0)
        self.hist.append(h)
        self.log(f"{tag}: train nll/pos {h['train_nll']:.4f} pen {h['pen']:.4g} disc {h['disc_ce']} "
                 f"held-out own ll/move {h['heldout_own_ll']:.4f} skipped {skipped} ({h['seconds']:.0f}s)")

    def _heldout_own(self):
        tot, n = 0.0, 0
        for ci in range(len(self.caches)):
            for b in self._stream(ci, self.held[ci], side='own'):
                pos = np.arange(len(b['move']))
                tot += self._logp_nograd(b, pos, b['y'].astype(np.int64)).sum()
                n += len(pos)
        return tot / n if n else float('nan')

    # ---- 1b E-step
    def _estep(self, tag):
        cfg = self.cfg
        t0 = time.time()
        Ls, cs, hds, blks, masks = [], [], [], [], []
        for ci, cache in enumerate(self.caches):
            G = len(cache.games)
            L = np.zeros((G, K))
            for b in self._stream(ci, self.train[ci], side='opp', train=True):
                c = b['y'].astype(np.int64)
                o = c[:, None] + np.arange(-1, 2)[None, :]
                r, j = np.nonzero((o >= 0) & (o < K))
                lp = self._logp_nograd(b, r, o[r, j])
                np.add.at(L, (b['game'][r], o[r, j]), lp)
            y = cache.games['y'].to_numpy().astype(int)
            ok = (y >= 0) & np.isin(cache.pid, list(self.train[ci])) & cache.games['ok'].to_numpy(bool) & ~self.drop[ci]
            cl = np.clip(y, 0, K - 1)
            supp = np.abs(np.arange(K)[None, :] - cl[:, None]) <= 1
            L = np.where(supp, L * cache.eff, -np.inf)                 # step-1 equivalent sums
            Ls.append(L)
            cs.append(cl)
            hds.append(cache.games['hd'].to_numpy().astype(int))
            blks.append((cache.games['own_color'] == 'B').to_numpy())
            masks.append(ok)
        L, c, hd, blk, m = (np.concatenate(a) for a in (Ls, cs, hds, blks, masks))
        on = np.abs(np.arange(K)[None, :] - c[:, None]) <= 1
        bad = m & ~np.isfinite(np.where(on, L, 0.0)).all(1)
        if bad.any():
            raise FloatingPointError(f'{tag}: non-finite opponent sums on the support for {int(bad.sum())} games '
                                     f'(first rows {np.flatnonzero(bad)[:5].tolist()})')
        pi = tokenhead.pi_rows(self.rho_kyu, self.rho_dan, self.kappa, hd, blk)
        q = tokenhead.posterior_opp(L, c, pi, cfg.t)                # E-step with the current pi
        fit = tokenhead.fit_rho_kappa(L[m], c[m], hd[m], blk[m], cfg.t)
        self.rho_kyu, self.rho_dan, self.kappa = fit['rho_kyu'], fit['rho_dan'], fit['kappa']
        self.profile = fit['profile']
        q3, s = [], 0
        for Lc in Ls:
            G = len(Lc)
            qq = np.pad(q[s:s + G], ((0, 0), (1, 1)))                  # columns -1..10
            cc = c[s:s + G]
            q3.append(np.stack([qq[np.arange(G), cc + j] for j in range(3)], 1))
            s += G
        self.q3 = q3
        h = dict(kind='estep', tag=tag, rho_kyu=self.rho_kyu, rho_dan=self.rho_dan, kappa=self.kappa,
                 loglik=fit['loglik'], n_games=int(m.sum()), seconds=time.time() - t0,
                 q_diag_mean=float(np.concatenate([x[:, 1] for x in q3])[m].mean()) if m.any() else None)
        self.hist.append(h)
        self.log(f"{tag}: rho_kyu {self.rho_kyu:.3f} rho_dan {self.rho_dan:.3f} kappa {self.kappa:+.2f} "
                 f"loglik {fit['loglik']:.1f} over {h['n_games']} games, mean q(o=c) {h['q_diag_mean']}")

    # ---- held-out class sums
    def heldout_sums(self):
        cfg = self.cfg
        parts = []
        own_set, opp_set = 0, (1 if self.stage == '1a' else 0)
        for ci, cache in enumerate(self.caches):
            if not self.held[ci]:
                continue
            G = len(cache.games)
            own, opp = np.zeros((G, K)), np.zeros((G, K))
            own_n, opp_n = np.zeros(G, int), np.zeros(G, int)
            for b in self._stream(ci, self.held[ci], ply_step=cfg.query_step):
                n = len(b['move'])
                pos = np.repeat(np.arange(n), K)
                cls = np.tile(np.arange(K), n)
                is_own = b['own'][pos]
                lp = self._logp_nograd(b, pos, np.where(is_own, own_set, opp_set) * K + cls)
                g = b['game'][pos]
                np.add.at(own, (g[is_own], cls[is_own]), lp[is_own])
                np.add.at(opp, (g[~is_own], cls[~is_own]), lp[~is_own])
                np.add.at(own_n, b['game'][b['own']], 1)
                np.add.at(opp_n, b['game'][~b['own']], 1)
            gm = cache.games
            sel = np.isin(cache.pid, list(self.held[ci])) & (gm['y'].to_numpy() >= 0) & gm['ok'].to_numpy(bool)
            parts.append(sums_frame(cache.pid[sel], gm['y'].to_numpy()[sel], gm['hd'].to_numpy()[sel],
                                    (gm['own_color'] == 'B').to_numpy()[sel], own[sel], opp[sel], own_n[sel],
                                    opp_n[sel], cache.eff_step(cfg.query_step),
                                    game_key=gm['game_key'].to_numpy()[sel]))
        if not parts:
            return sums_frame([], [], [], [], np.zeros((0, K)), np.zeros((0, K)), [], [], 1)
        return pd.concat(parts, ignore_index=True)

    def run(self):
        cfg = self.cfg
        self.hist.append(dict(kind='init', heldout_own_ll_init=self._heldout_own()))
        if self.stage == '1a':
            for e in range(cfg.epochs):
                self._epoch(f'1a epoch {e + 1}/{cfg.epochs}')
        else:
            if cfg.rounds < 1:
                raise ValueError('1b needs rounds >= 1')
            for r in range(cfg.rounds):
                self._estep(f'1b round {r + 1}/{cfg.rounds} E-step')
                for e in range(cfg.epochs):
                    self._epoch(f'1b round {r + 1}/{cfg.rounds} M-step epoch {e + 1}/{cfg.epochs}')
            if cfg.epochs > 0:
                self._estep('1b final E-step')
        sums = self.heldout_sums()
        own_true = sums[[f'own_sum_tok{c}' for c in range(K)]].to_numpy()[np.arange(len(sums)), sums['y'].to_numpy()] \
            if len(sums) else np.zeros(0)
        own_ll = float(own_true.sum() / max(sums['own_n'].sum(), 1)) if len(sums) else float('nan')
        if len(sums):
            qll = query_logloss(sums, self.stage, cfg.t, self.rho_kyu, self.rho_dan, self.kappa, cfg.query_games)
        else:
            qll = float('nan')
        self.log(f'{self.stage} done: held-out own ll/move {own_ll:.4f}, query log-loss (t={cfg.t}) {qll:.4f}; '
                 f'rows grad {self.counts["rows_grad"]} no-grad {self.counts["rows_nograd"]}')
        P = self.P.detach().cpu().numpy()
        nan = float('nan')
        is1b = self.stage == '1b'
        return Result(x=P[:K].copy(), y=P[K:].copy() if not is1b else None,
                      rho_kyu=self.rho_kyu if is1b else nan, rho_dan=self.rho_dan if is1b else nan,
                      kappa=self.kappa if is1b else nan, t=float(cfg.t), rho_profile=self.profile,
                      history=self.hist, heldout_own_ll=own_ll, query_logloss=qll, heldout_sums=sums,
                      counts=dict(self.counts), cfg=cfg, stage=self.stage)


def fit(logp_fn, cache_dirs, init, stage, cfg, heldout_players, log=print):
    """Train class tokens (module docstring). Returns a Result."""
    return _Trainer(logp_fn, list(cache_dirs), init, stage, cfg, heldout_players, log).run()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def save(res, out, extra=None):
    """out/tokens.npz (x, y if 1a, rho_kyu, rho_dan, kappa, t, rho_profile_{rho,kyu,dan}, history as JSON) and
    out/config.json (cfg, stage, held-out metrics, counts, extra)."""
    os.makedirs(out, exist_ok=True)
    arrays = dict(x=res.x, rho_kyu=res.rho_kyu, rho_dan=res.rho_dan, kappa=res.kappa, t=res.t,
                  history=np.array(json.dumps(_jsonable(res.history))), stage=np.array(res.stage))
    if res.y is not None:
        arrays['y'] = res.y
    for k in ('rho', 'kyu', 'dan'):
        arrays[f'rho_profile_{k}'] = np.asarray(res.rho_profile.get(k, []), float)
    tmp = os.path.join(out, 'tokens.npz.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, os.path.join(out, 'tokens.npz'))
    meta = dict(stage=res.stage, cfg=dataclasses.asdict(res.cfg), heldout_own_ll=res.heldout_own_ll,
                query_logloss=res.query_logloss, counts=res.counts, extra=extra or {})
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(_jsonable(meta), f, indent=1)
    res.heldout_sums.to_parquet(os.path.join(out, 'heldout_sums.parquet'))


def run_grid(logp_fn, cache_dirs, init, stage, base, grid, heldout_players, out, log=print, extra=None):
    """One fit per grid point (grid: parse_grid dict over Config fields), each saved under out/grid/<i>/;
    out/grid.json lists every run. In 1a without the disc term t does not touch training, so every grid t is
    scored on each fit's held-out sums without a refit. select_grid picks the run and t; that fit is saved to
    out/ (tokens.npz, config.json, heldout_sums.parquet) with t set to the chosen value. Returns (Result, sel)."""
    grid = {k: list(v) for k, v in grid.items()}
    t_values = grid.pop('t', [base.t])
    disc_values = grid.get('disc_weight', [base.disc_weight])
    score_only_t = stage == '1a' and all(d == 0 for d in disc_values)
    if not score_only_t:
        grid['t'] = t_values
    keys = sorted(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))] or [{}]
    log(f'grid: {len(combos)} fit(s) over {keys}' + (f'; t scored without refit: {t_values}' if score_only_t else ''))
    runs, results = [], []
    for i, combo in enumerate(combos):
        cfg = dataclasses.replace(base, **combo)
        if score_only_t:
            cfg = dataclasses.replace(cfg, t=t_values[0])
        log(f'fit {i + 1}/{len(combos)}: {combo}')
        res = fit(logp_fn, cache_dirs, init, stage, cfg, heldout_players, log=log)
        if score_only_t and len(res.heldout_sums):
            qll = {t: query_logloss(res.heldout_sums, '1a', t, query_games=cfg.query_games) for t in t_values}
        else:
            qll = {cfg.t: res.query_logloss}
        params = {'lam_s': cfg.lam_s, 'lam_d': cfg.lam_d, 'disc_weight': cfg.disc_weight,
                  't': None if score_only_t else cfg.t, **combo}
        runs.append(dict(params=params, own_ll=res.heldout_own_ll, qll=qll, counts=res.counts,
                         rho_kyu=res.rho_kyu, rho_dan=res.rho_dan, kappa=res.kappa))
        save(res, os.path.join(out, 'grid', str(i)), extra=dict(params=params, qll=qll))
        results.append(res)
        log(f'fit {i + 1}: held-out own ll/move {res.heldout_own_ll:.4f}, query log-loss {qll}')
        with open(os.path.join(out, 'grid.json'), 'w') as f:
            json.dump(_jsonable(runs), f, indent=1)
    i, t = select_grid(runs)
    best = dataclasses.replace(results[i], t=float(t))
    sel = dict(run=i, t=t, params=runs[i]['params'], own_ll=runs[i]['own_ll'], qll=runs[i]['qll'][t])
    save(best, out, extra=dict(extra or {}, selection=sel, grid='grid.json'))
    log(f'selected run {i} t={t}: {sel}')
    return best, sel


# ---------------------------------------------------------------- scorer

def _score_fingerprint(cache_dir, tokens, y_tokens, name, shard_games):
    import hashlib
    with open(os.path.join(cache_dir, 'manifest.json')) as f:
        man = json.load(f)
    h = hashlib.sha256()
    for a in (tokens, y_tokens):
        h.update(b'-' if a is None else np.ascontiguousarray(a, np.float32).tobytes())
    return dict(tokens_sha256=h.hexdigest(), name=name, shard_games=int(shard_games),
                spec_sha256=man.get('spec_sha256'), n_positions=man.get('n_positions'), step=man.get('step'))


def _score_columns(name):
    return (['game_key', 'own_n', 'opp_n'] + [f'own_sum_{name}{c}' for c in range(K)]
            + [f'opp_sum_{name}{c}' for c in range(K)])


def _write_atomic(df, path):
    tmp = path + '.tmp'
    df.to_parquet(tmp)
    os.replace(tmp, path)


def score(logp_fn, cache_dir, tokens, out, name='tok', y_tokens=None, shard_games=2000, batch=256,
          eval_rows=2560, device='cpu', log=print):
    """Per-game sums of log p(played move) under each of the 10 class tokens, for every position of a step-1
    feature cache (every ply, no skipped position). Writes out/part-NNNNN.parquet (games [N*shard_games,
    (N+1)*shard_games) of games.parquet, atomic temp + rename; committed parts are skipped on a rerun) and
    consolidates them into out/sums.parquet with columns game_key, own_n, opp_n, own_sum_<name><c>,
    opp_sum_<name><c> (c = 0..9; what m1.query_curves reads). Games with ok == False are left out; a game with
    no moves on a side has n = 0 and sums 0. tokens (10, D) score both sides; with y_tokens (stage 1a) the
    opponent columns hold the y-token sums. A parts directory written for other tokens/cache/shard_games raises.
    A non-finite logp raises FloatingPointError (see _nograd_logp)."""
    import torch
    tokens = np.asarray(tokens, np.float32)
    if tokens.ndim != 2 or tokens.shape[0] != K:
        raise ValueError(f'tokens must be (10, D), got {tokens.shape}')
    if y_tokens is not None:
        y_tokens = np.asarray(y_tokens, np.float32)
        if y_tokens.shape != tokens.shape:
            raise ValueError(f'y_tokens must be {tokens.shape}, got {y_tokens.shape}')
    if shard_games < 1:
        raise ValueError('shard_games must be >= 1')
    fp = _score_fingerprint(cache_dir, tokens, y_tokens, name, shard_games)
    if fp['step'] != 1:
        raise ValueError(f"score needs a step-1 cache (every ply), got step {fp['step']}")
    os.makedirs(out, exist_ok=True)
    fp_path = os.path.join(out, 'score_meta.json')
    if os.path.exists(fp_path):
        with open(fp_path) as f:
            if json.load(f) != fp:
                raise ValueError(f'{out} holds parts for other tokens/cache/shard_games: use a fresh directory')
    else:
        with open(fp_path + '.tmp', 'w') as f:
            json.dump(fp, f)
        os.replace(fp_path + '.tmp', fp_path)
    games = pd.read_parquet(os.path.join(cache_dir, 'games.parquet'))
    G = len(games)
    n_parts = -(-G // shard_games)
    part_path = lambda k: os.path.join(out, f'part-{k:05d}.parquet')      # noqa: E731
    todo = [k for k in range(n_parts) if not os.path.exists(part_path(k))]
    cols = _score_columns(name)
    ok_all = games['ok'].to_numpy(bool)
    keys = games['game_key'].to_numpy()
    own_t = torch.as_tensor(tokens, device=device)
    opp_t = own_t if y_tokens is None else torch.as_tensor(y_tokens, device=device)
    table = torch.cat([own_t, opp_t])                         # rows 0-9 own side, 10-19 opponent side
    prep = getattr(logp_fn, 'prepare', None)
    acc = {}

    def frame(k):
        lo, hi = k * shard_games, min((k + 1) * shard_games, G)
        a = acc.pop(k, None)
        if a is None:
            a = dict(own=np.zeros((hi - lo, K)), opp=np.zeros((hi - lo, K)),
                     own_n=np.zeros(hi - lo, np.int64), opp_n=np.zeros(hi - lo, np.int64))
        sel = ok_all[lo:hi]
        d = {'game_key': keys[lo:hi][sel], 'own_n': a['own_n'][sel], 'opp_n': a['opp_n'][sel]}
        for c in range(K):
            d[f'own_sum_{name}{c}'] = a['own'][sel, c]
        for c in range(K):
            d[f'opp_sum_{name}{c}'] = a['opp'][sel, c]
        return pd.DataFrame(d)[cols]

    def commit(k):
        _write_atomic(frame(k), part_path(k))
        log(f'score: part {k + 1}/{n_parts} written')

    pending = collections.deque(todo)
    t0, last = time.time(), -1
    if todo:
        for b in iter_batches(cache_dir, batch, ply_step=1, mix_shards=1):
            g = b['game']
            if len(g) and (int(g[0]) < last or (np.diff(g) < 0).any()):
                raise RuntimeError('score: cache positions are not in game order')
            last = int(g[-1])
            while pending and (pending[0] + 1) * shard_games <= int(g[0]):
                commit(pending.popleft())
            part = g // shard_games
            for k in np.unique(part):
                if os.path.exists(part_path(int(k))) or not pending.count(int(k)):
                    continue
                sel = np.flatnonzero((part == k) & ok_all[g])
                if not len(sel):
                    continue
                sub = _take(b, sel)
                sub['player_id'] = sub['player_id'].astype(str)
                if prep is not None:
                    prep(sub)
                n = len(sel)
                pos = np.repeat(np.arange(n), K)
                cls = np.tile(np.arange(K), n)
                is_own = sub['own'][pos]
                lp = _nograd_logp(torch, logp_fn, table, eval_rows, sub, pos, np.where(is_own, 0, K) + cls)
                lo = int(k) * shard_games
                a = acc.setdefault(int(k), dict(own=np.zeros((min(shard_games, G - lo), K)),
                                                opp=np.zeros((min(shard_games, G - lo), K)),
                                                own_n=np.zeros(min(shard_games, G - lo), np.int64),
                                                opp_n=np.zeros(min(shard_games, G - lo), np.int64)))
                gl = sub['game'][pos] - lo
                np.add.at(a['own'], (gl[is_own], cls[is_own]), lp[is_own])
                np.add.at(a['opp'], (gl[~is_own], cls[~is_own]), lp[~is_own])
                np.add.at(a['own_n'], sub['game'][sub['own']] - lo, 1)
                np.add.at(a['opp_n'], sub['game'][~sub['own']] - lo, 1)
        while pending:
            commit(pending.popleft())
        log(f'score: {len(todo)} part(s) in {time.time() - t0:.0f}s')
    parts = [pd.read_parquet(part_path(k)) for k in range(n_parts)]
    sums = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({c: [] for c in cols})
    _write_atomic(sums, os.path.join(out, 'sums.parquet'))
