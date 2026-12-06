"""Stage 2: player random effect (spec 5.3 of docs/superpowers/specs/2026-11-08-class-tokens-design.md).

Model: a player i of class c plays own moves from x_{c,i} = x_{tok(c)} + U s_i, U (D, k) with orthonormal columns,
s_i ~ N(0, I). tok(c) is the identity over 10 class tokens, or (E1-failed mode, `profile_token_map`) the nearest of
the 4 HumanSL profile encodings on the ladder. Opponents carry no persistent term (each appears in one game), so
only own moves enter stage 2.

Per-position gradients. Every quantity here comes from G_t = d log p(m_t | x_row) / d x_row (D,) per position:
the policy treats rows independently (HumanSL runs in eval mode, no batch statistics), so one backward of
sum_t log p_t w.r.t. a per-row leaf copy of x gives every G_t at once (`row_grads`, under AMP via
tokens.scaled_backward with a sum-reduced loss). From G_t:
  g_t = U^T G_t (k,)             the gradient in s;  H = sum_t g_t g_t^T the empirical Fisher in s;
  dL/dU = sum_t G_t s_i^T,  dL/dx_c = sum_{t: tok c} G_t      (exact chain rule, no autograd over U);
  w_c = F_c v_c = sum_{t: tok c} G_t (G_t^T v_c)              (F_c (D, D) is never formed).
Cost: one forward + one input backward per position (per token when scoring).

Training (`fit`), per epoch:
  (a) `s_steps` passes over the training players' own positions with U, x fixed; each pass accumulates per player
      g_i = sum_t g_t and H_i = sum_t g_t g_t^T at the current s_i (scaled by the effective ply step to step-1
      equivalents) and takes one Fisher-scoring (Gauss-Newton) MAP step for every player at once,
        maximise  sum_i [L_i(s_i) - |s_i|^2 / 2] - pen_mean sum_c |mean_{i in c} s_i|^2,
      with the class-mean coupling solved exactly per class (`map_update`, Woodbury over the class);
  (b) the M-step: one shuffled pass of Adam steps on U (and x unless freeze_x) with s fixed. At the end of it U
      is Fisher-orthogonalised against the rank direction of every token at once: v_c = x_{c+1} - x_{c-1}
      (one-sided at the ends), w_c = F_c v_c summed over the M-step's per-position gradients,
      U <- (I - W (W^T W)^+ W^T) U, then QR to orthonormal columns (`fisher_project`). Inside the pass every Adam
      step is followed by the same projection against the previous full-pass W (the init pass's at first), which
      keeps U on the constraint between M-steps. (A projection against one minibatch's W removes ~T noisy
      directions per step and destroyed the planted subspace in the toy test: 63-87 degrees vs < 20.)
  then held-out players are scored at s = 0 (one-step Laplace evidence, posterior-mean codes, linear probe of c).
After training: the tau2_hat check (any direction outside [0.3, 3] logs a WARNING and sets tau2_flag), and in the
E1-failed mode the posterior temperature t is chosen on the held-out players (`heldout_t`, `select_t`): the
profile tokens have no stage-1 t, and t must never be chosen on the kill-test.
U starts from the top-k principal directions of the class-centred per-player gradient sums at s = 0 (one extra
pass), Fisher-projected. Held-out players never enter (a) or (b): their gradients are only read for their own
evidence and codes.

Test-time score (`score`, per game and token): L0, g = sum_t g_t, H = sum_t g_t g_t^T at s = 0 and the 384-d
gradient sum (N2 features); per query these are summed over the games and read by tokenhead.laplace_score /
tokenhead.style_features:  log p(own | c) ~ L0 + g^T (H + I)^{-1} g / 2 - log det(H + I) / 2.
`newton` / `aghq_evidence` / `validate_player` check that one-step approximation against 5 Fisher-scoring Newton
steps (re-forward at the current s) and an adaptive Gauss-Hermite rule around the mode."""
import collections
import dataclasses
import json
import os
import time
import zlib

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import tokenhead
from .featcache import _save_npz_atomic, iter_batches
from .tokentrain import _Cache, _jsonable, _score_fingerprint, _take

K = 10
PLY_STEPS = (1, 3)
T_GRID = (0.05, 0.1, 0.2, 0.3)       # the stage-1 t grid of the runbook (train_tokens.py --grid "...;t=0.05,0.1,0.2,0.3")
T_RULE = 'heldout_query_logloss_grid'
QUERY_GAMES = 10
TAU2_RANGE = (0.3, 3.0)


@dataclasses.dataclass
class StyleConfig:
    epochs: int = 3
    s_steps: int = 5             # MAP passes per epoch (U, x fixed)
    s_steps_warm: int | None = None   # MAP passes after the first epoch (None: s_steps); codes are warm-started
    s_lr: float = 1.0            # Fisher-scoring step multiplier
    lr: float = 1e-3             # Adam on U (and x)
    batch: int = 128             # positions per streamed batch and per grad call (memory: the graph of every row is
                                 # kept until the input backward, ~140 MB/row on CPU fp32 (smoke), about half under AMP)
    pen_mean: float = 1e6        # population penalty on the class means of s (summed-log-lik units)
    freeze_x: bool = False
    lam_x: float = 0.0           # ridge of x towards its init, per position (as tokentrain's lam_d)
    ply_step: int = 3
    seed: int = 0
    amp_scale: float = 1024.0
    device: str = 'cpu'
    max_steps: int | None = None  # batches per pass (smoke runs)
    log_every: int = 200
    max_skip_frac: float = 0.01
    skip_check_after: int = 100
    probe_folds: int = 5
    token_of_class: tuple | None = None   # (10,) token row per class; None: identity over 10 tokens

    def __post_init__(self):
        if self.ply_step not in PLY_STEPS:
            raise ValueError(f'ply_step must be one of {PLY_STEPS} (spec: odd steps 1 or 3), got {self.ply_step}')


@dataclasses.dataclass
class StyleResult:
    U: np.ndarray
    x: np.ndarray
    k: int
    history: list
    heldout: dict
    s_train: np.ndarray
    train_players: list
    s_heldout: np.ndarray
    heldout_players: list
    y_heldout: np.ndarray
    token_of_class: np.ndarray
    token_pos: np.ndarray
    counts: dict
    cfg: StyleConfig


# ---------------------------------------------------------------- numerics (numpy)

def rank_directions(X):
    """(T, D) v_c = x_{c+1} - x_{c-1}, one-sided at the ends (x_1 - x_0, x_{T-1} - x_{T-2})."""
    X = np.asarray(X, float)
    V = np.empty_like(X)
    V[1:-1] = X[2:] - X[:-2]
    V[0], V[-1] = X[1] - X[0], X[-1] - X[-2]
    return V


def fisher_w(G, tok, V):
    """(T, D) w_c = sum_{t: tok_t = c} G_t (G_t . v_c) from per-position gradients G (n, D) (numpy or torch)."""
    if hasattr(G, 'detach'):
        import torch
        tt = torch.as_tensor(np.asarray(tok), dtype=torch.long, device=G.device)
        Vt = torch.as_tensor(np.asarray(V), dtype=G.dtype, device=G.device)
        proj = (G * Vt[tt]).sum(1, keepdim=True)
        return torch.zeros_like(Vt).index_add_(0, tt, G * proj)
    G, tok = np.asarray(G, float), np.asarray(tok)
    proj = (G * np.asarray(V, float)[tok]).sum(1, keepdims=True)
    W = np.zeros(np.shape(V))
    np.add.at(W, tok, G * proj)
    return W


def _orthonormal(U, rng=None):
    """QR with a positive R diagonal (columns keep their direction); a rank-deficient U is completed with random
    directions orthogonal to the rest."""
    Q, R = np.linalg.qr(U)
    d = np.sign(np.diag(R))
    Q = Q * np.where(d == 0, 1, d)
    if np.abs(np.diag(R)).min() < 1e-8 * max(np.abs(np.diag(R)).max(), 1e-300):
        raise np.linalg.LinAlgError('rank-deficient U')
    return Q


def fisher_project(U, W, tol=1e-10):
    """U (D, k) orthogonalised against span{w_c} (rows of W (T, D)) and re-orthonormalised by QR:
    U <- (I - W^T (W W^T)^+ W) U. Zero rows (a token without positions) are ignored. Returns a new (D, k) array."""
    U = np.asarray(U, float)
    W = np.asarray(W, float)
    if W.size and np.abs(W).max() > 0:
        q, sv, _ = np.linalg.svd(W.T, full_matrices=False)       # orthonormal basis of span(W rows)
        q = q[:, sv > tol * sv.max()]
        U = U - q @ (q.T @ U)
    else:
        q = np.zeros((U.shape[0], 0))
    try:
        return _orthonormal(U)
    except np.linalg.LinAlgError:
        rng = np.random.default_rng(0)
        R = rng.normal(size=U.shape)
        R -= q @ (q.T @ R)
        return _orthonormal(U + 1e-3 * R)


def map_update(s, g, H, cls, n_cls, pen_mean, lr=1.0):
    """One Fisher-scoring step on all codes at once. s (P, k) current codes, g (P, k) sum_t g_t at s, H (P, k, k)
    sum_t g_t g_t^T, cls (P,) class, n_cls (K,) training players per class. Maximises
    sum_i [L_i(s_i) - |s_i|^2 / 2] - pen_mean sum_c |m_c|^2 (m_c = mean of class c's codes) under the quadratic
    model L_i(s_i + d) ~ L_i + g_i^T d - d^T H_i d / 2; the class coupling (alpha = 2 pen / n_c^2 for every pair)
    is solved exactly per class. Classes absent from `cls` are skipped. Returns the new (P, k) codes."""
    s = np.asarray(s, float)
    P, k = s.shape
    cls = np.asarray(cls, int)
    D = np.asarray(H, float) + np.eye(k)
    b = np.asarray(g, float) - s
    delta = np.zeros_like(s)
    for c in np.unique(cls):
        m = cls == c
        n_c = max(int(n_cls[c]), int(m.sum()))
        Dm = D[m]
        bm = b[m] - 2 * pen_mean / n_c * s[m].sum(0) / n_c
        Db = np.linalg.solve(Dm, bm[..., None])[..., 0]
        if pen_mean > 0:
            alpha = 2 * pen_mean / n_c ** 2
            Dinv = np.linalg.inv(Dm)
            S = np.linalg.solve(np.eye(k) + alpha * Dinv.sum(0), Db.sum(0))
            delta[m] = Db - alpha * (Dinv @ S)
        else:
            delta[m] = Db
    return s + lr * delta


def one_step_evidence(L0, g, H):
    """log int exp(L(s)) N(s; 0, I) ds under the quadratic expansion at s = 0 (scalar; tokenhead.laplace_score)."""
    k = len(g)
    return float(tokenhead.laplace_score(np.array([[L0]], float), np.asarray(g, float).reshape(1, 1, k),
                                         np.asarray(H, float).reshape(1, 1, k, k))[0, 0])


def newton(stats_fn, k, steps=5, s0=None, tol=1e-6):
    """Fisher-scoring Newton for the mode of L(s) - |s|^2 / 2: s <- s + (H(s) + I)^{-1} (g(s) - s), re-evaluating
    stats_fn(s) -> (L, g, H) at every step (up to `steps` steps, stopping once |step| < tol (1 + |s|)). Returns
    s, L, g, H at the final s, evidence = the Laplace approximation from the quadratic expansion at the final s
    (`expansion_evidence`; at s = 0 it is the one-step score, at the mode L - |s|^2/2 - log det(H + I)/2), the
    steps taken, converged (the last step, or the next one, is below 1e-3 (1 + |s|)) and the evidence path."""
    s = np.zeros(k) if s0 is None else np.asarray(s0, float).copy()
    L, g, H = stats_fn(s)
    path, n, d = [expansion_evidence(L, g, H, s)], 0, np.zeros(k)
    for n in range(1, steps + 1):
        d = np.linalg.solve(H + np.eye(k), g - s)
        s = s + d
        L, g, H = stats_fn(s)
        path.append(expansion_evidence(L, g, H, s))
        if np.linalg.norm(d) < tol * (1 + np.linalg.norm(s)):
            break
    nxt = np.linalg.solve(H + np.eye(k), g - s)
    converged = bool(min(np.linalg.norm(d), np.linalg.norm(nxt)) < 1e-3 * (1 + np.linalg.norm(s)))
    return dict(s=s, L=float(L), g=np.asarray(g, float), H=np.asarray(H, float), evidence=path[-1], steps=n,
                converged=converged, path=path)


def expansion_evidence(L, g, H, s):
    """log int exp(L(s')) N(s'; 0, I) ds' under the quadratic expansion of L around s (g, H: gradient and Fisher at
    s): L - |s|^2/2 + b^T A^{-1} b / 2 - log det A / 2 with A = H + I, b = g - s."""
    s = np.asarray(s, float)
    A = np.asarray(H, float) + np.eye(len(s))
    b = np.asarray(g, float) - s
    return float(L - 0.5 * s @ s + 0.5 * b @ np.linalg.solve(A, b) - 0.5 * np.linalg.slogdet(A)[1])


def aghq_evidence(loglik_fn, s_hat, H_hat, n=3):
    """Adaptive Gauss-Hermite estimate of log int exp(L(s)) N(s; 0, I) ds with n points per axis, centred on the
    mode s_hat and scaled by the Laplace covariance (H_hat + I)^{-1} (a grid centred on the prior would miss a
    likelihood ~1/sqrt(H) wide). loglik_fn(S (m, k)) -> (m,) log-liks."""
    k = len(s_hat)
    z, w = np.polynomial.hermite.hermgauss(n)
    Z = np.stack(np.meshgrid(*([z] * k), indexing='ij'), -1).reshape(-1, k)
    lw = np.log(np.stack(np.meshgrid(*([w] * k), indexing='ij'), -1).reshape(-1, k)).sum(1)
    C = np.linalg.cholesky(np.linalg.inv(np.asarray(H_hat, float) + np.eye(k)))
    S = np.asarray(s_hat, float)[None] + np.sqrt(2) * Z @ C.T
    logprior = -0.5 * (S ** 2).sum(1) - 0.5 * k * np.log(2 * np.pi)
    f = lw + (Z ** 2).sum(1) + loglik_fn(S) + logprior
    return float(logsumexp(f) + 0.5 * k * np.log(2) + np.log(np.abs(np.diag(C))).sum())


def profile_token_map(ranks):
    """(10,) token per class for the E1-failed mode: the profile (HumanSL rank names, e.g. '10k') whose rank index
    is nearest the class's tokens.LADDER_POS (ties: the earlier profile)."""
    from . import humansl
    from .tokens import LADDER_POS
    idx = np.array([humansl._RANKS[r] for r in ranks], float)
    # For 10k/3k/2d/6d (rank index 19/12/8/4) this gives D -> 10k, C..3D -> 3k, 4D..6D -> 2d. 3D (LADDER_POS 10.0) is
    # an exact tie between 3k (12) and 2d (8), |d| = 2 each; argmin takes the first, so 3D -> 3k (ledger ruling).
    return np.array([int(np.argmin(np.abs(idx - p))) for p in LADDER_POS])


def profile_positions(ranks):
    """Strength positions of profiles (minus the HumanSL rank index: larger = stronger), for expected-class maps."""
    from . import humansl
    return -np.array([humansl._RANKS[r] for r in ranks], float)


# ---------------------------------------------------------------- per-position gradients (torch)

def row_grads(torch, fn, batch, x_rows, scale=1024.0):
    """(logp (n,), G (n, D) float32) for rows x_rows (n, D): G_t = d log p_t / d x_t from one backward of the
    summed log-lik w.r.t. a leaf copy of the rows (rows are independent, so the per-row gradient of the sum is the
    gradient of that row). Fixed loss scale for AMP (tokens.scaled_backward). G is None when a log-lik or a
    gradient is not finite."""
    from .tokens import scaled_backward
    xr = x_rows.detach().float().clone().requires_grad_(True)
    with torch.enable_grad():
        lp = fn(batch, xr).float()
        if not bool(torch.isfinite(lp.detach()).all()):
            return lp.detach(), None
        if not scaled_backward(lp.sum(), xr, scale):
            return lp.detach(), None
    return lp.detach(), xr.grad


def _nonfinite(batch, rows, what):
    return FloatingPointError(f'non-finite {what} in a batch of {len(rows)} rows; first rows: ' + ', '.join(
        f"player {batch['player_id'][i]} game {batch['game'][i]} ply {batch['ply'][i]}" for i in rows[:5]))


def grads_checked(torch, fn, batch, pos, x_rows, chunk, scale):
    """row_grads over chunks of `chunk` rows (pos: the batch position of each row); raises FloatingPointError
    with the rows' player/game/ply when a chunk is not finite."""
    lps, Gs = [], []
    for s in range(0, len(pos), chunk):
        sl = slice(s, s + chunk)
        sub = _take(batch, pos[sl])
        lp, G = row_grads(torch, fn, sub, x_rows[sl], scale)
        if G is None:
            raise _nonfinite(batch, pos[sl], 'log-lik or gradient')
        lps.append(lp)
        Gs.append(G)
    return torch.cat(lps), torch.cat(Gs)


# ---------------------------------------------------------------- trainer

class _Fit:
    def __init__(self, logp_fn, cache_dirs, x, k, cfg, heldout, log):
        import torch
        self.torch, self.fn, self.cfg, self.log, self.k = torch, logp_fn, cfg, log, int(k)
        self.prep = getattr(logp_fn, 'prepare', None)
        x = np.asarray(x, np.float32)
        if x.ndim != 2:
            raise ValueError(f'x must be (T, D), got {x.shape}')
        self.T, self.D = x.shape
        if cfg.token_of_class is None:
            if self.T != K:
                raise ValueError(f'x has {self.T} tokens: pass cfg.token_of_class for a non-class token set')
            self.tok_of = np.arange(K)
        else:
            self.tok_of = np.asarray(cfg.token_of_class, int)
            if self.tok_of.shape != (K,) or self.tok_of.min() < 0 or self.tok_of.max() >= self.T:
                raise ValueError(f'token_of_class must be (10,) in 0..{self.T - 1}')
        if not 1 <= self.k < self.D:
            raise ValueError(f'k must be in 1..{self.D - 1}')
        heldout = {str(p) for p in heldout}
        self.caches = [_Cache(d, cfg.ply_step) for d in cache_dirs]
        lab = [c.games['y'].to_numpy() >= 0 for c in self.caches]
        tr = sorted({p for c, m in zip(self.caches, lab) for p in c.pid[m]} - heldout)
        he = sorted({p for c, m in zip(self.caches, lab) for p in c.pid[m]} & heldout)
        if not tr:
            raise ValueError('no training players')
        self.train_ids, self.held_ids = tr, he
        ti, hi = {p: i for i, p in enumerate(tr)}, {p: i for i, p in enumerate(he)}
        self.g_tr = [np.array([ti.get(p, -1) if m else -1 for p, m in zip(c.pid, ml)]) for c, ml in zip(self.caches, lab)]
        self.g_he = [np.array([hi.get(p, -1) if m else -1 for p, m in zip(c.pid, ml)]) for c, ml in zip(self.caches, lab)]
        self.y_tr = self._labels(tr)
        self.y_he = self._labels(he)
        self.n_cls = np.bincount(self.y_tr, minlength=K)
        self.tr_sets = [set(c.pid[g >= 0]) for c, g in zip(self.caches, self.g_tr)]
        self.he_sets = [set(c.pid[g >= 0]) for c, g in zip(self.caches, self.g_he)]
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        dev = cfg.device
        self.x0 = torch.tensor(x, device=dev)
        self.X = torch.tensor(x, device=dev, requires_grad=True)
        U0 = _orthonormal(self.rng.normal(size=(self.D, self.k)))
        self.U = torch.tensor(U0, dtype=torch.float32, device=dev, requires_grad=True)
        params = [self.U] + ([] if cfg.freeze_x else [self.X])
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.s = np.zeros((len(tr), self.k))
        self.hist = []
        self.counts = collections.Counter()
        self.n_pass = 0
        self.steps = 0
        self.held = {}
        self.W_ref = np.zeros((self.T, self.D))
        self.s_held = np.zeros((len(he), self.k))

    def _labels(self, ids):
        y = {}
        for c in self.caches:
            for p, v in zip(c.pid, c.games['y'].to_numpy()):
                if v >= 0:
                    y.setdefault(p, int(v))
        return np.array([y[p] for p in ids], int)

    # ---- data
    def _stream(self, train, shuffle=False):
        """(cache index, batch, table index per row, eff step) over own labelled positions of the training
        (train=True) or held-out players."""
        cfg = self.cfg
        self.n_pass += 1
        sets, gmap = (self.tr_sets, self.g_tr) if train else (self.he_sets, self.g_he)
        order = self.rng.permutation(len(self.caches)) if shuffle else range(len(self.caches))
        n = 0
        for ci in order:
            if not sets[ci]:
                continue
            seed = int(cfg.seed) * 1_000_003 + self.n_pass * 7919 + int(ci) if shuffle else None
            for b in iter_batches(self.caches[ci].path, cfg.batch, side='own', players=sets[ci], shuffle_seed=seed,
                                  ply_step=cfg.ply_step):
                if cfg.max_steps is not None and n >= cfg.max_steps:
                    return
                idx = gmap[ci][b['game']]
                keep = (b['y'] >= 0) & (idx >= 0)
                if not keep.all():
                    b = _take(b, np.flatnonzero(keep))
                    idx = idx[keep]
                if len(b['move']) == 0:
                    continue
                b['player_id'] = b['player_id'].astype(str)
                if self.prep is not None:
                    self.prep(b)
                n += 1
                yield ci, b, idx, self.caches[ci].eff

    def _rows(self, b, s_rows):
        torch = self.torch
        tok = self.tok_of[b['y'].astype(np.int64)]
        tt = torch.as_tensor(tok, dtype=torch.long, device=self.X.device)
        xr = self.X.detach()[tt]
        if s_rows is not None:
            xr = xr + torch.as_tensor(s_rows, dtype=torch.float32, device=xr.device) @ self.U.detach().T
        return tok, tt, xr

    def _grads(self, b, xr, skip):
        """lp, G of a streamed batch; skip=True: a non-finite batch returns None (counted, with the abort rule),
        else raises FloatingPointError."""
        lp, G = row_grads(self.torch, self.fn, b, xr, self.cfg.amp_scale)
        self.counts['rows_grad'] += len(b['move'])
        self.steps += 1
        if G is None:
            if not skip:
                raise _nonfinite(b, np.arange(len(b['move'])), 'log-lik or gradient')
            self.counts['skipped'] += 1
            if self.steps >= self.cfg.skip_check_after and self.counts['skipped'] > self.cfg.max_skip_frac * self.steps:
                raise RuntimeError(f"style: {self.counts['skipped']} of {self.steps} batches skipped (non-finite), "
                                   f'above max_skip_frac={self.cfg.max_skip_frac}: aborting')
        return lp, G

    def _V(self):
        return rank_directions(self.X.detach().cpu().numpy())

    def _project(self, W):
        U = fisher_project(self.U.detach().cpu().numpy(), W)
        with self.torch.no_grad():
            self.U.copy_(self.torch.as_tensor(U, dtype=self.torch.float32))
        return _ortho_resid(U, W)

    # ---- passes
    def init_U(self):
        """U from the top-k principal directions of the class-centred per-player gradient sums at s = 0."""
        torch = self.torch
        t0 = time.time()
        P = len(self.train_ids)
        Gs = torch.zeros((P, self.D), dtype=torch.float64, device=self.X.device)
        W = np.zeros((self.T, self.D))
        V = self._V()
        for ci, b, idx, eff in self._stream(True):
            tok, tt, xr = self._rows(b, None)
            lp, G = self._grads(b, xr, skip=True)
            if G is None:
                continue
            Gs.index_add_(0, torch.as_tensor(idx, device=Gs.device), G.double())
            W += fisher_w(G, tok, V).double().cpu().numpy()
        R = Gs.cpu().numpy()
        for c in range(K):
            m = self.y_tr == c
            if m.any():
                R[m] -= R[m].mean(0)
        if P > self.k and np.abs(R).max() > 0:
            _, _, vt = np.linalg.svd(R, full_matrices=False)
            U0 = vt[:self.k].T
        else:
            U0 = self.U.detach().cpu().numpy()
        with torch.no_grad():
            self.U.copy_(torch.as_tensor(U0, dtype=torch.float32))
        resid = self._project(W)
        self.W_ref = W
        self.hist.append(dict(kind='init', ortho_resid=resid, seconds=time.time() - t0))
        self.log(f'style init: U from gradient PCA over {P} players, ortho resid {resid:.2e} ({time.time() - t0:.0f}s)')

    def s_pass(self, tag):
        torch = self.torch
        t0 = time.time()
        P, k = len(self.train_ids), self.k
        dev = self.X.device
        gs = torch.zeros((P, k), dtype=torch.float64, device=dev)
        Hs = torch.zeros((P, k, k), dtype=torch.float64, device=dev)
        ll, n = 0.0, 0
        U = self.U.detach()
        for ci, b, idx, eff in self._stream(True):
            _, _, xr = self._rows(b, self.s[idx])
            lp, G = self._grads(b, xr, skip=True)
            if G is None:
                continue
            gt = (G @ U).double()
            it = torch.as_tensor(idx, device=dev)
            gs.index_add_(0, it, gt * eff)
            Hs.index_add_(0, it, gt[:, :, None] * gt[:, None, :] * eff)
            ll += float(lp.sum()) * eff
            n += len(idx) * eff
        H = Hs.cpu().numpy()
        self.s = map_update(self.s, gs.cpu().numpy(), H, self.y_tr, self.n_cls, self.cfg.pen_mean, self.cfg.s_lr)
        cm = _class_means(self.s, self.y_tr)
        h = dict(kind='spass', tag=tag, ll_per_move=ll / max(n, 1), s_rms=float(np.sqrt((self.s ** 2).mean())),
                 class_mean_max=float(np.abs(cm).max()) if len(cm) else 0.0, tau2_hat=tau2_hat(self.s, H).tolist(),
                 seconds=time.time() - t0)
        self.hist.append(h)
        self.log(f"{tag}: ll/move {h['ll_per_move']:.4f} s rms {h['s_rms']:.3f} max |class mean| "
                 f"{h['class_mean_max']:.2e} ({h['seconds']:.0f}s)")

    def m_pass(self, tag):
        torch, cfg = self.torch, self.cfg
        t0 = time.time()
        Wp = np.zeros((self.T, self.D))
        nll, npos, steps, skipped, resid = 0.0, 0, 0, 0, 0.0
        for ci, b, idx, eff in self._stream(True, shuffle=True):
            s_rows = self.s[idx]
            tok, tt, xr = self._rows(b, s_rows)
            lp, G = self._grads(b, xr, skip=True)
            if G is None:
                skipped += 1
                continue
            St = torch.as_tensor(s_rows, dtype=torch.float32, device=G.device)
            self.opt.zero_grad(set_to_none=True)
            self.U.grad = -(G.T @ St)
            if not cfg.freeze_x:
                gx = -torch.zeros_like(self.X).index_add_(0, tt, G)
                if cfg.lam_x:
                    gx = gx + 2 * cfg.lam_x * len(idx) * (self.X.detach() - self.x0)
                self.X.grad = gx
            V = self._V()                                          # the x this step's gradients were taken at
            self.opt.step()
            Wp += fisher_w(G, tok, V).double().cpu().numpy()
            resid = self._project(self.W_ref)
            nll -= float(lp.sum())
            npos += len(idx)
            steps += 1
            if cfg.log_every and steps % cfg.log_every == 0:
                self.log(f'{tag} step {steps}: nll/pos {nll / max(npos, 1):.4f} ortho resid {resid:.1e}')
        resid_pass = self._project(Wp) if steps else 0.0          # U against W summed over the pass
        if steps:
            self.W_ref = Wp
        h = dict(kind='mpass', tag=tag, train_nll=nll / max(npos, 1), steps=steps, skipped=skipped,
                 ortho_resid=resid_pass, ortho_resid_last_step=resid, positions=npos, seconds=time.time() - t0)
        self.hist.append(h)
        self.log(f"{tag}: train nll/pos {h['train_nll']:.4f} over {steps} steps (skipped {skipped}), ortho resid "
                 f"{h['ortho_resid']:.1e} ({h['seconds']:.0f}s)")

    def heldout(self, tag):
        """Held-out players at s = 0 under their true class token: one-step Laplace evidence per move, the s = 0
        log-lik per move, posterior-mean codes (H + I)^{-1} g and a cross-validated linear probe of the class."""
        torch = self.torch
        t0 = time.time()
        P, k = len(self.held_ids), self.k
        if not P:
            self.held = dict(evidence_per_move=float('nan'), ll0_per_move=float('nan'), probe_acc=float('nan'),
                             chance=float('nan'), n_players=0)
            return
        dev = self.X.device
        L0 = np.zeros(P)
        gs = torch.zeros((P, k), dtype=torch.float64, device=dev)
        Hs = torch.zeros((P, k, k), dtype=torch.float64, device=dev)
        nm = np.zeros(P)
        U = self.U.detach()
        for ci, b, idx, eff in self._stream(False):
            _, _, xr = self._rows(b, None)
            lp, G = self._grads(b, xr, skip=False)
            gt = (G @ U).double()
            it = torch.as_tensor(idx, device=dev)
            gs.index_add_(0, it, gt * eff)
            Hs.index_add_(0, it, gt[:, :, None] * gt[:, None, :] * eff)
            np.add.at(L0, idx, lp.double().cpu().numpy() * eff)
            np.add.at(nm, idx, eff)
        g, H = gs.cpu().numpy(), Hs.cpu().numpy()
        ev = tokenhead.laplace_score(L0[:, None], g[:, None], H[:, None])[:, 0]
        self.s_held = np.linalg.solve(H + np.eye(k), g[..., None])[..., 0]
        y = self.y_he
        folds = np.array([zlib.crc32(p.encode()) % self.cfg.probe_folds for p in self.held_ids])
        probe = (tokenhead.probe_accuracy(self.s_held, y, folds) if len(np.unique(y)) > 1 and len(np.unique(folds)) > 1
                 else float('nan'))
        self.held = dict(evidence_per_move=float(ev.sum() / max(nm.sum(), 1)),
                         ll0_per_move=float(L0.sum() / max(nm.sum(), 1)),
                         probe_acc=float(probe), chance=tokenhead.chance_level(y), n_players=P,
                         s_rms=float(np.sqrt((self.s_held ** 2).mean())), tau2_hat=tau2_hat(self.s_held, H).tolist())
        self.hist.append(dict(kind='heldout', tag=tag, seconds=time.time() - t0, **self.held))
        self.log(f"{tag}: held-out evidence/move {self.held['evidence_per_move']:.4f} (s=0 ll/move "
                 f"{self.held['ll0_per_move']:.4f}), probe {probe:.3f} vs chance {self.held['chance']:.3f} "
                 f"({time.time() - t0:.0f}s)")

    def heldout_t(self):
        """E1-failed mode (token_of_class given): choose the posterior temperature t on the held-out training players,
        never on the kill-test. Per held-out game and token, L0, g, H at s = 0 (step-1 equivalents); each player's
        games in consecutive queries of QUERY_GAMES (a short remainder only when it is the player's only chunk, as
        tokentrain._queries); laplace_score per query; `select_t` against the token of the player's class."""
        torch = self.torch
        t0 = time.time()
        T, k, dev = self.T, self.k, self.X.device
        off = np.cumsum([0] + [len(c.games) for c in self.caches])
        G_all = int(off[-1])
        L0 = np.zeros((G_all * T,))
        gs = torch.zeros((G_all * T, k), dtype=torch.float64, device=dev)
        Hs = torch.zeros((G_all * T, k, k), dtype=torch.float64, device=dev)
        Ut = self.U.detach()
        seen = np.zeros(G_all, bool)
        for ci, b, idx, eff in self._stream(False):
            n = len(b['move'])
            pos = np.repeat(np.arange(n), T)
            tok = np.tile(np.arange(T), n)
            xr = self.X.detach()[torch.as_tensor(tok, device=dev)]
            lp, G = grads_checked(torch, self.fn, b, pos, xr, self.cfg.batch, self.cfg.amp_scale)
            self.counts['rows_grad'] += len(pos)
            gt = (G.double() @ Ut.double())
            gid = off[ci] + b['game'][pos]
            seen[gid] = True
            key = torch.as_tensor(gid * T + tok, device=dev)
            gs.index_add_(0, key, gt * eff)
            Hs.index_add_(0, key, gt[:, :, None] * gt[:, None, :] * eff)
            np.add.at(L0, gid * T + tok, lp.double().cpu().numpy() * eff)
        L0, g, H = L0.reshape(G_all, T), gs.cpu().numpy().reshape(G_all, T, k), Hs.cpu().numpy().reshape(G_all, T, k, k)
        pid = np.concatenate([c.pid for c in self.caches])
        S, lab = [], []
        y_of = dict(zip(self.held_ids, self.y_he))
        for p in self.held_ids:
            ix = np.flatnonzero(seen & (pid == p))
            ch = [ix[i:i + QUERY_GAMES] for i in range(0, len(ix), QUERY_GAMES)]
            for q in [c for c in ch if len(c) == QUERY_GAMES] or ch[:1]:
                S.append(tokenhead.laplace_score(L0[q].sum(0)[None], g[q].sum(0)[None], H[q].sum(0)[None])[0])
                lab.append(self.tok_of[y_of[p]])
        if not S:
            return
        t, ll = select_t(np.stack(S), np.array(lab))
        self.held.update(t=t, t_logloss=ll, t_rule=T_RULE, t_queries=len(S))
        self.hist.append(dict(kind='heldout_t', t=t, t_logloss=ll, n_queries=len(S), seconds=time.time() - t0))
        self.log(f'E1-failed mode: t = {t} chosen on {len(S)} held-out queries (log-loss {ll})')

    def tau2_flag(self):
        sp = [h for h in self.hist if h['kind'] == 'spass']
        vals = (sp[-1]['tau2_hat'] if sp else []) + list(self.held.get('tau2_hat', []))
        flag = tau2_check(vals)
        self.held['tau2_flag'] = flag
        self.hist.append(dict(kind='tau2_check', tau2_flag=flag, range=list(TAU2_RANGE),
                              train=sp[-1]['tau2_hat'] if sp else None, heldout=self.held.get('tau2_hat')))
        if flag:
            self.log(f'WARNING: tau2_hat outside {list(TAU2_RANGE)} (train {sp[-1]["tau2_hat"] if sp else None}, '
                     f"held-out {self.held.get('tau2_hat')}): the fixed N(0, I) prior does not fit; per the ruling a "
                     'learned per-direction scale is to be added before using this fit')

    def run(self):
        cfg = self.cfg
        self.init_U()
        for e in range(cfg.epochs):
            n_s = cfg.s_steps if e == 0 or cfg.s_steps_warm is None else cfg.s_steps_warm
            for j in range(n_s):
                self.s_pass(f'epoch {e + 1}/{cfg.epochs} MAP {j + 1}/{n_s}')
            self.m_pass(f'epoch {e + 1}/{cfg.epochs} M-step')
            self.heldout(f'epoch {e + 1}/{cfg.epochs} held-out')
        if not cfg.epochs:
            self.heldout('held-out')
        if cfg.token_of_class is not None and self.held_ids:
            self.heldout_t()
        self.tau2_flag()
        pos = np.arange(self.T, dtype=float) if cfg.token_of_class is None else None
        return StyleResult(U=self.U.detach().cpu().numpy().astype(np.float64), x=self.X.detach().cpu().numpy(),
                           k=self.k, history=self.hist, heldout=self.held, s_train=self.s,
                           train_players=list(self.train_ids), s_heldout=self.s_held,
                           heldout_players=list(self.held_ids), y_heldout=self.y_he, token_of_class=self.tok_of,
                           token_pos=pos, counts=dict(self.counts), cfg=cfg)


def tau2_hat(s, H):
    """(k,) diagnostic: the empirical-Bayes (EM) estimate of the prior variance per direction of U,
    mean_i (s_ij^2 + [(H_i + I)^{-1}]_jj). The model fixes it to 1 (orthonormal U, s ~ N(0, I)); values far from 1
    mean the fixed prior is too wide (<< 1) or too narrow (>> 1) for the style the data carry."""
    s = np.asarray(s, float)
    if not len(s):
        return np.full(s.shape[1], np.nan)
    inv = np.linalg.inv(np.asarray(H, float) + np.eye(s.shape[1]))
    return (s ** 2 + np.diagonal(inv, axis1=1, axis2=2)).mean(0)


def tau2_check(tau2, lo=TAU2_RANGE[0], hi=TAU2_RANGE[1]):
    """True when any finite direction's tau2_hat lies outside [lo, hi] (controller ruling: a flagged Step-5 fit gets
    a learned per-direction scale)."""
    v = np.asarray(tau2, float)
    v = v[np.isfinite(v)]
    return bool(((v < lo) | (v > hi)).any())


def select_t(S, labels, grid=T_GRID):
    """(t, {t: log-loss}): the t of `grid` with the lowest mean -log softmax(t S_q)[label] over queries, S (Q, T)
    query scores, labels (Q,) token index; ties to the smaller t. The stage-1 rule (tokentrain.query_logloss) on
    Laplace scores, which are not additive per game, so it is computed here on the query scores directly."""
    S = np.asarray(S, float)
    lab = np.asarray(labels, int)
    ll = {float(t): float(-(t * S[np.arange(len(lab)), lab] - logsumexp(t * S, axis=1)).mean()) for t in grid}
    return min(ll, key=lambda t: (ll[t], t)), ll


def _class_means(s, y):
    return np.stack([s[y == c].mean(0) for c in np.unique(y)]) if len(y) else np.zeros((0, s.shape[1]))


def _ortho_resid(U, W):
    """max_c |U^T w_c| / |w_c| over the non-zero rows of W."""
    nrm = np.linalg.norm(W, axis=1)
    ok = nrm > 0
    return float((np.abs(W[ok] @ U).max(1) / nrm[ok]).max()) if ok.any() else 0.0


def fit(logp_fn, cache_dirs, x, k=8, cfg=None, heldout_players=(), log=print):
    """Train the style subspace (module docstring). x (T, D) initial tokens (stage-1 x, or the 4 profile
    encodings with cfg.token_of_class); logp_fn as tokentrain (batch, x_rows) -> (b,). Returns a StyleResult."""
    return _Fit(logp_fn, list(cache_dirs), x, k, cfg or StyleConfig(), heldout_players, log).run()


def save(res, out, extra=None, token_pos=None):
    """out/style.npz (U, x, k, token_of_class, token_pos, held-out metrics, codes, history as JSON) and
    out/config.json (cfg, k, held-out metrics, counts, extra)."""
    os.makedirs(out, exist_ok=True)
    pos = token_pos if token_pos is not None else res.token_pos
    pos = np.arange(res.x.shape[0], dtype=float) if pos is None else np.asarray(pos, float)
    h = res.heldout
    arrays = dict(U=res.U, x=res.x, k=np.array(res.k), token_of_class=res.token_of_class, token_pos=pos,
                  history=np.array(json.dumps(_jsonable(res.history))), probe_acc=np.array(h.get('probe_acc', np.nan)),
                  chance=np.array(h.get('chance', np.nan)), heldout_evidence=np.array(h.get('evidence_per_move', np.nan)),
                  heldout_ll0=np.array(h.get('ll0_per_move', np.nan)), freeze_x=np.array(bool(res.cfg.freeze_x)),
                  train_players=np.array(res.train_players, str), s_train=res.s_train,
                  heldout_players=np.array(res.heldout_players, str), s_heldout=res.s_heldout, y_heldout=res.y_heldout,
                  t_heldout=np.array(h.get('t', np.nan)), t_rule=np.array(h.get('t_rule', '')),
                  tau2_flag=np.array(bool(h.get('tau2_flag', False))))
    _save_npz_atomic(os.path.join(out, 'style.npz'), **arrays)
    meta = dict(k=res.k, cfg=dataclasses.asdict(res.cfg), heldout=h, counts=res.counts, extra=extra or {})
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(_jsonable(meta), f, indent=1)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['history'] = json.loads(str(d['history']))
    d['k'] = int(d['k'])
    for key in ('probe_acc', 'chance', 'heldout_evidence', 'heldout_ll0', 't_heldout'):
        if key in d:
            d[key] = float(d[key])
    for key in ('t_rule',):
        if key in d:
            d[key] = str(d[key])
    if 'tau2_flag' in d:
        d['tau2_flag'] = bool(d['tau2_flag'])
    return d


# ---------------------------------------------------------------- scorer

_SCORE_KEYS = ('L0', 'g', 'H', 'grad384')


def score(logp_fn, cache_dir, x, U, out, shard_games=2000, batch=64, grad_rows=128, device='cpu',
          amp_scale=1024.0, log=print, token_pos=None, token_of_class=None):
    """Per game and token, over the own moves of a step-1 feature cache at s = 0: L0 (T,), g (T, k) = sum U^T G_t,
    H (T, k, k) = sum g_t g_t^T and grad384 (T, D) = sum G_t. Parts out/part-NNNNN.npz per `shard_games` games
    (atomic, resumable, fingerprinted as tokentrain.score: other x/U/cache/shard_games in `out` raise); consolidated
    into out/style_scores.npz with game_key, own_n, L0, g, H, grad384, token_pos, token_of_class (identity over 10
    tokens unless given), k. Games with ok == False are
    left out. `batch` positions per streamed batch, `grad_rows` rows (position x token) per backward. A non-finite
    log-lik or gradient raises FloatingPointError."""
    import torch
    x = np.asarray(x, np.float32)
    U = np.asarray(U, np.float32)
    T, D = x.shape
    k = U.shape[1]
    if U.shape[0] != D:
        raise ValueError(f'U must be ({D}, k), got {U.shape}')
    fp = _score_fingerprint(cache_dir, x, U, 'style', shard_games)
    if fp['step'] != 1:
        raise ValueError(f"score needs a step-1 cache (every ply), got step {fp['step']}")
    os.makedirs(out, exist_ok=True)
    fp_path = os.path.join(out, 'score_meta.json')
    if os.path.exists(fp_path):
        with open(fp_path) as f:
            if json.load(f) != fp:
                raise ValueError(f'{out} holds parts for other x/U/cache/shard_games: use a fresh directory')
    else:
        with open(fp_path + '.tmp', 'w') as f:
            json.dump(fp, f)
        os.replace(fp_path + '.tmp', fp_path)
    games = pd.read_parquet(os.path.join(cache_dir, 'games.parquet'))
    G = len(games)
    n_parts = -(-G // shard_games)
    part_path = lambda q: os.path.join(out, f'part-{q:05d}.npz')      # noqa: E731
    todo = [q for q in range(n_parts) if not os.path.exists(part_path(q))]
    ok_all = games['ok'].to_numpy(bool)
    keys = games['game_key'].to_numpy().astype(str)
    Xt = torch.as_tensor(x, device=device)
    Ut = torch.as_tensor(U, device=device)
    prep = getattr(logp_fn, 'prepare', None)
    acc = {}

    def new_acc(q):
        n = min(shard_games, G - q * shard_games)
        return dict(L0=np.zeros(n * T), g=np.zeros((n * T, k)), H=np.zeros((n * T, k, k)),
                    grad384=np.zeros((n * T, D)), own_n=np.zeros(n, np.int64))

    def commit(q):
        lo = q * shard_games
        a = acc.pop(q, None) or new_acc(q)
        n = len(a['own_n'])
        sel = ok_all[lo:lo + n]
        arrs = {name: a[name].reshape((n, T) + a[name].shape[1:])[sel] for name in _SCORE_KEYS}
        arrs['grad384'] = arrs['grad384'].astype(np.float32)
        _save_npz_atomic(part_path(q), game_key=keys[lo:lo + n][sel], own_n=a['own_n'][sel], **arrs)
        log(f'style score: part {q + 1}/{n_parts} written')

    pending = collections.deque(todo)
    t0, last = time.time(), -1
    if todo:
        for b in iter_batches(cache_dir, batch, side='own', ply_step=1, mix_shards=1):
            g = b['game']
            if len(g) and (int(g[0]) < last or (np.diff(g) < 0).any()):
                raise RuntimeError('style score: cache positions are not in game order')
            last = int(g[-1])
            while pending and (pending[0] + 1) * shard_games <= int(g[0]):
                commit(pending.popleft())
            part = g // shard_games
            for q in np.unique(part):
                q = int(q)
                if q not in pending:
                    continue
                sel = np.flatnonzero((part == q) & ok_all[g])
                if not len(sel):
                    continue
                sub = _take(b, sel)
                sub['player_id'] = sub['player_id'].astype(str)
                if prep is not None:
                    prep(sub)
                n = len(sel)
                pos = np.repeat(np.arange(n), T)
                tok = np.tile(np.arange(T), n)
                xr = Xt[torch.as_tensor(tok, device=device)]
                lp, Gr = grads_checked(torch, logp_fn, sub, pos, xr, grad_rows, amp_scale)
                gt = Gr.double() @ Ut.double()
                lo = q * shard_games
                a = acc.setdefault(q, new_acc(q))
                key = (sub['game'][pos] - lo) * T + tok
                uk, inv = np.unique(key, return_inverse=True)
                it = torch.as_tensor(inv, device=Gr.device)
                red = lambda v: torch.zeros((len(uk),) + v.shape[1:], dtype=torch.float64,   # noqa: E731
                                            device=Gr.device).index_add_(0, it, v.double()).cpu().numpy()
                a['L0'][uk] += red(lp)
                a['g'][uk] += red(gt)
                a['H'][uk] += red(gt[:, :, None] * gt[:, None, :])
                a['grad384'][uk] += red(Gr)
                np.add.at(a['own_n'], sub['game'] - lo, 1)
        while pending:
            commit(pending.popleft())
        log(f'style score: {len(todo)} part(s) in {time.time() - t0:.0f}s')
    parts = []
    for q in range(n_parts):
        with np.load(part_path(q), allow_pickle=False) as z:
            parts.append({name: z[name] for name in z.files})
    cat = {name: np.concatenate([p[name] for p in parts]) for name in ('game_key', 'own_n') + _SCORE_KEYS}
    pos = np.arange(T, dtype=float) if token_pos is None else np.asarray(token_pos, float)
    tco = np.arange(K) if token_of_class is None else np.asarray(token_of_class, int)
    _save_npz_atomic(os.path.join(out, 'style_scores.npz'), token_pos=pos, token_of_class=tco, k=np.array(k), **cat)


def load_scores(path):
    """style_scores.npz (a file or the score directory) as a dict of arrays; game_key as str."""
    if os.path.isdir(path):
        path = os.path.join(path, 'style_scores.npz')
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['game_key'] = d['game_key'].astype(str)
    return d


def query_sums(scores, game_index):
    """Per query (game_index[i]: positions in `scores` of its games): L0 (Q, T), g (Q, T, k), H (Q, T, k, k) and
    own_n (Q,) summed over the query's games."""
    idx = [np.asarray(ix, np.int64) for ix in game_index]
    out = {name: np.stack([scores[name][ix].sum(0) for ix in idx]) if idx else
           np.zeros((0,) + scores[name].shape[1:]) for name in ('L0', 'g', 'H')}
    out['own_n'] = np.array([scores['own_n'][ix].sum() for ix in idx], float)
    return out


# ---------------------------------------------------------------- one-step vs Newton validation

def player_stats(torch, fn, b, x_row, U, s, chunk=128, scale=1024.0):
    """(L, g, H) over the positions of `b` at x = x_row + U s (step 1, every position counted once)."""
    n = len(b['move'])
    xr = torch.as_tensor(np.asarray(x_row, np.float32) + np.asarray(U, np.float32) @ np.asarray(s, np.float32))
    xr = xr[None].expand(n, -1)
    lp, G = grads_checked(torch, fn, b, np.arange(n), xr, chunk, scale)
    gt = (G.double() @ torch.as_tensor(np.asarray(U, np.float64), device=G.device))
    return float(lp.double().sum()), gt.sum(0).cpu().numpy(), (gt.T @ gt).cpu().numpy()


def player_logliks(torch, fn, b, x_row, U, S, chunk=2048):
    """(m,) log-liks of all positions of `b` at x = x_row + U s for each row s of S (m, k), no grad."""
    from .tokentrain import _nograd_logp
    n = len(b['move'])
    table = torch.as_tensor(np.asarray(x_row, np.float32)[None] + np.asarray(S, np.float32) @ np.asarray(U, np.float32).T)
    pos = np.tile(np.arange(n), len(S))
    tok = np.repeat(np.arange(len(S)), n)
    lp = _nograd_logp(torch, fn, table, chunk, b, pos, tok)
    return lp.reshape(len(S), n).sum(1)


def validate_player(fn, b, y, styles, window=2, steps=5, quad=False, t=0.1, chunk=128):
    """One player's positions `b` (all own positions of its query games), true class y. For each style dict
    (name, x (T, D), U, token_of_class) and each class c in y +- window (clipped): one-step evidence at s = 0,
    Newton evidence (`steps` Fisher-scoring steps re-forwarding at the current s) and, with quad=True for a k = 2
    style, a 3 x 3 adaptive Gauss-Hermite estimate. Returns per style the classes, the three log-evidence lists,
    the class posteriors' max abs differences (untempered and at temperature t), the centred log-evidence max abs
    differences and argmax agreement vs one-step (and AGHQ vs Newton), the Newton steps per class and whether
    every Newton loop converged. Cost per class: (steps + 1) forward + input-backward passes over the positions,
    plus 9 forwards for the quadrature."""
    import torch
    classes = list(range(max(0, y - window), min(K - 1, y + window) + 1))
    out = {}
    for st in styles:
        X, U, tok = np.asarray(st['x']), np.asarray(st['U'], float), np.asarray(st['token_of_class'])
        k = U.shape[1]
        one, nt, gh, conv, nsteps = [], [], [], True, []
        for c in classes:
            xc = X[tok[c]]
            stats = lambda s: player_stats(torch, fn, b, xc, U, s, chunk)   # noqa: E731
            r = newton(stats, k, steps=steps)
            one.append(r['path'][0])                               # the expansion at s = 0 is the one-step score
            nt.append(r['evidence'])
            conv &= bool(r['converged'])
            nsteps.append(int(r['steps']))
            if quad and k == 2:
                gh.append(aghq_evidence(lambda S: player_logliks(torch, fn, b, xc, U, S), r['s'], r['H'], n=3))
        res = dict(classes=classes, one_step=one, newton=nt, converged=conv, newton_steps=nsteps)
        res.update(_post_diffs(one, nt, 'newton', t))
        if gh:
            res['aghq'] = gh
            res.update(_post_diffs(one, gh, 'aghq', t))
            res.update(_post_diffs(nt, gh, 'aghq_vs_newton', t))
        out[st['name']] = res
    return out


def _post_diffs(a, b, name, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sm = lambda v: np.exp(v - logsumexp(v))                       # noqa: E731
    ca, cb = a - a.mean(), b - b.mean()
    return {f'post_maxabs_{name}': float(np.abs(sm(a) - sm(b)).max()),
            f'post_t_maxabs_{name}': float(np.abs(sm(t * a) - sm(t * b)).max()),
            f'logev_maxabs_{name}': float(np.abs(ca - cb).max()),
            f'argmax_agree_{name}': bool(np.argmax(a) == np.argmax(b))}
