"""Class-token numerics (CPU, numpy): matchmaking prior pi over opponent classes, tempered opponent score,
read-outs, ladder table, Laplace score and split-half ICC. Classes are 0..9 in metrics.LEVELS order
(0 = D ... 9 = 6D); kyu = 0-3, dan = 4-9."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import m1

K = 10
N_KYU = 4                                                  # classes 0-3 are kyu
RHO_PROFILE = np.round(np.arange(0, 0.3001, 0.05), 10)
GRID_RHO = np.arange(0, 0.305, 0.005)
GRID_KAPPA = np.linspace(-1, 1, 21)


def _neighbour_weights(rho, kappa, hd, own_black):
    """Unnormalised weights (len(hd), 10, 3) over opponent class c-1, c, c+1 of own class c (missing ones 0).
    rho: scalar or (len(hd), 10) per-row rho."""
    hd = np.asarray(hd) == 1
    blk = np.asarray(own_black, bool)
    rho = np.broadcast_to(np.asarray(rho, float), (len(hd), K)) if np.ndim(rho) < 2 else rho
    k = np.where(hd, kappa, 0.0)
    k = np.where(blk, k, -k)                               # own Black: upper neighbour up-weighted; White mirrored
    w = np.empty((len(hd), K, 3))
    w[..., 0] = rho * (1 - k)[:, None]
    w[..., 1] = 1 - 2 * rho
    w[..., 2] = rho * (1 + k)[:, None]
    w[:, 0, 0] = 0.0
    w[:, K - 1, 2] = 0.0
    return w


def _rho_rows(rho_kyu, rho_dan):
    r = np.empty(K)
    r[:N_KYU], r[N_KYU:] = rho_kyu, rho_dan
    return r


def pi_rows(rho_kyu, rho_dan, kappa, hd, own_black):
    """(G,10,10) matchmaking prior, row c = pi(o | c); see module spec (HD0 symmetric, HD1 shifted by kappa)."""
    hd = np.asarray(hd)
    w = _neighbour_weights(_rho_rows(rho_kyu, rho_dan)[None, :], kappa, hd, own_black)
    w = w / w.sum(2, keepdims=True)
    pi = np.zeros((len(hd), K, K))
    c = np.arange(K)
    for j, d in enumerate((-1, 0, 1)):
        ok = (c + d >= 0) & (c + d < K)
        pi[:, c[ok], c[ok] + d] = w[:, c[ok], j]
    return pi


def tempered_opp(L_opp, pi, t):
    """(G,10): (1/t) logsumexp_o(log pi(o|c) + t L_opp(o)), per own class c."""
    a = t * np.asarray(L_opp, float)[:, None, :]
    return logsumexp(a, b=pi, axis=2) / t


def posterior_opp(L_opp, c, pi, t):
    """(G,10) E-step q_g(o) proportional to pi(o|c_g) exp(t L_opp_g(o))."""
    c = np.asarray(c, int)
    p = pi[np.arange(len(c)), c]
    with np.errstate(divide='ignore'):
        lq = np.log(p) + t * np.asarray(L_opp, float)           # -inf off the support of pi
    return np.exp(lq - logsumexp(lq, axis=1, keepdims=True))


def _game_ll(A, w):
    """log sum_o pi(o) exp(a(o)) per game from neighbour logits A (G,3) and unnormalised weights w (G,3)."""
    return logsumexp(A, b=w, axis=1) - np.log(w.sum(1))


def fit_rho_kappa(L_opp, c, hd, own_black, t, grid_rho=GRID_RHO, grid_kappa=GRID_KAPPA):
    """Maximise sum_g log sum_o pi(o|c_g) exp(t L_opp_g(o)) over (rho_kyu, rho_dan, kappa). Band-separable: for
    each kappa the kyu games depend on rho_kyu only and the dan games on rho_dan only. Returns rho_kyu, rho_dan,
    kappa, loglik and profile = dict(rho=..., kyu=..., dan=...): per-band log-lik over rho in {0, 0.05..0.3}
    maximised over the shared kappa and the other band's rho (full grid)."""
    c = np.asarray(c, int)
    hd = np.asarray(hd)
    blk = np.asarray(own_black, bool)
    a = t * np.asarray(L_opp, float)
    G = len(c)
    pad = np.concatenate([np.zeros((G, 1)), a, np.zeros((G, 1))], 1)           # classes -1 and 10 never weighted
    A = np.stack([pad[np.arange(G), c], pad[np.arange(G), c + 1], pad[np.arange(G), c + 2]], 1)
    bands = (c < N_KYU, c >= N_KYU)
    sgn = np.where(hd == 1, np.where(blk, 1.0, -1.0), 0.0)
    miss_lo, miss_hi = c == 0, c == K - 1

    def band_ll(rho, kappa, m):
        s = kappa * sgn[m]
        w = np.stack([rho * (1 - s), np.full(m.sum(), 1 - 2 * rho), rho * (1 + s)], 1)
        w[miss_lo[m], 0] = 0.0
        w[miss_hi[m], 2] = 0.0
        return _game_ll(A[m], w).sum()

    def ll_at(rhos, kappa, m):
        return np.array([band_ll(r, kappa, m) if m.any() else 0.0 for r in rhos])

    best = None
    stats = []                                             # per kappa: (kyu at profile rhos, dan at profile rhos, kyu max, dan max)
    for kappa in grid_kappa:
        res = [ll_at(grid_rho, kappa, m) for m in bands]
        stats.append((ll_at(RHO_PROFILE, kappa, bands[0]), ll_at(RHO_PROFILE, kappa, bands[1]), res[0].max(), res[1].max()))
        tot = res[0].max() + res[1].max()
        key = (tot, -abs(kappa))                         # ties (kappa unidentified): prefer kappa closest to 0
        if best is None or key > best[0]:
            best = (key, kappa, [grid_rho[r.argmax()] for r in res])
    _, kappa, (rk, rd) = best
    # true profile likelihood: per band rho, maximise over the shared kappa and the other band's rho (full grid)
    prof = {'rho': RHO_PROFILE.copy(),
            'kyu': np.max([k_[0] + k_[3] for k_ in stats], axis=0),
            'dan': np.max([k_[1] + k_[2] for k_ in stats], axis=0)}
    ll = ll_at([rk], kappa, bands[0])[0] + ll_at([rd], kappa, bands[1])[0]
    return dict(rho_kyu=float(rk), rho_dan=float(rd), kappa=float(kappa), loglik=float(ll), profile=prof)


def _centre_pair(tot, n):
    c = tot - tot.mean(1, keepdims=True)
    return np.concatenate([c, c / np.maximum(n, 1)[:, None]], 1)


def _sum_by_query(X, game_index):
    return np.stack([X[np.asarray(ix, np.int64)].sum(0) for ix in game_index]) if len(game_index) else np.zeros((0,) + X.shape[1:])


def readout_post(sums, idx, mode, pi_args=None, t=None):
    """Per query joint class score centred over the 10 classes, as sums `post_csum_<c>` and per-move means
    `post_cmean_<c>` (divided by the query's own_n + opp_n). Mode '1b': sum own_sum_tok<c> + sum_g
    tempered_opp_g(c) with pi (pi_args: dict rho_kyu, rho_dan, kappa, hd, own_black, per row of `sums`) and t.
    Mode '1a': sum own_sum_tok<c> + sum opp_sum_tok<c> (y-token opponent sums), no pi."""
    cols = lambda s: sums[[f'{s}_sum_tok{c}' for c in range(K)]].to_numpy(float)
    own, opp = cols('own'), cols('opp')
    if mode == '1a':
        per_game = own + opp
    elif mode == '1b':
        pi = pi_rows(pi_args['rho_kyu'], pi_args['rho_dan'], pi_args['kappa'], pi_args['hd'], pi_args['own_black'])
        per_game = own + tempered_opp(opp, pi, t)
    else:
        raise ValueError(f"mode must be '1a' or '1b', got {mode!r}")
    tot = _sum_by_query(per_game, idx)
    n = _sum_by_query((sums['own_n'] + sums['opp_n']).to_numpy(float)[:, None], idx)[:, 0]
    names = [f'post_{k}_{c}' for k in ('csum', 'cmean') for c in range(K)]
    return pd.DataFrame(_centre_pair(tot, n), columns=names)


def drop_bad_queries(game_keys, bad):
    """Boolean keep mask over queries: False if the query (a tuple of its game keys) or any of its game keys is
    in `bad`. Apply the one mask to both arms of a paired comparison."""
    def ok(ks):
        if ks in bad if isinstance(ks, tuple) else False:
            return False
        return not any(k in bad for k in ks)
    return np.array([ok(ks) for ks in game_keys], bool)


def fit_pca(curves, k=3):
    """(10,k) orthonormal basis: top-k principal directions of the class-centred curves (N,10). Sign fixed so
    the largest-magnitude loading of each component is positive."""
    X = np.asarray(curves, float)
    X = X - X.mean(1, keepdims=True)
    X = X - X.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    B = vt[:k].T.copy()
    s = np.sign(B[np.abs(B).argmax(0), np.arange(B.shape[1])])
    return B * np.where(s == 0, 1, s)


def readout_pca(sums, idx, basis):
    """4k columns `pca_<own|opp>_<csum|cmean>_<j>`: the m1 per-query centred curves projected on `basis`."""
    cur = m1.query_curves(sums, idx)
    k = basis.shape[1]
    out = {}
    for s in m1.SIDES:
        for kind in ('csum', 'cmean'):
            X = cur[[c for c in cur.columns if c.startswith(f'{s}_{kind}_')]].to_numpy()
            P = X @ basis
            for j in range(k):
                out[f'pca_{s}_{kind}_{j}'] = P[:, j]
    return pd.DataFrame(out)


def ladder_table(own_sum, own_n, y):
    """(10,10): row c = mean over class-c players of per-move own log p under token c' (nan if no players)."""
    per = np.asarray(own_sum, float) / np.maximum(np.asarray(own_n, float), 1)[:, None]
    y = np.asarray(y, int)
    return np.stack([per[y == c].mean(0) if (y == c).any() else np.full(per.shape[1], np.nan) for c in range(K)])


def diag_dominant(table):
    return bool((np.argmax(table, 1) == np.arange(len(table))).all())


def laplace_score(L0, g, H):
    """(Q,10) = L0 + 1/2 g^T (H+I)^-1 g - 1/2 log det(H+I)."""
    k = g.shape[-1]
    B = H + np.eye(k)
    sign, logdet = np.linalg.slogdet(B)
    if (sign <= 0).any():
        raise ValueError('H + I is not positive definite')
    sol = np.linalg.solve(B, g[..., None])[..., 0]
    return L0 + 0.5 * (g * sol).sum(-1) - 0.5 * logdet


def style_features(L0, g, H, n_moves):
    """Per query, laplace_score over the token columns (10 classes, or the 4 profiles in the E1-failed mode)
    centred over the columns, as `style_csum_<c>` and per-move `style_cmean_<c>`. Inputs (Q, T), (Q, T, k),
    (Q, T, k, k), (Q,) are already summed over the query's games (g and H add across games; the N(0, I) prior
    enters once per query, inside laplace_score)."""
    s = laplace_score(np.asarray(L0, float), np.asarray(g, float), np.asarray(H, float))
    names = [f'style_{k}_{c}' for k in ('csum', 'cmean') for c in range(s.shape[1])]
    return pd.DataFrame(_centre_pair(s, np.asarray(n_moves, float)), columns=names)


def _resid(e, y):
    r = np.asarray(e, float).copy()
    for c in np.unique(y):
        r[y == c] -= r[y == c].mean()
    return r


def _icc(e1, e2, y):
    a, b = _resid(e1, y), _resid(e2, y)
    d = a.std() * b.std()
    return float((a * b).mean() / d) if d > 0 else 0.0


def _boot_idx(P, n_boot, rng):
    g = np.random.default_rng(rng)
    return g.integers(0, P, (n_boot, P))


def split_half_icc(e1, e2, y, n_boot=1000, rng=0, idx=None):
    """Pearson across halves of the residuals after class means; bootstrap over players (`idx`: optional
    (n_boot, P) resample indices, else drawn from `rng`, a seed or Generator)."""
    e1, e2, y = np.asarray(e1, float), np.asarray(e2, float), np.asarray(y)
    if idx is None:
        idx = _boot_idx(len(y), n_boot, rng)
    boot = np.array([_icc(e1[i], e2[i], y[i]) for i in idx])
    return dict(icc=_icc(e1, e2, y), ci95=(float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))), boot=boot)


def icc_diff(a, b, y, n_boot=1000, rng=0):
    """ICC(a) - ICC(b) with a = (e1, e2), b = (e1, e2) the two evidence sets over the same players (same order,
    classes y), both ICCs computed on identical player resamples inside this call. Returns mean, ci95, boot."""
    y = np.asarray(y)
    idx = _boot_idx(len(y), n_boot, rng)
    ra = split_half_icc(a[0], a[1], y, idx=idx)
    rb = split_half_icc(b[0], b[1], y, idx=idx)
    d = ra['boot'] - rb['boot']
    return dict(mean=float(ra['icc'] - rb['icc']), ci95=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))), boot=d)


def _softmax_fit(X, y, ncls, lam):
    n, d = X.shape
    Y = np.eye(ncls)[y]

    def f(w):
        W = w.reshape(d + 1, ncls)
        Z = X @ W[:-1] + W[-1]
        lz = logsumexp(Z, axis=1, keepdims=True)
        P = np.exp(Z - lz)
        loss = -(Y * (Z - lz)).sum() / n + 0.5 * lam * (W[:-1] ** 2).sum()
        R = (P - Y) / n
        G = np.vstack([X.T @ R + lam * W[:-1], R.sum(0)])
        return loss, G.ravel()

    return minimize(f, np.zeros((d + 1) * ncls), jac=True, method='L-BFGS-B').x.reshape(d + 1, ncls)


def probe_accuracy(s, y, folds, lam=1e-3):
    """Cross-validated (by `folds`, a per-row fold id) accuracy of a multinomial logistic on standardised s."""
    s, y, folds = np.asarray(s, float), np.asarray(y, int), np.asarray(folds)
    ncls = int(y.max()) + 1
    hit = 0
    for f in np.unique(folds):
        te = folds == f
        mu, sd = s[~te].mean(0), s[~te].std(0) + 1e-12
        W = _softmax_fit((s[~te] - mu) / sd, y[~te], ncls, lam)
        pred = (((s[te] - mu) / sd) @ W[:-1] + W[-1]).argmax(1)
        hit += (pred == y[te]).sum()
    return float(hit / len(y))


def chance_level(y):
    """Max class share, the probe's chance level."""
    return float(np.bincount(np.asarray(y, int)).max() / len(y))


# ---------- one feature builder for the token / style component (subset head refit and test prediction) ----------

PRIMARIES = ('tok_post', 'tok_pca')
SUM_PREFIXES = ('own_sum_', 'opp_sum_')


def to_step1(sums):
    """Sums and counts scaled to step 1 by the frame's `step` column (absent: already step 1); `step` kept."""
    s = sums.copy()
    if 'step' in s:
        k = s['step'].to_numpy(float)
        cols = [c for c in s.columns if c.startswith(SUM_PREFIXES)] + ['own_n', 'opp_n']
        s[cols] = s[cols].to_numpy(float) * k[:, None]
    return s


def readout_params(tok, primary, basis=None):
    """What a saved token head needs to rebuild its read-out: primary (tok_post | tok_pca), the tokens' stage, t,
    rho_kyu, rho_dan, kappa (eval_tokens.load_tokens dict) and the PCA basis (10, k) for tok_pca."""
    if primary not in PRIMARIES:
        raise ValueError(f'primary must be one of {PRIMARIES}, got {primary!r}')
    if primary == 'tok_pca' and basis is None:
        raise ValueError('tok_pca needs its PCA basis')
    return dict(primary=primary, stage=str(tok['stage']), t=float(tok['t']), rho_kyu=float(tok['rho_kyu']),
                rho_dan=float(tok['rho_dan']), kappa=float(tok['kappa']),
                basis=None if basis is None else np.asarray(basis, float).copy())


def style_query_features(scores, game_keys):
    """style_features of each query (a tuple of game keys) from style.load_scores arrays (game_key, L0, g, H, own_n)."""
    from . import style as st
    keys = pd.Series(np.asarray(scores['game_key']).astype(str)).drop_duplicates()
    idx = m1.query_index(list(game_keys), keys.to_numpy())
    sub = {k: np.asarray(scores[k])[keys.index.to_numpy()] for k in ('L0', 'g', 'H', 'own_n')}
    q = st.query_sums(sub, idx)
    return style_features(q['L0'], q['g'], q['H'], q['own_n'])


def query_features(sums, game_keys, readout, style=None):
    """Token-component query features: the primary read-out of `readout` (readout_params) over per-game token sums
    `sums` (game_key, own/opp_sum_tok<c>, own_n, opp_n, hd, own_black; scaled to step 1 here by a `step` column),
    plus style_query_features when `style` scores are given. game_keys: one tuple of game keys per query, all
    present in `sums` (and `style`). The one builder used by eval_subset_tokens (head refit) and predict_rank."""
    s = to_step1(sums).drop(columns=['step'], errors='ignore')
    s = s.drop_duplicates('game_key').reset_index(drop=True)
    idx = m1.query_index(list(game_keys), s.game_key)
    if readout['primary'] == 'tok_post':
        pa = None
        if readout['stage'] == '1b':
            pa = dict(rho_kyu=readout['rho_kyu'], rho_dan=readout['rho_dan'], kappa=readout['kappa'],
                      hd=s['hd'].to_numpy(), own_black=s['own_black'].to_numpy())
        F = readout_post(s, idx, readout['stage'], pa, readout['t'])
    elif readout['primary'] == 'tok_pca':
        F = readout_pca(s, idx, readout['basis'])
    else:
        raise ValueError(f"unknown primary {readout['primary']!r}")
    if style is not None:
        F = pd.concat([F, style_query_features(style, game_keys)], axis=1)
    return F
