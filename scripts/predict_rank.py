"""One command for a rank-prediction test set.

  python scripts/predict_rank.py --tests <dir> --weights <rank_head.pkl or URL> --out submission_rank.csv
         [--cache DIR] [--limit-queries N] [--workers W] [--device cuda] [--ckpt PATH] [--refresh-head]
         [--rows DIR [--extra drift.parquet]] [--token-sums SUMS[,STYLE]] [--aen-vectors GV.parquet]

--rows DIR: read each test game's A-format row from DIR (scripts/v2_to_a.py on the v2 store of the test spec of
scripts/make_test_spec.py, game_key <question_id>|<i>) instead of extracting; a game without a row counts as bad.

--extra F[,F]: per-game column files of the test games (e.g. scripts/drift_cols.py or scripts/end_cols.py on the
test v2 store), joined to the --rows rows by game_key as train_rank.py refit --extra joined them (a game missing from
a file gets NaN). An m1 head refit with --m1-end needs the end file here.
--token-sums SUMS[,STYLE]: for a head with an `m1_tok` component (train_rank.py stack-head --token-head): SUMS is
scripts/score_tokens.py's sums.parquet (or its directory) of the test games' step-1 cache, STYLE optionally
score_style.py's directory; both keyed by game_key <question_id>|<i>. The component's features are rebuilt with
tokenhead.query_features (the builder of the head's refit) from the query's games present in SUMS (and STYLE); a
Every query game with a usable row must have token sums (and style scores, when the component uses style): a gap
raises unless --allow-missing-token-sums, which logs each short query and proceeds; a partially covered query is
scored from the games it has, and a query with no token sums at all takes the stack's row-only stacker
(`row_only_model`, saved by train_rank.py stack-head --token-oof; an error if the head has none). A WARNING is
logged when the test tokens' t differs from the t the m1_tok head's features were built with.

--aen-vectors GV: for a blend / stack head with an `aen` component (scripts/train_aen.py head): GV is
train_aen.py test's game-vector file of the test games (game_key <question_id>|<i>). Its model_set_id must equal the
component's (else ValueError). Per query, aicup.aen.query_logits over the query's games present in GV (mean over the
models). A query game without a vector raises unless --allow-missing-aen-vectors (then logged; a query with none of
its games gets a uniform row, which in a blend is not a no-op: it tempers the other components). An aen head is only
used as a component.

<dir> holds rank_prediction_test_{public,private}.csv. Output: question_id,pred_rank, public rows then
private rows, one row per query (format of sample_submission_rank.csv).
Per query, HumanSL features of its games are cached in <cache>/<question_id>.npz (default <out>.cache),
keyed by the games, profiles, ply step, extraction code version and checkpoint hash; the head is not part
of the key, so a new head file needs no re-extraction. Rerunning resumes from the cache.
Head kinds: format-1 A heads (ridge, lgb, per-size) get aggregate.query_matrix features; an `m1` head gets the
M1 likelihood curves (aicup.m1) of the same cached game rows (plus HD / end means for m1_hd / m1_end heads), which needs each game's move count and colour:
stored in the cache since M1, rebuilt from the SGFs for older cache files without a bad game (others re-extracted).
A `blend` or `stack` head (train_rank.py blend / stack-head) embeds component A / m1 heads of the same profiles and
ply step: each component's class probabilities come from its own path above (uniform for a query it cannot score;
a no-op only in a blend: in a stack a uniform component is an input the stacker never saw), then the head combines them (blend: P proportional to prod P_i^w_i after clipping to 1e-6; stack: the fitted
multinomial logistic on their log-probabilities and log n) before the same expected-score decoding.
A head file is a pickle: only load files you trust. A URL is downloaded once into the cache directory.

Torch and humansl.load are imported inside main(): spawn workers re-import this module.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aicup import aggregate, endgame, extract, m1, tokenhead as th  # noqa: E402
from aicup.metrics import LEVELS, expected_score_decode  # noqa: E402
from aicup.sgf import hd_value, parse  # noqa: E402

GROUPS = ('public', 'private')
TOKEN_KIND = 'm1_tok'
AEN_KIND = 'aen'


def read_queries(tests, limit=None):
    """[(question_id, [(sgf, color), ...])] for public then private (file order); ValueError on missing
    files, columns or bad num_games."""
    out = []
    for g in GROUPS:
        path = f'{tests}/rank_prediction_test_{g}.csv'
        if not os.path.exists(path):
            raise FileNotFoundError(f'missing test file: {path}')
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not {'question_id', 'num_games'} <= set(df.columns):
            raise ValueError(f'{path}: needs columns question_id and num_games')
        n = pd.to_numeric(df.num_games, errors='coerce')
        if n.isna().any() or (n < 1).any() or (n > 20).any():
            raise ValueError(f'{path}: num_games must be 1..20')
        n = n.astype(int)
        need = [f'{p}_{i}' for i in range(1, int(n.max()) + 1) for p in ('sgf', 'color')]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f'{path}: missing column(s) {missing[:4]}')
        for r, k in zip(df.to_dict('records'), n):
            out.append((r['question_id'], [(r[f'sgf_{i}'], r[f'color_{i}']) for i in range(1, k + 1)]))
    ids = [q for q, _ in out]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r'[\w.-]+', q) for q in ids):
        raise ValueError('question_id must be unique and made of letters, digits, _ . -')
    return out[:limit] if limit else out


def query_key(games, names, step, ckpt_id):
    blob = json.dumps([extract.CODE_VERSION, list(names), int(step), ckpt_id,
                       [[hashlib.sha1(str(s).encode()).hexdigest(), c] for s, c in games]])
    return hashlib.sha256(blob.encode()).hexdigest()


def load_cached(path, key):
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z['key']) != key:
                return None
            d = {k: z[k] for k in ('cols', 'G', 'hd', 'n_bad')}
            d.update({k: z[k] for k in ('n_moves', 'color') if k in z.files})     # absent in pre-M1 cache files
            return d
    except Exception:                      # missing, truncated or foreign file: recompute
        return None


def save_cached(path, key, cols, G, hd, n_bad, n_moves, color):
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, key=np.array(key), cols=np.array(cols), G=np.asarray(G, float).reshape(len(G), len(cols)),
                 hd=np.asarray(hd, np.int64), n_bad=np.array(n_bad), n_moves=np.asarray(n_moves, np.int64),
                 color=np.asarray(color, dtype='<U1'))
    os.replace(tmp, path)


def fetch_head(weights, cache, refresh=False):
    """Local path of the head file: `weights` itself, or the download of a URL (done once; `refresh`
    downloads it again)."""
    if not re.match(r'https?://', weights):
        return weights
    dest = os.path.join(cache, f'head-{hashlib.sha1(weights.encode()).hexdigest()[:10]}.pkl')
    if refresh or not os.path.exists(dest):
        import urllib.request
        urllib.request.urlretrieve(weights, dest + '.part')
        os.replace(dest + '.part', dest)
    return dest


def game_records(chunk):
    """Spec records (game_key `<question_id>|<i>`, i from 0 in file order, own_color, hd, sgf) of the queries'
    games, and per query the count of games left out as bad (empty SGF or a colour other than B / W)."""
    recs, n_bad = [], {q: 0 for q, _ in chunk}
    for q, games in chunk:
        for i, (s, c) in enumerate(games):
            if not isinstance(s, str) or not s.strip() or c not in ('B', 'W'):
                n_bad[q] += 1
            else:
                recs.append({'game_key': f'{q}|{i}', 'own_color': c, 'hd': hd_value(s), 'sgf': s})
    return recs, n_bad


def spec_of_tests(tests):
    """Games spec of every test game for extract_v2.py, in the column layout of runs/rank_full/games.parquet plus
    `pool` (public / private): player_id = question_id, split 'test', table '' / game_idx -1 / rank '' / fold -1 as
    placeholders. Games game_records leaves out as bad are not listed (predict --rows counts them as bad)."""
    queries = read_queries(tests)
    public = set(pd.read_csv(f'{tests}/rank_prediction_test_public.csv', dtype=str, keep_default_na=False).question_id)
    recs, _ = game_records(queries)
    df = pd.DataFrame(recs, columns=['game_key', 'own_color', 'hd', 'sgf'])
    qid = df.game_key.str.rsplit('|', n=1).str[0]
    df = df.assign(table='', game_idx=-1, player_id=qid, rank='', fold=-1, split='test',
                   pool=np.where(qid.isin(public), 'public', 'private'))
    df['hd'] = df['hd'].astype(np.int64)
    return df[['table', 'game_idx', 'game_key', 'own_color', 'hd', 'player_id', 'rank', 'fold', 'split', 'sgf', 'pool']]


def load_rows(rows_dir, queries, names, step, log=print, extra=()):
    """Cached-data dicts (as load_cached gives) of every query from A-format per-game rows (v2_to_a of the test v2
    store, game_key `<question_id>|<i>`): the query's rows in game order; a game without a row counts as bad.
    ValueError unless the rows' manifest has the head's profiles and ply step, or when a row's colour or hd is not
    the test file's."""
    with open(os.path.join(rows_dir, 'manifest.json')) as f:
        man = json.load(f)
    if int(man['ply_step']) != int(step) or list(man['profiles']) != list(names):
        raise ValueError(f'{rows_dir}: rows of profiles {man["profiles"]}, ply step {man["ply_step"]}; the head needs '
                         f'{list(names)}, ply step {step}')
    rows = aggregate.load_shards(rows_dir)
    cols = all_columns(names)
    if extra:
        if f'{ROOT}/scripts' not in sys.path:
            sys.path.insert(0, f'{ROOT}/scripts')
        from train_rank import join_extra
        rows = join_extra(rows, extra)
        from train_rank import check_end_coverage
        check_end_coverage(rows, log)
        cols = cols + [c for p in extra for c in pd.read_parquet(p).columns if c != 'game_key']
    missing = [c for c in cols if c not in rows]
    if missing:
        raise ValueError(f'{rows_dir}: rows lack columns {missing[:3]}')
    at = pd.Series(np.arange(len(rows)), index=rows.game_key)
    G, hd = rows[cols].to_numpy(float), rows['hd'].to_numpy(np.int64)
    n_moves, color = rows['n_moves'].to_numpy(np.int64), rows['own_color'].to_numpy().astype('<U1')
    data, lost = {}, 0
    for q, games in queries:
        idx, want = [], []
        for i, (s, c) in enumerate(games):
            k = f'{q}|{i}'
            if k in at.index:
                idx.append(int(at[k]))
                want.append((c, hd_value(s)))
        idx = np.array(idx, np.int64)
        if len(idx) and (list(color[idx]) != [c for c, _ in want] or list(hd[idx]) != [h for _, h in want]):
            raise ValueError(f'{rows_dir}: query {q}: own colour or hd of the rows differ from the test file')
        lost += len(games) - len(idx)
        data[q] = {'cols': np.array(cols), 'G': G[idx].reshape(len(idx), len(cols)), 'hd': hd[idx],
                   'n_bad': np.array(len(games) - len(idx)), 'n_moves': n_moves[idx], 'color': color[idx]}
    log(f'rows {rows_dir}: {len(rows)} games, {lost} query games without a row (bad or not extracted)')
    return data


def extract_chunk(chunk, names, step, model, workers, feature_iter):
    """Game features of several queries in one feature_iter call (one process pool, not one per query).
    Returns {question_id: (G, hd, n_bad, n_moves, color)} with G in `all_columns(names)` order, usable games only."""
    cols = all_columns(names)
    recs, n_bad = game_records(chunk)
    got = {q: [] for q, _ in chunk}
    t0, evals = time.time(), 0
    if recs:
        rows, bad = extract.extract_games(pd.DataFrame(recs), names, extract.profile_rows(names), step, model, {},
                                          workers, feature_iter)
        for key, _ in bad:
            n_bad[key.rsplit('|', 1)[0]] += 1
        for r in rows:
            q, i = r['game_key'].rsplit('|', 1)
            got[q].append((int(i), r))
            evals += r['n_plies'] * len(names)
    out = {}
    for q, rs in got.items():
        rs = [r for _, r in sorted(rs, key=lambda t: t[0])]
        out[q] = (np.array([[r[c] for c in cols] for r in rs], float).reshape(len(rs), len(cols)),
                  np.array([r['hd'] for r in rs], np.int64), n_bad[q],
                  np.array([r['n_moves'] for r in rs], np.int64), np.array([r['own_color'] for r in rs], '<U1'))
    return out, evals, time.time() - t0


def all_columns(names):
    """Every per-game feature column of the profiles, sorted (what game_row produces)."""
    row = extract.game_row(np.zeros((1, len(names))), [0], [True], True, list(names))
    return aggregate.game_columns(pd.DataFrame([row]))


def ckpt_identity(path):
    """Cache-key identity of the checkpoint. The standard file name is the one scripts/fetch_katago.sh
    installed: its pinned CKPT_SHA (read from that script, the only place it is written) stands for the
    file, because the installed file is migrated and no longer hashes to it. Any other file is hashed."""
    from aicup import humansl
    if os.path.basename(path) == os.path.basename(humansl.CKPT):
        with open(f'{ROOT}/scripts/fetch_katago.sh') as f:
            m = re.search(r'^CKPT_SHA=([0-9a-f]{64})\s*$', f.read(), re.M)
        if m:
            return m.group(1)
    return extract._sha256(path)


def m1_sums(rows, names, step, qids, idx, log):
    """m1.game_sums of all cached game rows; when it refuses, each game is tried alone and the ones it refuses
    are dropped (question_id, game and reason printed). Returns (sums, ok mask over rows)."""
    try:
        return m1.game_sums(rows, names, step), np.ones(len(rows), bool)
    except ValueError:
        pass
    ok = np.ones(len(rows), bool)
    for q, ix in zip(qids, idx):
        for k, r in enumerate(ix):
            try:
                m1.game_sums(rows.iloc[[r]], names, step)
            except ValueError as e:
                ok[r] = False
                log(f'm1: query {q}, usable game {k + 1}: dropped ({e})')
    sums = m1.game_sums(rows[ok], names, step).reindex(rows.index).fillna(0.0)
    return sums, ok


COMBINED = ('blend', 'stack')       # heads that combine the class probabilities of embedded component heads


def load_token_sums(spec):
    """{sums, style} of --token-sums SUMS[,STYLE]: the score_tokens sums frame (file or directory) and the optional
    style.load_scores dict."""
    path, _, sty = spec.partition(',')
    if os.path.isdir(path):
        path = os.path.join(path, 'sums.parquet')
    sums = pd.read_parquet(path)
    if sums.game_key.duplicated().any():
        raise ValueError(f'{path}: duplicate game_key')
    style = None
    if sty:
        from aicup import style as st
        style = st.load_scores(sty)
    return dict(sums=sums, style=style)


def token_keys(head, queries, tok):
    """Per query the tuple of its games <question_id>|<i> found in the token sums (and style scores when the m1_tok
    head uses style), and {game_key: (hd, own_black)} from the test file."""
    if tok is None:
        raise ValueError('the head has an m1_tok component: give --token-sums')
    have = set(tok['sums'].game_key)
    if head.get('style'):
        if tok.get('style') is None:
            raise ValueError('the m1_tok component uses style columns: give --token-sums SUMS,STYLE')
        have &= set(map(str, tok['style']['game_key']))
    keys, info = [], {}
    for q, games in queries:
        ks = []
        for i, (s, c) in enumerate(games):
            k = f'{q}|{i}'
            if k in have and isinstance(s, str) and c in ('B', 'W'):
                ks.append(k)
                info[k] = (hd_value(s), c == 'B')
        keys.append(tuple(ks))
    return keys, info


def token_probs(head, queries, tok, log):
    """(ok, P) of an m1_tok head: per query its games found by token_keys, with hd and own colour from the test
    file, through tokenhead.query_features."""
    ft = head.get('feature_t')
    if ft is not None and not np.isclose(ft, head['readout']['t']).all():
        log(f"WARNING: the test tokens' t {head['readout']['t']} differs from the t of the m1_tok head's features "
            f"{ft}: the read-out scale shifts")
    sums = tok['sums'] if tok is not None else None
    all_keys, info = token_keys(head, queries, tok)
    P = np.full((len(queries), len(LEVELS)), 1.0 / len(LEVELS))
    ok = np.zeros(len(queries), bool)
    use = [j for j, k in enumerate(all_keys) if k]
    keys = [all_keys[j] for j in use]
    lost = sum(len(g) for _, g in queries) - sum(map(len, keys))
    log(f'm1_tok: {len(use)}/{len(queries)} queries scored from token sums, {lost} query games without sums')
    if use:
        fr = sums[sums.game_key.isin(info)].reset_index(drop=True)
        fr['hd'] = fr.game_key.map(lambda k: info[k][0]).astype(np.int64)
        fr['own_black'] = fr.game_key.map(lambda k: info[k][1]).astype(bool)
        F = th.query_features(fr, keys, head['readout'], style=tok.get('style') if head.get('style') else None)
        P[use] = head['model'].predict_proba(F[head['names']])
        ok[use] = True
    return ok, P


def load_aen_vectors(path, heads):
    """The game-vector frame; ValueError unless its model_set_id equals that of every aen head in `heads`."""
    gv = pd.read_parquet(path)
    got = set(map(str, gv['model_set_id'].unique())) if 'model_set_id' in gv else set()
    for h in heads:
        if got != {str(h['model_set_id'])}:
            raise ValueError(f'{path}: model_set_id {sorted(got)} differs from the aen head\'s {h["model_set_id"]}')
    if gv.game_key.duplicated().any():
        raise ValueError(f'{path}: duplicate game_key')
    return gv


def aen_probs(head, queries, gv, log, allow_missing=False):
    """(ok, P) of an aen head: per query the games <question_id>|<i> found in gv, through aen.query_logits.
    ValueError when a query game has no vector, unless allow_missing."""
    from aicup import aen
    keys = [tuple(f'{q}|{i}' for i in range(len(g))) for q, g in queries]
    have = set(gv.game_key)
    lost = sum(k not in have for ks in keys for k in ks)
    if lost and not allow_missing:
        eg = [k for ks in keys for k in ks if k not in have][:3]
        raise ValueError(f'{lost} query games have no AEN vector, e.g. {eg}: rerun train_aen.py test on the test store, '
                         f'or pass --allow-missing-aen-vectors')
    L = aen.query_logits(gv, keys, head['params'])
    ok = ~np.isnan(L).any(1)
    log(f'aen: {int(ok.sum())}/{len(queries)} queries scored from game vectors, {lost} query games without vectors')
    return ok, aen.probs(L)


def head_probs(head, data, queries, cols_all, names, log, tok=None, gv=None, allow_missing_aen=False):
    """Class probabilities of one format-1 A head or m1 head for every query from the cached game rows (an m1_tok
    head: from the token sums `tok`, see token_probs).
    Returns (ok, P): ok marks queries it could score (a usable game; for m1 one that game_sums accepts), P (q, 10)
    is uniform elsewhere (in a log-linear blend it tempers the other components; in a stack it is an unseen input)."""
    if head.get('kind') == TOKEN_KIND:
        return token_probs(head, queries, tok, log)
    if head.get('kind') == AEN_KIND:
        return aen_probs(head, queries, gv, log, allow_missing_aen)
    missing = [c for c in head['cols'] if c not in cols_all]
    if missing:
        raise ValueError(f'head needs game columns the profiles do not give: {missing[:3]}')
    pick = [cols_all.index(c) for c in head['cols']]
    P = np.full((len(queries), len(LEVELS)), 1.0 / len(LEVELS))
    ok = np.zeros(len(queries), bool)
    use = [i for i, (q, _) in enumerate(queries) if len(data[q]['G'])]
    X = None
    if use and head.get('kind') == 'm1':
        ds = [data[queries[i][0]] for i in use]
        rows = pd.DataFrame(np.concatenate([d['G'][:, pick] for d in ds]), columns=head['cols'])
        rows['n_moves'] = np.concatenate([d['n_moves'] for d in ds])
        rows['own_color'] = np.concatenate([d['color'] for d in ds])
        ends = np.cumsum([len(d['G']) for d in ds])
        idx = [np.arange(e - len(d['G']), e) for e, d in zip(ends, ds)]
        sums, good = m1_sums(rows, names, head['ply_step'], [queries[i][0] for i in use], idx, log)
        keep = [j for j, ix in enumerate(idx) if good[ix].any()]          # a query with no usable game: fallback
        use = [use[j] for j in keep]
        if use:
            sel = [idx[j][good[idx[j]]] for j in keep]
            X = m1.query_curves(sums, sel)
            if head.get('m1_hd'):            # V14 handicap features over the same games (train_rank.m1_matrix hd=True)
                hd = np.concatenate([d['hd'] for d in ds])
                X = pd.concat([X, m1.query_hd(hd, rows['own_color'].to_numpy(), sel)], axis=1)
            if head.get('m1_end'):           # end group means over the same games (train_rank.m1_matrix end=True)
                X = pd.concat([X, pd.DataFrame(m1.query_end(rows[list(endgame.COLUMNS)].to_numpy(float), sel),
                                               columns=list(m1.END_NAMES))], axis=1)
            X = X[head['names']]
    elif use:
        X = aggregate.query_matrix([data[queries[i][0]]['G'][:, pick] for i in use],
                                   [data[queries[i][0]]['hd'] for i in use], head['cols'])[head['names']]
    if use:
        P[use] = head['model'].predict_proba(X)
        ok[use] = True
    return ok, P


def token_coverage(head, data, queries, tok, allow, log):
    """Positions of queries with usable games but no token sums at all (they need the row-only stacker). Raises,
    unless `allow`, when any query has fewer games with token sums (and style) than usable game rows."""
    tc = next(c for c in head['components'] if c.get('kind') == TOKEN_KIND)
    keys, _ = token_keys(tc, queries, tok)
    n_use = np.array([len(data[q]['G']) for q, _ in queries])
    n_tok = np.array([len(k) for k in keys])
    short = np.flatnonzero(n_tok < n_use)
    what = 'token sums' + (' and style scores' if tc.get('style') else '')
    if len(short) and not allow:
        eg = ', '.join(f'{queries[j][0]} ({n_tok[j]}/{n_use[j]})' for j in short[:5])
        raise ValueError(f'{len(short)} queries have usable games without {what}, e.g. {eg}: score those games, or '
                         f'pass --allow-missing-token-sums (partial queries scored from the rest, empty ones row-only)')
    for j in short:
        log(f'query {queries[j][0]}: {n_tok[j]} of {n_use[j]} usable games have {what}')
    zero = short[n_tok[short] == 0]
    if len(zero) and 'row_only_model' not in head:
        raise ValueError(f'{len(zero)} queries have no {what} and the stack head has no row-only stacker '
                         f'(row_only_model; rebuild it with train_rank.py stack-head --token-oof)')
    return zero


def run(tests, weights, out, cache, model_factory, ckpt_id, limit=None, workers=1, chunk=50, feature_iter=None,
        log=print, refresh_head=False, rows=None, token_sums=None, extra=None, allow_missing_token_sums=False,
        aen_vectors=None, allow_missing_aen_vectors=False):
    """rows: an A-format rows directory (load_rows): no extraction, no feature cache, the model is never loaded.
    extra: per-game column files joined to those rows (needs rows). token_sums: 'SUMS[,STYLE]' for m1_tok;
    allow_missing_token_sums: proceed (logged) when usable query games lack token sums, see the module docstring.
    aen_vectors: train_aen.py test's game vectors for an aen component."""
    queries = read_queries(tests, limit)
    os.makedirs(cache, exist_ok=True)
    head_path = fetch_head(weights, cache, refresh_head)
    head = aggregate.load_head(head_path)
    log(f'head {head_path}: kind {head.get("kind")}, sha256 {extract._sha256(head_path)}')
    names, step = head['profiles'], head['ply_step']
    extract.check_step(step)
    has_tok = head.get('kind') == TOKEN_KIND or any(c.get('kind') == TOKEN_KIND for c in head.get('components', ()))
    if token_sums is not None and not has_tok:
        raise ValueError('--token-sums given, but the head has no m1_tok component')
    if has_tok and token_sums is None:
        raise ValueError('the head has an m1_tok component: give --token-sums')
    if extra and rows is None:
        raise ValueError('--extra needs --rows')
    tok = load_token_sums(token_sums) if token_sums is not None else None
    if head.get('kind') == AEN_KIND:
        raise ValueError('an aen head is used only as a blend / stack component (train_rank.py blend)')
    aen_heads = [c for c in head.get('components', ()) if c.get('kind') == AEN_KIND]
    if aen_vectors is not None and not aen_heads:
        raise ValueError('--aen-vectors given, but the head has no aen component')
    if aen_heads and aen_vectors is None:
        raise ValueError('the head has an aen component: give --aen-vectors')
    gv = load_aen_vectors(aen_vectors, aen_heads) if aen_heads else None
    keys = {q: query_key(g, names, step, ckpt_id) for q, g in queries}
    if rows is not None:
        data = load_rows(rows, queries, names, step, log, extra=extra or ())
    else:
        data = {q: load_cached(f'{cache}/{q}.npz', keys[q]) for q, _ in queries}
    if rows is None and (head.get('kind') == 'm1' or any(c.get('kind') == 'm1' for c in head.get('components', ()))):
        for q, g in queries:
            d = data[q]
            if d is not None and 'n_moves' not in d:
                if int(d['n_bad']):              # which games were dropped is not stored: extract again
                    data[q] = None
                else:                            # every game usable: count and colour straight from the SGFs
                    d['n_moves'] = np.array([len(parse(s).moves) for s, _ in g], np.int64)
                    d['color'] = np.array([c for _, c in g], '<U1')
    todo = [(q, g) for q, g in queries if data[q] is None]
    log(f'{len(queries)} queries, {len(queries) - len(todo)} cached, {len(todo)} to extract '
        f'(profiles {",".join(names)}, ply step {step})')
    cols_all = all_columns(names)
    if extra:
        cols_all = [str(c) for c in next(iter(data.values()))['cols']] if data else cols_all
    if todo:
        model = model_factory()
        evals, secs = 0, 0.0
        for start in range(0, len(todo), chunk):
            part = todo[start:start + chunk]
            res, e, s = extract_chunk(part, names, step, model, workers, feature_iter)
            evals, secs = evals + e, secs + s
            for q, (G, hd, n_bad, n_moves, color) in res.items():
                save_cached(f'{cache}/{q}.npz', keys[q], cols_all, G, hd, n_bad, n_moves, color)
                data[q] = {'cols': np.array(cols_all), 'G': G, 'hd': hd, 'n_bad': np.array(n_bad),
                           'n_moves': n_moves, 'color': color}
            log(f'  {min(start + chunk, len(todo))}/{len(todo)} queries, {evals / max(secs, 1e-9):.0f} evals/s')
        log(f'extraction: {evals} evals in {secs:.0f}s = {evals / max(secs, 1e-9):.0f} evals/s')
    fallback = LEVELS[int(expected_score_decode(np.full((1, len(LEVELS)), 1.0 / len(LEVELS)))[0])]
    pred = [fallback] * len(queries)
    if head.get('kind') in COMBINED:
        parts = [head_probs(c, data, queries, cols_all, names, log, tok=tok, gv=gv,
                            allow_missing_aen=allow_missing_aen_vectors) for c in head['components']]
        ok = np.any([o for o, _ in parts], axis=0)
        n = np.array([len(data[q]['G']) for q, _ in queries])
        zero = token_coverage(head, data, queries, tok, allow_missing_token_sums, log) if has_tok else []
        P = head['model'].combine([P for _, P in parts], n) if len(queries) else np.zeros((0, len(LEVELS)))
        if len(zero):
            row = [p for c, (_, p) in zip(head['components'], parts) if c.get('kind') != TOKEN_KIND]   # aen in a token stack: unsupported
            P[zero] = head['row_only_model'].combine(row, n)[zero]
            log(f'{len(zero)} queries without token sums took the row-only stacker: '
                f'{[queries[j][0] for j in zero][:20]}')
    else:
        ok, P = head_probs(head, data, queries, cols_all, names, log, tok=tok)
    use = np.flatnonzero(ok)
    if len(use):
        for i, c in zip(use, expected_score_decode(P[use])):
            pred[i] = LEVELS[int(c)]
    sub = pd.DataFrame({'question_id': [q for q, _ in queries], 'pred_rank': pred})
    bad = sum(int(d['n_bad']) for d in data.values())
    log(f'{bad} bad games in {sum(int(d["n_bad"]) > 0 for d in data.values())} queries; '
        f'{len(queries) - len(use)} queries without a usable game got the fallback class {fallback}')
    sample = f'{tests}/sample_submission_rank.csv'
    if os.path.exists(sample) and not limit and pd.read_csv(sample).question_id.tolist() != sub.question_id.tolist():
        raise ValueError(f'question ids differ from {sample}')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sub.to_csv(f'{out}.tmp', index=False)
    os.replace(f'{out}.tmp', out)
    log(f'wrote {out} ({len(sub)} rows)')
    return sub


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tests', required=True)
    ap.add_argument('--weights', required=True, help='rank_head.pkl path or http(s) URL')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--limit-queries', type=int, default=None)
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument('--chunk', type=int, default=50, help='queries per feature-worker pool')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--refresh-head', action='store_true', help='download the head URL again')
    ap.add_argument('--rows', default=None, help='A-format rows directory (v2_to_a of the test v2 store): no extraction')
    ap.add_argument('--extra', default=None, help='per-game column parquet(s) joined to --rows (refit --extra)')
    ap.add_argument('--token-sums', default=None, help='SUMS[,STYLE]: score_tokens sums (+ score_style dir) of the '
                                                       'test games, for an m1_tok component')
    ap.add_argument('--aen-vectors', default=None, help='train_aen.py test game vectors, for an aen component')
    ap.add_argument('--allow-missing-aen-vectors', action='store_true', help='proceed (logged) when query games lack vectors')
    ap.add_argument('--allow-missing-token-sums', action='store_true',
                    help='proceed when usable test games lack token sums (logged; empty queries row-only)')
    a = ap.parse_args()
    extra = [p for p in a.extra.split(',') if p] if a.extra else None
    if a.rows:
        run(a.tests, a.weights, a.out, a.cache or f'{a.out}.cache', None, None, a.limit_queries, refresh_head=a.refresh_head,
            rows=a.rows, token_sums=a.token_sums, extra=extra, allow_missing_token_sums=a.allow_missing_token_sums,
            aen_vectors=a.aen_vectors, allow_missing_aen_vectors=a.allow_missing_aen_vectors)
        return
    if extra:
        sys.exit('--extra needs --rows')
    from aicup import humansl
    ckpt = a.ckpt or humansl.CKPT
    if not os.path.exists(ckpt):
        sys.exit(f'HumanSL checkpoint not found: {ckpt} (run scripts/fetch_katago.sh)')
    run(a.tests, a.weights, a.out, a.cache or f'{a.out}.cache', lambda: humansl.load(ckpt, a.device),
        ckpt_identity(ckpt), a.limit_queries, a.workers, a.chunk, refresh_head=a.refresh_head, token_sums=a.token_sums,
        allow_missing_token_sums=a.allow_missing_token_sums, aen_vectors=a.aen_vectors,
        allow_missing_aen_vectors=a.allow_missing_aen_vectors)


if __name__ == '__main__':
    main()
