"""Full rank pipeline: games spec, cross-validation of the query head, refit for the submission.

  train_rank.py spec  [--out runs/rank_full/games.parquet]   (local: needs data/cache/train.parquet, data/val)
      train-split players (>= 5 same-colour HD 0/1 games, cap 20, one colour each, colours balanced across
      players), the val-query games and the held-out pid players' games; shuffled; prints the extract command.
  train_rank.py align [--games runs/rank_full/games.parquet]  (both machines; digests must match)
  train_rank.py cv    --shards DIR --out report.json [--draws N] [--heads ridge,lgb]
      player-grouped 5-fold CV of ridge and LightGBM, each with and without hd1_rate, balanced over
      rank x size; learning curve; local validation on data/val/rank_queries.csv when split=val rows exist.
      A shard without a `split` column counts as split=train.
  train_rank.py b3   --v2 DIR --out b3.parquet      (per-game B3 columns from the v2 store)
  train_rank.py cv ... --extra b3.parquet [--groups b3_tails,b3_blunder,b3_hd]
      adds <head>_<group> (A + group) and <head>_b3 (A + groups gaining >= 0.005) variants, paired with A on the
      same pseudo-queries; --oof-out/--val-out then carry them.
  train_rank.py emb  --v2 DIR --shards DIR --out DIR [--k 32 --n-sample 500000]
      B1-lite: per-game mean embeddings projected by a PCA per CV fold (fitted without that fold's players),
      one on all train-split players (val) and one on all players (refit/test), see build_emb_tables.
  train_rank.py cv ... --emb DIR [--emb-stats mean] [--groups ...,b1lite]
      adds the b1lite group the same way as a B3 group; fold f is fitted and scored on fold f's PCA columns.
      Also <head>_b3only (A + kept B3 groups) and <head>_b3only_b1lite; b1lite is kept on the gain of the
      second over the first (A+B3+emb vs A+B3), and its gain alone over A is reported beside it.
  train_rank.py cv ... --m1
      adds m1 (and m1_pw under --weight-modes ...,player): the calibrated likelihood-curve head (aicup.m1) on the
      same pseudo-queries, with paired diffs m1_vs_<head> and m1_pw_vs_<head>_pw; --oof-out/--val-out carry it.
  train_rank.py cv ... --m1 --m1-hd
      also m1_hd (m1_hd_pw): M1 + hd1_rate, hd1_signed, own_black (ruling V14), paired m1_hd_vs_m1.
  train_rank.py cv ... --extra end.parquet --m1-hd --m1-end
      also m1_hd_end: M1 + HD + per-query means of the end group (aicup.endgame, scripts/end_cols.py), paired
      m1_hd_end_vs_m1_hd; the end file also gives the A variants <head>_end (A + the group's query means).
  train_rank.py refit --shards DIR --head ridge|lgb|m1 [--no-hd] [--m1-hd] [--m1-end] [--extra drift.parquet] --out rank_head.pkl
      fit on every player of every split; the pickle is what predict_rank.py loads (m1: per-game sums rebuilt
      from the shards' per-phase means with the manifest's profiles and ply step; --no-hd/--per-size do not apply).

  train_rank.py stack --oof oof_a.parquet[,oof_b1.parquet] [--variants lgb,m1,b1=lgb@oof_b1.parquet] --out r.json
         [--val val_a.parquet[,...]] [--blend lgb,m1] [--gate b1] [--keep-gain 0.01]
         [--shift-cache DIR --shards DIR --shift-head lgb.pkl]
      gate report (aicup.stack): cross-fitted stacker on the OOF probabilities (fit on four folds, scored on the
      fifth) and the log-linear blend of --blend (weights chosen on the other folds), paired with every component;
      --gate: gain of the stack over the stack without that component (keep at >= --keep-gain); exact rate for
      1D-4D; val (stacker and blend refitted on all OOF rows, applied to the val-out probabilities); opponent shift.
      A variant is [alias=]variant[@file]; default: every variant of every file.
  train_rank.py stack-head --oof ... --variants ridge,m1 --heads ridge.pkl,m1.pkl --out stack.pkl
         [--token-oof tok_oof.parquet --token-head tok_head.pkl]
      the stacker fitted on all OOF rows, with the refit heads embedded in --variants order (head kind `stack`).
      With --token-oof/--token-head (eval_subset_tokens.py --tok-oof-out/--head-out): fitted on the token OOF's
      subset queries only, over the components + tok; the m1_tok head is embedded last (predict_rank --token-sums).
  train_rank.py blend --heads lgb.pkl,m1.pkl --weights 0.3,0.7 --out blend.pkl
      fixed log-linear blend P ~ prod P_i^w_i of refit heads (head kind `blend`); predict_rank.py loads it.
  train_rank.py shift --cache <predict_rank cache> --shards DIR --head lgb.pkl [--features f.txt] [--out shift.csv]
      opponent-shift check: standardised mean shift of the head's top-20 gain features (or --features), test pool
      (cached test queries) vs val queries; flag above 0.2 SD.

--draws: pseudo-queries per (player, size). Memory: about 21,000 player-sizes x 452 features x 8 bytes
= 76 MB per draw; the default 20 peaks near 11 GB (measured: peak = 7.3 x the query matrix; under 30 GB up to about 55).
"""
import argparse
import functools
import hashlib
import json
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
sys.path.insert(0, f'{ROOT}/scripts')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import killtest_rank as kt  # noqa: E402
from aicup import aggregate, endgame, m1, stack, v2, v2feat  # noqa: E402
from aicup.metrics import LEVELS, expected_score_decode  # noqa: E402
from aicup.sgf import hd_value  # noqa: E402

PROFILES, SIZES, GAMES, SPEC_SEED, REPORT_SEED = kt.PROFILES, kt.SIZES, kt.GAMES, kt.SPEC_SEED, kt.REPORT_SEED
MIN_GAMES, STEP, DRAWS = 5, 3, 20
FULL_PROFILES = PROFILES[:4]           # R25: the rank family rank_10k,rank_3k,rank_2d,rank_6d
NAS_SHARDS = os.environ.get('AICUP_SHARDS_DIR', 'runs/rank_full/shards')  # shared feature-shard directory
PER_SIZE_GAIN = 0.005                 # per-size heads stay only at a paired gain of at least this
B3_GAIN = 0.005                        # a B3 column group stays only at a paired gain of at least this
HD_GAIN = 0.005                        # R29: hd1_rate stays only for a paired gain of at least this
VARIANT_FIT = {'ridge': aggregate.fit_ridge, 'lgb': aggregate.fit}


# ---------- games spec ----------

def pick_colours(counts, rng, cap=GAMES, min_games=MIN_GAMES):
    """counts: DataFrame (index player, columns B and W) of usable games. One colour per player with
    >= min_games in it: the one with more games; players with >= cap in both are assigned by a seeded
    draw so that Black and White totals over all players come out equal (as far as possible)."""
    c = counts[counts.max(axis=1) >= min_games].sort_index()
    both = c[(c.B >= cap) & (c.W >= cap)].index
    one = c.drop(both)
    tie = rng.choice(np.array(['B', 'W']), len(one))
    col = pd.Series(np.where(one.B > one.W, 'B', np.where(one.W > one.B, 'W', tie)), index=one.index, dtype=object)
    k = int(np.clip(round(((col == 'W').sum() - (col == 'B').sum() + len(both)) / 2), 0, len(both)))
    perm = rng.permutation(len(both))
    pick = pd.Series(np.where(np.isin(np.arange(len(both)), perm[:k]), 'B', 'W'), index=both, dtype=object)
    return pd.concat([col, pick]).sort_index()


def val_games(queries, answers):
    """One row per distinct game of the val queries (player and rank from the answers, colour from color_i)."""
    ans = answers.set_index('question_id')
    seen, rows, clash = {}, [], 0
    for q in queries.to_dict('records'):
        a = ans.loc[q['question_id']]
        for i in range(1, int(q['num_games']) + 1):
            s, col = q[f'sgf_{i}'], q[f'color_{i}']
            key = 'val:' + hashlib.sha1(s.encode()).hexdigest()
            if key in seen:
                clash += seen[key] != (a.player_id, col)
                continue
            seen[key] = (a.player_id, col)
            rows.append({'table': '', 'game_idx': -1, 'game_key': key, 'own_color': col, 'hd': hd_value(s),
                         'player_id': a.player_id, 'rank': a['rank'], 'fold': -1, 'split': 'val', 'sgf': s})
    if clash:
        warnings.warn(f'{clash} val games appear under two players or colours; the first one is kept')
    return pd.DataFrame(rows)


def build_full_spec(train, folds, heldout, players, queries, answers, seed=SPEC_SEED):
    """Games spec for scripts/extract_likelihoods.py (columns as in killtest_rank.build_spec, plus `split`
    and inline `sgf` for val rows). split=train: players of `folds`, fold >= 0; split=val: the games of the
    val queries; split=heldout: held-out pid players (heldout minus the rank players of `players`),
    fold -1, used only in the final refit. `game_idx` is the row position in `train`."""
    rng = np.random.default_rng(seed)
    t = train[['player_id', 'game_id', 'rank', 'color', 'hd']].reset_index(drop=True)
    t['game_idx'] = np.arange(len(t))
    pid_held = sorted(set(heldout) - set(players.player_id))
    who = pd.concat([folds.set_index('player_id')['fold'], pd.Series(-1, index=pid_held)])
    assert who.index.is_unique, 'a fold player is also held out'
    ok = t[t.hd.isin([0, 1]) & t.player_id.isin(who.index)]
    counts = ok.groupby(['player_id', 'color']).size().unstack(fill_value=0).reindex(columns=['B', 'W'], fill_value=0)
    g = ok.merge(pick_colours(counts, rng).rename('own_color'), left_on='player_id', right_index=True)
    g = g[g.color == g.own_color]
    g = g.assign(r=rng.random(len(g))).sort_values(['player_id', 'r'])
    g = g[g.groupby('player_id').cumcount() < GAMES].sort_values('game_idx')
    fold = who.loc[g.player_id].to_numpy()
    tab = pd.DataFrame({'table': 'train', 'game_idx': g.game_idx.to_numpy(),
                        'game_key': ('train:' + g.game_idx.astype(str)).to_numpy(), 'own_color': g.own_color.to_numpy(),
                        'hd': g.hd.to_numpy(), 'player_id': g.player_id.to_numpy(), 'rank': g['rank'].to_numpy(),
                        'fold': fold, 'split': np.where(fold >= 0, 'train', 'heldout'), 'sgf': ''})
    spec = pd.concat([tab, val_games(queries, answers)], ignore_index=True)
    return spec.iloc[rng.permutation(len(spec))].reset_index(drop=True)


def spec_main(a):
    val = f'{ROOT}/data/val'
    spec = build_full_spec(pd.read_parquet(f'{ROOT}/data/cache/train.parquet'),
                           pd.read_parquet(f'{val}/rank_folds.parquet'),
                           [x.strip() for x in open(f'{val}/heldout_players.txt') if x.strip()],
                           pd.read_csv(f'{val}/rank_players.csv'), pd.read_csv(f'{val}/rank_queries.csv'),
                           pd.read_csv(f'{val}/rank_answers.csv'))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    spec.to_parquet(a.out)
    one = spec.drop_duplicates('player_id')
    print(f'{len(spec)} games, {len(one)} players -> {a.out}')
    print('\ngames by split\n' + spec.split.value_counts().to_string())
    print('\nplayers by split and colour (val: colour of the first game)\n' + pd.crosstab(one.split, one.own_color).to_string())
    print('\nplayers by rank and split\n' + pd.crosstab(one['rank'], one.split).reindex(LEVELS).to_string())
    print('\ngames by colour\n' + spec.own_color.value_counts().to_string())
    print('\ncopy the spec to the server, then run there:\n  ' + kt.extract_command(
        'runs/rank_full/games.parquet', NAS_SHARDS, FULL_PROFILES, STEP, 'runs/rank_full/extract.log'))


def align_main(a):
    kt.align_main(a)


# ---------- balanced scoring (R28) ----------

def cell_scores(meta, pq):
    """Per-player mean score inside every (rank y, size) cell. pq: dict name -> per-query scores aligned with
    `meta` (player_id, y, size). Returns a DataFrame indexed (y, size, player) with one column per name."""
    d = pd.DataFrame({k: np.asarray(v, float) for k, v in pq.items()})
    d['y'], d['size'], d['pid'] = meta.y.to_numpy(), meta['size'].to_numpy(), meta.player_id.to_numpy()
    return d.groupby(['y', 'size', 'pid'], sort=True)[list(pq)].mean()


def drop_small_cells(cells, min_players, log=print):
    """Cells (rank, size) with fewer than `min_players` players are too noisy to weigh like a full cell
    (a 1-player cell would count as much): leave them out of the score and say so. Same object if none."""
    n = cells.groupby(level=['y', 'size']).size()
    small = n[n < min_players]
    if small.empty:
        return cells
    log(f'dropped {len(small)} of {len(n)} (rank, size) cells with < {min_players} players: '
        + ', '.join(f'(y={y}, size={z}): {k}' for (y, z), k in small.items()))
    idx = cells.index.droplevel('pid')
    return cells[~idx.isin(small.index)]


def balanced(cells):
    """Score balanced over rank x size: players weigh equally inside a cell, cells equally overall.
    Returns {name: {'overall', 'per_size': {size: score}}}."""
    c = cells.groupby(level=['y', 'size']).mean()
    s = c.groupby(level='size').mean()
    return {n: {'overall': float(c[n].mean()), 'per_size': {int(k): float(v) for k, v in s[n].items()}}
            for n in c.columns}


def bootstrap(cells, n_boot, rng):
    """Bootstrap over players (a player is resampled within its rank, in all its sizes at once, so the same
    resample is used for every model: differences are paired). Returns {'overall': {name: draws},
    'per_size': {size: {name: draws}}}."""
    names = list(cells.columns)
    per_cell = {}
    for y, sub in cells.groupby(level='y'):
        pids = sub.index.get_level_values('pid').unique()
        counts = np.zeros((n_boot, len(pids)))
        np.add.at(counts, (np.arange(n_boot)[:, None], rng.integers(len(pids), size=(n_boot, len(pids)))), 1)
        for size, cell in sub.groupby(level='size'):
            w = counts[:, pids.get_indexer(cell.index.get_level_values('pid'))]
            with np.errstate(invalid='ignore', divide='ignore'):      # a draw can miss a small cell: NaN, skipped below
                per_cell[(y, size)] = (w @ cell.to_numpy()) / w.sum(1, keepdims=True)
    sizes = sorted({s for _, s in per_cell})
    def mean(vs):                                                       # all-NaN draw (no cell scored): NaN, no warning
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(vs, axis=0)
    by_size = {s: mean([v for (_, s2), v in per_cell.items() if s2 == s]) for s in sizes}
    pack = lambda m: {n: m[:, j] for j, n in enumerate(names)}          # noqa: E731
    return {'overall': pack(mean(list(per_cell.values()))), 'per_size': {int(s): pack(by_size[s]) for s in sizes}}


def _ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def _diff(boot, a, b, bal):
    d = boot['overall'][a] - boot['overall'][b]
    return {'mean': bal[a]['overall'] - bal[b]['overall'], 'ci95': _ci(d)}


# ---------- shards, cv, refit ----------

def _load(shards):
    rows = aggregate.load_shards(shards)
    rows['split'] = rows['split'].fillna('train') if 'split' in rows else 'train'
    return rows


def join_extra(rows, paths):
    """Left-join per-game column files (one row per game_key, e.g. from `b3`) to the A rows by game_key. A game
    missing from a file gets NaN; duplicate keys or a column that already exists are errors."""
    for p in paths:
        ex = pd.read_parquet(p)
        if ex['game_key'].duplicated().any():
            raise ValueError(f'{p}: duplicate game_key')
        clash = set(ex.columns) & set(rows.columns) - {'game_key'}
        if clash:
            raise ValueError(f'{p}: columns already present: {sorted(clash)[:5]}')
        rows = rows.merge(ex, on='game_key', how='left', validate='many_to_one')
    return rows


END_MAX_MISSING = 0.01


def check_end_coverage(rows, log=print, max_missing=END_MAX_MISSING):
    """When rows carry the end columns: log the share of games with all of them NaN (a game missing from the end
    file, or a file keyed differently); ValueError above max_missing."""
    cs = [c for c in endgame.COLUMNS if c in rows]
    if not cs:
        return
    miss = float(rows[cs].isna().all(axis=1).mean()) if len(rows) else 0.0
    log(f'end columns: {miss:.2%} of {len(rows)} games have none')
    if miss > max_missing:
        raise ValueError(f'end columns missing for {miss:.1%} of the games (> {max_missing:.0%}): wrong or partial end file?')


def kept_groups(paired, head, groups, base=None):
    """Groups whose paired gain over the A variant `base` (default `head`) is at least B3_GAIN."""
    return [g for g in groups if paired[f'{head}_{g}_vs_{base or head}']['mean'] >= B3_GAIN]


def b3_main(v2_dir, out):
    pos, _, final = v2.load(v2_dir)
    b3 = v2feat.game_columns_b3(pos, final)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    b3.to_parquet(out)
    print(f'{len(b3)} games, {b3.shape[1] - 1} columns -> {out}')


# ---------- B1-lite: per-game mean embeddings, PCA per fold ----------

def _players_digest(players):
    return hashlib.sha1('\n'.join(sorted(map(str, set(players)))).encode()).hexdigest()


def build_emb_tables(rows, pos, emb, out, k=v2feat.EMB_K, n_sample=v2feat.EMB_SAMPLE, seed=0, log=print):
    """B1-lite tables in `out`, one per PCA, each with every game of `pos` projected by that PCA:
      fold<f>.parquet / pca_fold<f>.npz  PCA fitted on the train-split players outside fold f (CV of fold f)
      train.parquet / pca_train.npz      PCA on every train-split player (val queries, val-out)
      all.parquet / pca_all.npz          PCA on every player of every split (refit and test)
    rows: A shard rows (game_key, player_id, fold, split). manifest.json records k, the sample and a digest of
    each fold's players, which `cv` checks against its own shards."""
    os.makedirs(out, exist_ok=True)
    r = rows.drop_duplicates('game_key')
    split = r['split'].fillna('train') if 'split' in r else pd.Series('train', index=r.index)
    tr = r[split == 'train']
    folds = sorted(int(f) for f in tr['fold'].unique())
    fits = {f'fold{f}': tr.game_key[tr.fold != f] for f in folds}
    fits['train'], fits['all'] = tr.game_key, r.game_key
    means = v2feat.game_means_emb(pos, emb)
    log(f'{len(means["keys"])} (game, side, phase) means from {len(pos)} positions')
    for name, keys in fits.items():
        pca = v2feat.fit_emb_pca(pos, emb, keys, k, n_sample, seed)
        v2feat.save_emb_pca(os.path.join(out, f'pca_{name}.npz'), pca)
        v2feat.apply_emb_pca(means, pca).to_parquet(os.path.join(out, f'{name}.parquet'))
        log(f'{name}: PCA on {pca["n_pool"]} positions ({pca["n_play"]} non-pass) of {len(keys)} games')
    man = {'k': int(k), 'n_sample': int(n_sample), 'seed': int(seed), 'folds': folds,
           'fold_players': {str(f): _players_digest(tr.player_id[tr.fold == f]) for f in folds},
           'tables': list(fits)}
    with open(os.path.join(out, 'manifest.json'), 'w') as f:
        json.dump(man, f, indent=1)
    return man


def emb_main(v2_dir, shards, out, k, n_sample, seed):
    pos = pd.read_parquet(os.path.join(v2_dir, 'pos.parquet'), columns=['game_key', 'side', 'phase', 'row'])
    emb = np.load(os.path.join(v2_dir, 'emb.npy'), mmap_mode='r')
    if len(emb) != len(pos) or not (pos['row'].to_numpy() == np.arange(len(pos))).all():
        raise RuntimeError(f'{v2_dir}: pos and emb do not line up')
    build_emb_tables(_load(shards), pos, emb, out, k, n_sample, seed)
    print(f'-> {out}')


class EmbTables:
    """Reader of a `build_emb_tables` directory (tables cached; DataFrame.attrs['pca'] names the PCA)."""

    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, 'manifest.json')) as f:
            self.man = json.load(f)
        self.ecols = v2feat.emb_names(self.man['k'])
        self._cache = {}

    def check_folds(self, tr):
        """ValueError unless every train fold of `tr` has the same players as when the PCAs were fitted."""
        for f, sub in tr.groupby('fold'):
            if self.man['fold_players'].get(str(int(f))) != _players_digest(sub.player_id):
                raise ValueError(f'{self.path}: fold {f} players differ from the ones its PCA was fitted without; '
                                 'rebuild with `train_rank.py emb` on these shards')

    def table(self, name):
        if name not in self._cache:
            t = pd.read_parquet(os.path.join(self.path, f'{name}.parquet'))
            t.attrs['pca'] = name
            self._cache[name] = t
        return self._cache[name]


def emb_block(tr, meta, table, ecols, stats):
    """Query features of the B1-lite columns for the pseudo-queries `meta` (needs meta.game_keys), with the
    per-game values of `table`: the test path's rules (aggregate.query_features) on these columns only.
    Returns a DataFrame (len(meta) rows) with the sorted names `<stat>__<col>` for `stats`."""
    G = tr[['game_key']].merge(table[['game_key'] + list(ecols)], on='game_key', how='left')[list(ecols)].to_numpy(float)
    hd = tr['hd'].to_numpy() == 1
    at = pd.Index(tr['game_key'])
    names = aggregate._feature_names(list(ecols))
    want = sorted(f'{s}__{c}' for s in stats for c in ecols)
    pick = [names.index(n) for n in want]
    fast = set(stats) <= {'mean', 'std'}
    out = np.empty((len(meta), len(want)))
    sizes = meta['size'].to_numpy()
    for size in np.unique(sizes):
        qi = np.flatnonzero(sizes == size)
        idx = at.get_indexer([k for i in qi for k in meta.game_keys.iat[i]]).reshape(len(qi), size)
        if (idx < 0).any():
            raise ValueError('a pseudo-query game is not among the train rows')
        step = max(1, int(3e6 // (size * max(len(ecols), 1))))
        for a in range(0, len(qi), step):
            g = G[idx[a:a + step]]
            if fast:                     # same expressions as aggregate._batch_features, without the quantile sort
                valid = ~np.isnan(g)
                cnt = valid.sum(1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    mean = np.where(cnt > 0, np.nansum(g, 1) / cnt, np.nan)
                    dev = np.where(valid, g - mean[:, None, :], 0.0)
                    std = np.where(cnt > 0, np.sqrt((dev ** 2).sum(1) / cnt), np.nan)
                full = np.concatenate([mean, std], axis=1)
            else:
                full = aggregate._batch_features(g, hd[idx[a:a + step]])
            out[qi[a:a + step]] = full[:, pick]
    return pd.DataFrame(out, columns=want)


def val_matrix(vrows, bad_keys, queries, answers, cols):
    """Features of the val queries exactly as a test query is built (aggregate.query_matrix), from the
    extracted games (meta carries question_id, in query file order, and `rows`: positions in vrows of its usable games). A query whose games are not all extracted or listed as bad yet is left out
    ('pending'); one with no usable game is 'unusable'. Returns (X, meta, counts)."""
    at = {k: i for i, k in enumerate(vrows.game_key)}
    G, hd = vrows[cols].to_numpy(float), vrows.hd.to_numpy()
    ans = answers.set_index('question_id')
    Gs, hds, meta, pending, unusable = [], [], [], 0, 0
    for q in queries.to_dict('records'):
        keys = ['val:' + hashlib.sha1(q[f'sgf_{i}'].encode()).hexdigest() for i in range(1, int(q['num_games']) + 1)]
        if any(k not in at and k not in bad_keys for k in keys):
            pending += 1
            continue
        idx = [at[k] for k in keys if k in at]
        if idx:
            Gs.append(G[idx])
            hds.append(hd[idx])
        else:
            unusable += 1                    # the test path gives such a query the fallback class: flagged `fb`
        a = ans.loc[q['question_id']]
        meta.append((a.player_id, LEVELS.index(a['rank']), int(q['num_games']), not idx, q['question_id'], tuple(idx)))
    meta = pd.DataFrame(meta, columns=['player_id', 'y', 'size', 'fb', 'question_id', 'rows'])
    Xu = aggregate.query_matrix(Gs, hds, cols)
    X = pd.DataFrame(0.0, index=range(len(meta)), columns=Xu.columns)       # placeholder rows for `fb` queries
    X.loc[~meta.fb.to_numpy(), :] = Xu.to_numpy()
    return X, meta, {'pending': pending, 'unusable': unusable, 'used': int((~meta.fb).sum())}


def _prob_frame(probs):
    """{variant: (n, 10) probabilities} -> DataFrame with columns p_<variant>_<k>."""
    return pd.DataFrame({f'p_{n}_{k}': P[:, k] for n, P in probs.items() for k in range(P.shape[1])})


def _bad_keys(shards):
    import glob
    keys = set()
    for f in glob.glob(os.path.join(shards, 'bad-*.csv')):
        keys |= set(pd.read_csv(f, keep_default_na=False).game_key)
    return keys


def learning_curve(X, meta, fracs, rng):
    """Ridge CV where each fold trains on a random `frac` of its training players (test fold stays whole)."""
    folds, pid, y = meta.fold.to_numpy(), meta.player_id.to_numpy(), meta.y.to_numpy()
    out = {}
    for frac in fracs:
        pq, n_tr = np.zeros(len(meta)), []
        for f in sorted(set(folds.tolist())):
            test = folds == f
            train_p = np.unique(pid[~test])
            keep = rng.choice(train_p, max(1, int(round(frac * len(train_p)))), replace=False)
            tr = np.isin(pid, keep)
            n_tr.append(len(keep))
            model = aggregate.fit_ridge(X[tr], y[tr], folds[tr], aggregate.query_weights(meta[tr]))
            pq[test] = aggregate.per_query_score(model.predict_proba(X[test]), y[test])
        out[frac] = (float(np.mean(n_tr)), balanced(cell_scores(meta, {'m': pq}))['m']['overall'])
    return out


def _recommend(bal, diffs, heads):
    """R29: hd1_rate is kept for a head only on a paired gain >= HD_GAIN; the best resolved variant wins."""
    best = None
    for h in heads:
        no_hd = diffs[f'hd_gain_{h}']['mean'] < HD_GAIN
        name = h + ('_nohd' if no_hd else '')
        if best is None or bal[name]['overall'] > bal[best[2]]['overall']:
            best = (h, no_hd, name)
    return {'head': best[0], 'no_hd': best[1], 'variant': best[2]}


def _manifest(shards):
    with open(os.path.join(shards, 'manifest.json')) as f:
        return json.load(f)


def m1_matrix(rows, game_keys, man, hd=False, end=False):
    """M1 query features of the queries `game_keys` (tuples of game_key) from the shard rows `rows`; hd=True appends
    m1.HD_NAMES (ruling V14); end=True then m1.END_NAMES, the query means of the rows' endgame.COLUMNS."""
    idx = m1.query_index(game_keys, rows['game_key'])
    X = m1.query_curves(m1.game_sums(rows, man['profiles'], man['ply_step']), idx)
    if hd:
        X = pd.concat([X, m1.query_hd(rows['hd'].to_numpy(), rows['own_color'].to_numpy(), idx)], axis=1)
    if end:
        X = pd.concat([X, m1_end_block(rows, idx)], axis=1)
    return X


def m1_end_block(rows, idx):
    """m1.END_NAMES query features: per-query means of the end columns over the games `idx` (positions in rows)."""
    miss = [c for c in endgame.COLUMNS if c not in rows]
    if miss:
        raise ValueError(f'--m1-end needs the end columns (scripts/end_cols.py via --extra, group end kept by --groups); '
                         f'missing {miss[:2]}')
    return pd.DataFrame(m1.query_end(rows[list(endgame.COLUMNS)].to_numpy(float), idx), columns=list(m1.END_NAMES))


def cv(shards, out, draws=DRAWS, heads=('ridge', 'lgb'), n_boot=1000, sizes=SIZES, seed=REPORT_SEED,
       val_dir=None, fracs=(0.25, 0.5, 1.0), min_players=5, oof_out=None, val_out=None, weight_modes=('cell',),
       extra=(), groups=None, b3_mode='cell', emb=None, emb_stats=('mean',), m1_head=False, m1_hd=False, m1_end=False, log=print):
    """extra: per-game column files (B3) joined by game_key; groups: which B3 groups to test (default all in the
    files). Every group is a variant <head>_<group> = A + group on the same pseudo-queries as A; <head>_b3 = A +
    the groups whose gain is >= B3_GAIN (A itself if none). b3_mode: weight mode of the group variants; they are
    paired against the A variant of that mode (<head> for cell, <head>_pw for player).
    emb: a `build_emb_tables` directory; adds the group b1lite (query stats `emb_stats` of the per-game mean
    embeddings). Its values depend on the fold: fold f's model is fitted and scored on columns projected by the
    PCA fitted without fold f's players (same queries, same weights); val queries use the train-split PCA.
    m1_head: adds the M1 head (`m1` under cell weights, `m1_pw` under player weights when that mode is listed) on
    the same pseudo-queries, paired against each A head of the same weight mode.
    m1_hd: also `m1_hd` (`m1_hd_pw`): M1 plus m1.HD_NAMES, paired against m1 (`m1_hd_vs_m1`); implies m1_head.
    m1_end: also `m1_hd_end`: m1_hd plus m1.END_NAMES (needs the end columns from `extra`), paired against m1_hd;
    implies m1_hd."""
    m1_hd = m1_hd or m1_end
    m1_head = m1_head or m1_hd
    if b3_mode not in ('cell', 'player'):
        raise ValueError(f'unknown b3_mode {b3_mode!r}')
    if b3_mode == 'player' and 'player' not in weight_modes:
        weight_modes = (*weight_modes, 'player')
    bn = lambda h: h if b3_mode == 'cell' else h + '_pw'                  # noqa: E731
    rows = join_extra(_load(shards), extra)
    check_end_coverage(rows, log)
    gcol = {c: v2feat.group_of(c) for c in rows.columns if v2feat.is_b3(c)}
    if any(g == v2feat.EMB_GROUP for g in gcol.values()):
        raise ValueError('b1lite columns depend on the fold: pass their directory with emb=, not as an extra file')
    E = EmbTables(emb) if emb else None
    if E:
        gcol.update({c: v2feat.EMB_GROUP for c in E.ecols})
    groups = tuple(groups) if groups is not None else tuple(g for g in v2feat.ALL_GROUPS if g in gcol.values())
    unknown = set(groups) - set(v2feat.ALL_GROUPS)
    if unknown:
        raise ValueError(f'unknown groups {sorted(unknown)}')
    if v2feat.EMB_GROUP in groups and not E:
        raise ValueError('group b1lite needs emb= (a `train_rank.py emb` directory)')
    gcol = {c: g for c, g in gcol.items() if g in groups}
    rows = rows.drop(columns=[c for c in rows.columns if v2feat.is_b3(c) and c not in gcol])
    cols = aggregate.game_columns(rows)
    tr = rows[rows.split == 'train']
    use_emb = v2feat.EMB_GROUP in groups
    if use_emb:
        E.check_folds(tr)
    rng = np.random.default_rng(seed)
    X, meta = aggregate.pseudo_queries(tr, sizes, draws, rng, cols=cols, return_games=bool(oof_out) or use_emb or m1_head)
    enames = sorted(f'{st}__{c}' for st in emb_stats for c in E.ecols) if use_emb else []
    eset = set(enames)

    def matrix(cs, table):
        """X[cs]; B1-lite columns in cs come from the per-game table `table` (fold<f> or train)."""
        ec = [c for c in cs if c in eset]
        if not ec:
            return X[cs]
        B = emb_block(tr, meta, E.table(table), E.ecols, emb_stats)
        return pd.concat([X[[c for c in cs if c not in eset]], B[ec]], axis=1)[cs]

    in_group = lambda c, g: gcol.get(aggregate._STAT_PREFIX.sub('', c)) == g           # noqa: E731
    base = [c for c in X.columns if aggregate._STAT_PREFIX.sub('', c) not in gcol]    # A's own features
    allnames = sorted([*X.columns, *enames])
    with_groups = lambda gs: [c for c in allnames if c in set(base) or any(in_group(c, g) for g in gs)]   # noqa: E731
    nohd = [c for c in base if c != 'hd1_rate']
    own = aggregate.select_columns(base, side='own')
    log(f'{len(tr)} train-split games, {tr.player_id.nunique()} players, {len(meta)} pseudo-queries '
        f'({draws} draws), {X.shape[1]} features ({len(own)} own-side)'
        + (f' + {len(enames)} b1lite ({",".join(emb_stats)} of {len(E.ecols)} per-game columns)' if use_emb else ''))
    pq, probs, variants = {}, {}, []        # variants: (name, head, columns, per-size, weight mode)
    extra_modes = [m for m in weight_modes if m != 'cell']
    def run(name, h, cs, ps=False, wm='cell', like=None):
        if like:                                    # same columns as an earlier variant: same scores, not refitted
            pq[name], probs[name] = pq[like], probs[like]
        else:
            fit_fn = aggregate.fit_per_size(VARIANT_FIT[h]) if ps else VARIANT_FIT[h]
            src = (lambda f: matrix(cs, f'fold{f}')) if eset & set(cs) else X[cs]
            r = aggregate.cross_val(src, meta, fit_fn, weight_mode=wm)
            pq[name], probs[name] = r['per_query'], r['probs']
        variants.append((name, h, cs, ps, wm))
        log(f'cv {name}: unbalanced {pq[name].mean():.4f}')
    for h in heads:
        specs = [(h, base, False, 'cell'), (h + '_nohd', nohd, False, 'cell'),
                 (h + '_own', own, False, 'cell'), (h + '_per_size', base, True, 'cell')]
        specs += [(h + {'player': '_pw'}[m], base, False, m) for m in extra_modes]
        for name, cs, ps, wm in specs:
            run(name, h, cs, ps, wm)
    kept = {}
    if groups:
        for h in heads:
            for g in groups:
                run(f'{h}_{g}', h, with_groups([g]), wm=b3_mode)
        bal0 = balanced(drop_small_cells(cell_scores(meta, pq), min_players, lambda *_: None))
        bgroups = [g for g in groups if g != v2feat.EMB_GROUP]
        for h in heads:
            gain0 = {f'{h}_{g}_vs_{bn(h)}': {'mean': bal0[f'{h}_{g}']['overall'] - bal0[bn(h)]['overall']} for g in groups}
            kb = kept_groups(gain0, h, bgroups, bn(h))
            like = bn(h) if not kb else f'{h}_{kb[0]}' if len(kb) == 1 else None
            if use_emb:                 # b1lite stays on its gain over A + the kept B3 groups (the "stack")
                run(f'{h}_b3only', h, with_groups(kb), wm=b3_mode, like=like)
                run(f'{h}_b3only_b1lite', h, with_groups([*kb, v2feat.EMB_GROUP]), wm=b3_mode,
                    like=None if kb else f'{h}_{v2feat.EMB_GROUP}')
                bal1 = balanced(drop_small_cells(cell_scores(meta, pq), min_players, lambda *_: None))
                stack = bal1[f'{h}_b3only_b1lite']['overall'] - bal1[f'{h}_b3only']['overall']
                kept[h] = [*kb, v2feat.EMB_GROUP] if stack >= B3_GAIN else kb
                like = f'{h}_b3only_b1lite' if stack >= B3_GAIN else f'{h}_b3only'
            else:
                kept[h] = kb
            run(f'{h}_b3', h, with_groups(kept[h]), wm=b3_mode, like=like)
    m1_bases = ('m1', 'm1_hd', 'm1_hd_end') if m1_end else ('m1', 'm1_hd') if m1_hd else ('m1',)
    m1_name = lambda b, wm: b + {'cell': '', 'player': '_pw'}[wm]                       # noqa: E731
    if m1_head:
        man = _manifest(shards)
        Xm = m1_matrix(tr, meta.game_keys, man, hd=m1_hd, end=m1_end)
        m1_cols = {'m1': [c for c in Xm.columns if c not in m1.HD_NAMES + m1.END_NAMES],
                   'm1_hd': [c for c in Xm.columns if c not in m1.END_NAMES], 'm1_hd_end': list(Xm.columns)}
        log(f'm1: profiles {",".join(man["profiles"])}, ply step {man["ply_step"]}, {Xm.shape[1]} features')
        for b in m1_bases:
            for wm in weight_modes:
                n = m1_name(b, wm)
                r = aggregate.cross_val(Xm[m1_cols[b]], meta, functools.partial(m1.fit, log=log), weight_mode=wm)
                pq[n], probs[n] = r['per_query'], r['probs']
                variants.append((n, 'm1', m1_cols[b], False, wm))
                log(f'cv {n}: unbalanced {pq[n].mean():.4f}')
    cells = drop_small_cells(cell_scores(meta, pq), min_players, log)
    bal = balanced(cells)
    boot = bootstrap(cells, n_boot, np.random.default_rng(seed + 1))
    diffs = {f'hd_gain_{h}': _diff(boot, h, h + '_nohd', bal) for h in heads}
    for h in heads:                      # per-size heads stay only at a paired gain >= PER_SIZE_GAIN
        diffs[f'{h}_per_size_vs_{h}'] = _diff(boot, h + '_per_size', h, bal)
        diffs[f'{h}_own_vs_{h}'] = _diff(boot, h + '_own', h, bal)
        if extra_modes:
            diffs[f'{h}_pw_vs_{h}'] = _diff(boot, h + '_pw', h, bal)
    b3 = {}
    for h in heads if groups else ():
        for g in groups:
            diffs[f'{h}_{g}_vs_{bn(h)}'] = _diff(boot, f'{h}_{g}', bn(h), bal)
        diffs[f'{h}_b3_vs_{bn(h)}'] = _diff(boot, f'{h}_b3', bn(h), bal)
        # keep decision = point gain (balanced mean) >= B3_GAIN; the bootstrap ci95 is reported beside it
        b3[h] = {g: {**diffs[f'{h}_{g}_vs_{bn(h)}'], 'keep': g in kept[h]} for g in groups}
        if use_emb:                     # b1lite: gain alone (vs A, above) and stacked on A + kept B3 (decides keep)
            st = diffs[f'{h}_b3only_b1lite_vs_{h}_b3only'] = _diff(boot, f'{h}_b3only_b1lite', f'{h}_b3only', bal)
            b3[h][v2feat.EMB_GROUP]['stacked'] = st
        b3[h]['baseline'] = bn(h)
        b3[h]['kept'] = kept[h]
    if len(heads) > 1:
        diffs['lgb_vs_ridge'] = _diff(boot, 'lgb', 'ridge', bal)
        diffs['lgb_vs_ridge_nohd'] = _diff(boot, 'lgb_nohd', 'ridge_nohd', bal)
    recommended = _recommend(bal, diffs, heads)
    m1_summary = None
    if m1_head:                          # every M1 variant against every A variant run (keep rule: vs the best A)
        a_names = [n for n, h, *_ in variants if h != 'm1']
        best_a = max(a_names, key=lambda n: bal[n]['overall'])
        m1_summary = {'recommended': recommended['variant'], 'best_a': best_a}
        for b in m1_bases:
            for wm in weight_modes:
                m = m1_name(b, wm)
                for a in a_names:
                    diffs[f'{m}_vs_{a}'] = _diff(boot, m, a, bal)
                m1_summary[f'{m}_vs_recommended'] = diffs[f'{m}_vs_{recommended["variant"]}']
                m1_summary[f'{m}_vs_best_a'] = diffs[f'{m}_vs_{best_a}']
                if b in ('m1_hd', 'm1_hd_end'):
                    ref = m1_name('m1' if b == 'm1_hd' else 'm1_hd', wm)
                    m1_summary[f'{m}_vs_{ref}'] = diffs[f'{m}_vs_{ref}'] = _diff(boot, m, ref, bal)
    res = {'n_queries': int(len(meta)), 'n_players': int(meta.player_id.nunique()), 'draws': draws,
           'variants': {n: {'overall': bal[n]['overall'], 'ci95': _ci(boot['overall'][n]),
                            'per_size': bal[n]['per_size'], 'unbalanced': float(pq[n].mean()),
                            'per_size_ci95': {s: _ci(boot['per_size'][s][n]) for s in boot['per_size']}}
                        for n, *_ in variants},
           'paired': diffs, 'b3': b3, 'recommended': recommended, 'm1': m1_summary}
    log('\nbalanced CV score (rank x size cells, players equal inside a cell), bootstrap over players')
    log(pd.DataFrame({n: {'score': v['overall'], 'lo': v['ci95'][0], 'hi': v['ci95'][1], **{f's{s}': x for s, x in v['per_size'].items()}}
                      for n, v in res['variants'].items()}).T.round(4).to_string())
    log('\npaired differences\n' + pd.DataFrame(diffs).T.round(4).to_string())
    log(f"\nrecommended head: {res['recommended']}")
    if m1_summary:
        log(f'm1 vs the recommended A variant and the best A variant: {m1_summary}')
    rec = res['recommended']['variant']
    conf = np.zeros((len(LEVELS), len(LEVELS)), int)
    np.add.at(conf, (meta.y.to_numpy(), expected_score_decode(probs[rec])), 1)
    res['confusion'] = {'variant': rec, 'rows': 'true rank index (LEVELS order)', 'cols': 'decoded rank index',
                        'counts': conf.tolist()}
    log(f'\nOOF confusion of {rec} (rows true, cols decoded, % of row)\n'
        + pd.DataFrame(100 * conf / np.maximum(conf.sum(1, keepdims=True), 1), index=LEVELS, columns=LEVELS).round(0).astype(int).to_string())
    if oof_out:
        os.makedirs(os.path.dirname(os.path.abspath(oof_out)), exist_ok=True)
        o = meta[['player_id', 'size', 'draw', 'y', 'fold', 'own_color']].copy()
        o['game_keys'] = [list(g) for g in meta.game_keys]
        pd.concat([o, _prob_frame(probs)], axis=1).to_parquet(oof_out)
        log(f'wrote {oof_out}')

    lc = learning_curve(X[base], meta, fracs, np.random.default_rng(seed + 2))
    res['learning_curve'] = [{'frac': f, 'train_players_per_fold': n, 'score': s} for f, (n, s) in lc.items()]
    log('\nlearning curve (ridge, train players per fold -> balanced score)\n' + '\n'.join(
        f'  {n:7.0f} {s:.4f}' for n, s in lc.values()))

    res['val'] = None
    if (rows.split == 'val').any():
        val_dir = val_dir or f'{ROOT}/data/val'
        queries, answers = pd.read_csv(f'{val_dir}/rank_queries.csv'), pd.read_csv(f'{val_dir}/rank_answers.csv')
        vrows, vcols = rows[rows.split == 'val'].reset_index(drop=True), cols
        if use_emb:                                     # val queries: per-game columns from the train-split PCA
            vrows = vrows.merge(E.table('train')[['game_key'] + E.ecols], on='game_key', how='left')
            vcols = cols + E.ecols
        Xv, mv, cnt = val_matrix(vrows, _bad_keys(shards), queries, answers, vcols)
        vc = drop_small_cells(cell_scores(mv, {'_': np.zeros(len(mv))}), min_players, lambda *_: None) if len(mv) else mv
        if len(mv):
            vp, vprob = {}, {}
            if m1_head:
                use = ~mv.fb.to_numpy()
                Xmv = pd.DataFrame(0.0, index=range(len(mv)), columns=Xm.columns)       # placeholder rows for `fb`
                vsums = m1.game_sums(vrows, man['profiles'], man['ply_step'])
                vix = [np.array(r, np.int64) for r in mv.rows[use]]
                Xu = m1.query_curves(vsums, vix)
                if m1_hd:
                    Xu = pd.concat([Xu, m1.query_hd(vrows['hd'].to_numpy(), vrows['own_color'].to_numpy(), vix)], axis=1)
                if m1_end:
                    Xu = pd.concat([Xu, m1_end_block(vrows, vix)], axis=1)
                Xmv.loc[use, :] = Xu[list(Xm.columns)].to_numpy()
            for name, h, cs, ps, wm in variants:
                w = aggregate.query_weights(meta, wm)
                if h == 'm1':
                    P = m1.fit(Xm[cs], meta.y.to_numpy(), meta.fold.to_numpy(), w).predict_proba(Xmv[cs])
                else:
                    fit_fn = aggregate.fit_per_size(VARIANT_FIT[h]) if ps else VARIANT_FIT[h]
                    model = fit_fn(matrix(cs, 'train'), meta.y.to_numpy(), meta.fold.to_numpy(), w)
                    P = model.predict_proba(Xv[cs])
                P[mv.fb.to_numpy()] = 1.0 / len(LEVELS)         # no usable game: fallback class, as predict_rank
                vprob[name] = P
                vp[name] = aggregate.per_query_score(P, mv.y.to_numpy())
            if val_out:
                os.makedirs(os.path.dirname(os.path.abspath(val_out)), exist_ok=True)
                pd.concat([mv[['question_id', 'size', 'y']], _prob_frame(vprob)], axis=1).to_parquet(val_out)
                log(f'wrote {val_out}')
        if len(vc):
            vc = drop_small_cells(cell_scores(mv, vp), min_players, log)
            vb, vboot = balanced(vc), bootstrap(vc, n_boot, np.random.default_rng(seed + 3))
            res['val'] = {'counts': cnt, 'variants': {n: {'overall': vb[n]['overall'], 'ci95': _ci(vboot['overall'][n]),
                                                          'per_size': vb[n]['per_size']} for n in vp}}
            log(f'\nlocal validation on data/val/rank_queries.csv: {cnt}')
            log(pd.DataFrame({n: {'score': v['overall'], 'lo': v['ci95'][0], 'hi': v['ci95'][1], **{f's{s}': x for s, x in v['per_size'].items()}}
                              for n, v in res['val']['variants'].items()}).T.round(4).to_string())
        else:
            log(f'\nlocal validation: no scorable cell (no complete val query, or every cell has < {min_players} players) {cnt}')
            res['val'] = {'counts': cnt, 'variants': {}}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    return res


def refit(shards, head, no_hd, out, draws=DRAWS, seed=0, sizes=SIZES, per_size=False, weight_mode='cell', m1_hd=False,
          log=print, extra=(), m1_end=False):
    """Fit `head` on every player of every split (players of val and heldout get random folds for the ridge
    inner alpha choice) and pickle it with aggregate.save_head. m1_hd (head m1 only): add m1.HD_NAMES; the head
    file then carries m1_hd=True so predict_rank builds them too. m1_end (head m1 only, end columns from `extra`):
    add m1.END_NAMES; the head file carries m1_end=True and the end columns in its `cols`."""
    m1_hd = m1_hd or m1_end              # as in cv: the evaluated variant is m1_hd_end
    if (m1_hd or m1_end) and head != 'm1':
        raise ValueError('--m1-hd / --m1-end apply to --head m1 only')
    if extra and head == 'm1' and not m1_end:
        raise ValueError('--extra applies to A heads (ridge, lgb), or to m1 with --m1-end')
    rows = _load(shards)
    if extra:                          # per-game columns (drift, B3) joined as in cv --extra; predict_rank --extra
        rows = join_extra(rows, extra)
        check_end_coverage(rows, log)
    man = _manifest(shards)
    rng = np.random.default_rng(seed)
    fold = rows.groupby('player_id')['fold'].first() if 'fold' in rows else pd.Series(-1, index=rows.player_id.unique())
    fold = fold.fillna(-1).astype(int)
    need = fold[fold < 0].index
    fold.loc[need] = rng.integers(0, 5, len(need))
    rows['fold'] = rows.player_id.map(fold).to_numpy()
    if head == 'm1':                    # same draws as the A refit: the drawing does not depend on the columns
        cols = m1.game_cols(man['profiles'])
        _, meta = aggregate.pseudo_queries(rows, sizes, draws, rng, cols=cols, return_games=True)
        X = m1_matrix(rows, meta.game_keys, man, hd=m1_hd, end=m1_end)
        cols = cols + (list(endgame.COLUMNS) if m1_end else [])
        log(f'refit m1{" + hd" if m1_hd else ""}{" + end" if m1_end else ""}: {rows.player_id.nunique()} players, {len(meta)} queries, '
            f'profiles {",".join(man["profiles"])}, ply step {man["ply_step"]}, splits {rows.split.value_counts().to_dict()}')
        model = m1.fit(X, meta.y.to_numpy(), meta.fold.to_numpy(), aggregate.query_weights(meta, weight_mode), log=log)
        aggregate.save_head(out, model, 'm1', X.columns, cols, man['profiles'], man['ply_step'], True, m1_hd=bool(m1_hd),
                           m1_end=bool(m1_end))
        log(f'wrote {out}')
        return
    cols = aggregate.game_columns(rows)
    X, meta = aggregate.pseudo_queries(rows, sizes, draws, rng, cols=cols)
    if no_hd:
        X = X[[c for c in X.columns if c != 'hd1_rate']]
    log(f'refit {head}{" (no hd1_rate)" if no_hd else ""}: {rows.player_id.nunique()} players, '
        f'{len(meta)} queries{", per size" if per_size else ""}, splits {rows.split.value_counts().to_dict()}')
    fit_fn = aggregate.fit_per_size(VARIANT_FIT[head]) if per_size else VARIANT_FIT[head]
    model = fit_fn(X, meta.y.to_numpy(), meta.fold.to_numpy(), aggregate.query_weights(meta, weight_mode))
    aggregate.save_head(out, model, head, X.columns, cols, man['profiles'], man['ply_step'], no_hd)
    log(f'wrote {out}')

# ---------- stacker gate report, blend / stack heads, opponent shift ----------

EXACT_CLASSES = ('1D', '2D', '3D', '4D')
KEEP_GAIN = 0.01                       # B1/B2 stay in the stack only at a paired gain of at least this


def _entries(files, variants):
    if variants:
        return list(variants)
    return [f'{v}@{f}' for f in files for v in stack.variants_in(pd.read_parquet(f))]


def val_entries(entries, oof_files, val):
    """The OOF entries rewritten for the val-out files: alias kept; an entry naming OOF file i (@file) reads val file i
    (same number and order of files required), one without @file is looked up by variant name in the val files."""
    out = []
    for e in entries:
        alias, var, path = stack._parse(e)
        if path is None:
            out.append(f'{alias}={var}')
            continue
        if len(val) != len(oof_files):
            raise ValueError(f'{e} names an OOF file: give one --val file per --oof file, same order '
                             f'({len(oof_files)} OOF, {len(val)} val)')
        out.append(f'{alias}={var}@{val[list(oof_files).index(path)]}')
    return out


def _val_scores(oofs, cf, val, answers, blend, n_boot, seed, min_players, log):
    vfr = stack.load_oofs(val, val_entries(cf['entries'], cf['oof_files'], val), keys=('question_id', 'size'))
    stack.check_aligned(vfr, keys=('question_id', 'size'))
    v = next(iter(vfr.values()))
    Ps = {n: stack.probs_of(vfr[n], n).copy() for n in vfr}
    fb = np.all([np.abs(P - 1.0 / len(LEVELS)).max(1) < 1e-9 for P in Ps.values()], axis=0)
    probs = dict(Ps)
    probs['stack'] = stack.fit_all(oofs).combine(list(Ps.values()), v['size'].to_numpy())
    wfull = None
    if blend:
        wfull = [float(x) for x in stack.blend_weights_all(oofs, blend)]
        probs['blend'] = stack.blend([Ps[n] for n in blend], wfull)
    probs = {n: P.copy() for n, P in probs.items()}
    wval = None
    if blend:                                             # val-optimal weights beside the OOF weights (an upper bound)
        pid0 = v['question_id'].astype(str)
        if answers and os.path.exists(answers):
            pid0 = v['question_id'].map(pd.read_csv(answers).set_index('question_id')['player_id']).fillna(pid0)
        mv0 = pd.DataFrame({'player_id': pid0.to_numpy(), 'y': v['y'].to_numpy(), 'size': v['size'].to_numpy()})
        Pb = [probs[n].copy() for n in blend]
        for P in Pb:
            P[fb] = 1.0 / len(LEVELS)
        wval = [float(x) for x in stack.choose_weights(Pb, v['y'].to_numpy(), mv0)]
        probs['blend_valopt'] = stack.blend(Pb, wval)
    for P in probs.values():
        P[fb] = 1.0 / len(LEVELS)                         # no usable game: fallback class, as predict_rank
    pid = v['question_id'].astype(str)
    if answers and os.path.exists(answers):
        pid = v['question_id'].map(pd.read_csv(answers).set_index('question_id')['player_id']).fillna(pid)
    mv = pd.DataFrame({'player_id': pid.to_numpy(), 'y': v['y'].to_numpy(), 'size': v['size'].to_numpy()})
    vp = {n: aggregate.per_query_score(P, mv.y.to_numpy()) for n, P in probs.items()}
    vc = drop_small_cells(cell_scores(mv, vp), min_players, log)
    vb, vboot = balanced(vc), bootstrap(vc, n_boot, np.random.default_rng(seed + 3))
    return {'n': int(len(mv)), 'fallback': int(fb.sum()), 'blend_weights': wfull, 'blend_weights_valopt': wval,
            'variants': {n: {'overall': vb[n]['overall'], 'ci95': _ci(vboot['overall'][n]), 'per_size': vb[n]['per_size']}
                         for n in vp},
            'paired': {f'stack_vs_{n}': _diff(vboot, 'stack', n, vb) for n in vp if n != 'stack'}}


def stack_report(oof_files, variants, out, val=None, answers=None, blend=None, gate=None, keep_gain=KEEP_GAIN,
                 n_boot=1000, seed=REPORT_SEED, min_players=5, shift=None, log=print):
    """Gate report of the cross-fitted stacker (aicup.stack.crossfit) on OOF files; see the module docstring.
    blend: components of the log-linear blend (default all when at most 3); gate: components whose leave-one-out
    gain is reported with keep = gain >= keep_gain (default all when 2-4 components). shift: dict(cache, shards,
    head[, features]) for shift_main."""
    entries = _entries(oof_files, variants)
    oofs = stack.load_oofs(oof_files, entries)
    names = list(oofs)
    blend = tuple(blend) if blend is not None else (tuple(names) if 1 < len(names) <= 3 else ())
    gate = tuple(gate) if gate is not None else (tuple(names) if 1 < len(names) <= 4 else ())
    log(f'{len(names)} components {names}; {len(next(iter(oofs.values())))} OOF queries; blend {list(blend)}; gate {list(gate)}')
    cf = stack.crossfit(oofs, blend=blend or None, log=log)
    cf['entries'], cf['oof_files'] = entries, list(oof_files)
    meta = cf['meta']
    pq = dict(cf['per_query'])
    for g in gate:
        rest = {n: f for n, f in oofs.items() if n != g}
        if rest:
            pq[f'stack_without_{g}'] = stack.crossfit(rest)['per_query']['stack']
    cells = drop_small_cells(cell_scores(meta, pq), min_players, log)
    bal = balanced(cells)
    boot = bootstrap(cells, n_boot, np.random.default_rng(seed + 1))
    paired = {f'stack_vs_{c}': _diff(boot, 'stack', c, bal) for c in [*names, *(['blend'] if blend else [])]}
    for c in blend:
        paired[f'blend_vs_{c}'] = _diff(boot, 'blend', c, bal)
    gres = {}
    for g in gate:
        if f'stack_without_{g}' in pq:
            d = _diff(boot, 'stack', f'stack_without_{g}', bal)
            gres[g] = {**d, 'keep': bool(d['mean'] >= keep_gain)}
    y = meta['y'].to_numpy()
    ex = {n: (expected_score_decode(P) == y).astype(float) for n, P in cf['probs'].items()}
    ec = drop_small_cells(cell_scores(meta, ex), min_players, lambda *_: None).groupby(level=['y', 'size']).mean()
    exact = {n: {c: float(ec.xs(LEVELS.index(c), level='y')[n].mean()) if LEVELS.index(c) in ec.index.get_level_values('y')
                 else None for c in EXACT_CLASSES} for n in ex}
    res = {'components': names, 'entries': cf['entries'], 'n_queries': int(len(meta)),
           'variants': {n: {'overall': bal[n]['overall'], 'ci95': _ci(boot['overall'][n]), 'per_size': bal[n]['per_size']}
                        for n in pq},
           'paired': paired, 'gate': gres, 'keep_gain': keep_gain, 'exact_1d_4d': exact,
           'blend_names': list(blend), 'blend_weights': {str(k): v for k, v in cf['blend_weights'].items()},
           'blend_full': None, 'val': None, 'shift': None, 'stack_fits': {str(k): v for k, v in cf['fits'].items()}}
    if blend:
        res['blend_full'] = [float(x) for x in stack.blend_weights_all(oofs, blend)]
    log('\nbalanced cross-fit score (rank x size cells), bootstrap over players')
    log(pd.DataFrame({n: {'score': v['overall'], 'lo': v['ci95'][0], 'hi': v['ci95'][1], **{f's{s}': x for s, x in v['per_size'].items()}}
                      for n, v in res['variants'].items()}).T.round(4).to_string())
    log('\npaired differences\n' + pd.DataFrame(paired).T.round(4).to_string())
    if gres:
        log(f'\ngate (stack vs stack without the component; keep at >= {keep_gain})\n' + pd.DataFrame(gres).T.to_string())
    log('\nexact rate 1D-4D (balanced over size, players equal)\n' + pd.DataFrame(exact).T.round(3).to_string())
    if blend:
        log(f'blend weights by fold {res["blend_weights"]}; on all OOF rows {dict(zip(blend, res["blend_full"]))}')
    if val:
        res['val'] = _val_scores(oofs, cf, val, answers, blend, n_boot, seed, min_players, log)
        log(f'\nval ({res["val"]["n"]} queries, {res["val"]["fallback"]} fallback; stacker and blend fitted on all OOF rows)\n'
            + pd.DataFrame({n: {'score': v['overall'], 'lo': v['ci95'][0], 'hi': v['ci95'][1]}
                            for n, v in res['val']['variants'].items()}).T.round(4).to_string())
    if shift:
        r = shift_main(log=log, **shift)
        res['shift'] = {'flagged': [str(c) for c in r.index[r.flag]], 'table': r.reset_index(names='feature').to_dict('records')}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    log(f'wrote {out}')
    return res


TOKEN_KIND = 'm1_tok'                  # token head (eval_subset_tokens --head-out): features from --token-sums, no profiles
AEN_KIND = 'aen'                       # train_aen.py head: query logits from predict_rank --aen-vectors, no profiles
NO_ROWS = (TOKEN_KIND, AEN_KIND)       # component kinds that read no game rows


def _components(heads):
    """Load component heads: plain format-1 A or m1 heads that share profiles and ply step (an m1_tok head reads
    token sums and an aen head game vectors, not game rows: both are left out of that check)."""
    comps = [aggregate.load_head(h) for h in heads]
    for h, c in zip(heads, comps):
        if c.get('kind') in ('blend', 'stack') or 'components' in c:
            raise ValueError(f'{h}: a {c.get("kind")} head cannot be a component (no nesting)')
    rowc = [c for c in comps if c.get('kind') not in NO_ROWS]
    if not rowc:
        raise ValueError('a combined head needs at least one game-row component besides m1_tok / aen')
    if len({(tuple(c['profiles']), c['ply_step']) for c in rowc}) > 1:
        raise ValueError('component heads differ in profiles or ply step: '
                         + '; '.join(f'{h}: {",".join(c["profiles"])} step {c["ply_step"]}' for h, c in zip(heads, comps)))
    return comps


def _save_combined(out, model, kind, heads, comps, **extra):
    cols = sorted(set().union(*[c['cols'] for c in comps]))
    ref = next(c for c in comps if c.get('kind') not in NO_ROWS)
    aggregate.save_head(out, model, kind, [], cols, ref['profiles'], ref['ply_step'], False,
                        components=comps, component_files=[os.path.abspath(h) for h in heads], **extra)


def blend_head(heads, weights, out, log=print):
    """Head file of kind `blend`: the component heads embedded, P ~ prod P_i^w_i."""
    weights = [float(w) for w in weights]
    if len(weights) != len(heads) or any(w < 0 for w in weights):
        raise ValueError(f'need one non-negative weight per head: {len(heads)} heads, weights {weights}')
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError(f'blend weights must sum to 1 (the cross-fit grid does), got {weights} = {sum(weights)}')
    comps = _components(heads)
    _save_combined(out, stack.BlendModel([c['kind'] for c in comps], weights), 'blend', heads, comps, weights=weights)
    log(f'blend {dict(zip(heads, weights))} -> {out}')


def token_subset(oofs, tok_oof):
    """E4 submission construction: the component OOF frames restricted to the token OOF's queries (the 2,000-player
    subset, minus queries dropped for missing token sums), in the token OOF's order, plus the token frame `tok`.
    ValueError when a token query is not in the component OOF."""
    tok = stack.load_oofs([tok_oof], [TOKEN_VARIANT])[TOKEN_VARIANT]
    if TOKEN_VARIANT in oofs:
        raise ValueError(f'a component is already called {TOKEN_VARIANT!r}')
    first = next(iter(oofs.values()))
    at = pd.Series(np.arange(len(first)), index=pd.MultiIndex.from_frame(first[['player_id', 'size', 'draw']]))
    if not at.index.is_unique:
        raise ValueError('component OOF has duplicate (player_id, size, draw) queries')
    pos = at.reindex(pd.MultiIndex.from_frame(tok[['player_id', 'size', 'draw']]))
    if pos.isna().any():
        raise ValueError(f'{int(pos.isna().sum())} token OOF queries are not in the component OOF, e.g. '
                         f'{tuple(tok[["player_id", "size", "draw"]].iloc[int(np.flatnonzero(pos.isna())[0])])}')
    ix = pos.to_numpy().astype(np.int64)
    out = {n: f.iloc[ix].reset_index(drop=True) for n, f in oofs.items()}
    out[TOKEN_VARIANT] = tok
    stack.check_aligned(out)
    return out


TOKEN_VARIANT = 'tok'                  # eval_subset_tokens.TOK


def stack_head(oof_files, variants, heads, out, log=print, token_oof=None, token_head=None):
    """Head file of kind `stack`: the stacker fitted on all OOF rows of `variants`; heads[i] is the refit head
    that stands for variants[i] at prediction time. token_oof / token_head (eval_subset_tokens --tok-oof-out /
    --head-out): the stacker is fitted on the token OOF's subset queries only, over the components + `tok`, and
    the m1_tok head is embedded last (predict_rank feeds it from --token-sums). The head then also carries
    `row_only_model`: the stacker over the row components alone, fitted on all their OOF rows, which predict_rank
    --allow-missing-token-sums uses for a query with no token sums."""
    if len(variants) != len(heads):
        raise ValueError(f'{len(variants)} variants but {len(heads)} heads')
    if bool(token_oof) != bool(token_head):
        raise ValueError('--token-oof and --token-head go together')
    heads = list(heads) + ([token_head] if token_head else [])
    comps = _components(heads)
    oofs = stack.load_oofs(oof_files, list(variants))
    if token_oof:
        if comps[-1].get('kind') != TOKEN_KIND:
            raise ValueError(f'{token_head}: kind {comps[-1].get("kind")}, the token head must be {TOKEN_KIND}')
        n_all = len(next(iter(oofs.values())))
        oofs = token_subset(oofs, token_oof)
        log(f'token component: stacker fitted on {len(oofs[TOKEN_VARIANT])} of {n_all} OOF queries (token OOF subset)')
    if any(c.get('kind') == TOKEN_KIND for c in comps[:len(variants)]):
        raise ValueError(f'an {TOKEN_KIND} head goes in --token-head, with its OOF in --token-oof')
    model = stack.fit_all(oofs)
    extra = {}
    if token_oof:                      # predict_rank's path for a test query without any token sums (opt-in only)
        extra['row_only_model'] = stack.fit_all(stack.load_oofs(oof_files, list(variants)))
    _save_combined(out, model, 'stack', heads, comps, **extra)
    log(f'stack of {dict(zip(model.names, heads))} ({model.logit.nit} iterations, converged {model.logit.converged}) -> {out}')


def cache_matrix(cache, head, log=print):
    """Query features (head['names']) of every cached test query in a predict_rank cache directory."""
    import glob
    Gs, hds, skipped = [], [], 0
    for f in sorted(glob.glob(os.path.join(cache, '*.npz'))):
        with np.load(f, allow_pickle=False) as z:
            cols = [str(c) for c in z['cols']]
            if not set(head['cols']) <= set(cols):
                skipped += 1
                continue
            G = z['G'][:, [cols.index(c) for c in head['cols']]]
            if len(G):
                Gs.append(G)
                hds.append(z['hd'])
    if skipped:
        log(f'{skipped} cache files without the head\'s game columns skipped')
    return aggregate.query_matrix(Gs, hds, head['cols'])[head['names']]


def shift_main(cache, shards, head, features=None, k=20, val_dir=None, out=None, log=print):
    """Opponent-shift check (stack.opponent_shift) of the test pool (predict_rank cache) against the val queries
    (split=val shard rows, through val_matrix) on `features` (default: the head's top-k LightGBM gain features)."""
    h = aggregate.load_head(head)
    if h.get('kind') in ('m1', 'blend', 'stack'):
        raise ValueError(f'{head}: the shift check needs an A head (query features), not {h.get("kind")}')
    feats = list(features) if features else stack.top_gain_features(h['model'], k)
    Xt = cache_matrix(cache, h, log)
    rows = _load(shards)
    val_dir = val_dir or f'{ROOT}/data/val'
    Xv, mv, cnt = val_matrix(rows[rows.split == 'val'].reset_index(drop=True), _bad_keys(shards),
                             pd.read_csv(f'{val_dir}/rank_queries.csv'), pd.read_csv(f'{val_dir}/rank_answers.csv'), h['cols'])
    Xv = Xv[~mv.fb.to_numpy()][h['names']]
    r = stack.opponent_shift(Xv, Xt, feats)
    log(f'opponent shift: {len(Xt)} test queries vs {len(Xv)} val queries {cnt}; flag |shift| > {stack.SHIFT_SD} SD\n'
        + r.round(4).to_string())
    if out:
        r.to_csv(out, index_label='feature')
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('spec')
    s.add_argument('--out', default=f'{ROOT}/runs/rank_full/games.parquet')
    g = sub.add_parser('align')
    g.add_argument('--games', default=f'{ROOT}/runs/rank_full/games.parquet')
    c = sub.add_parser('cv')
    c.add_argument('--shards', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--draws', type=int, default=DRAWS)
    c.add_argument('--heads', default='ridge,lgb')
    c.add_argument('--boot', type=int, default=1000)
    c.add_argument('--oof-out', help='parquet: the shared pseudo-queries with OOF probabilities p_<variant>_<k>')
    c.add_argument('--val-out', help='parquet: val queries with probabilities from the train-split fit')
    c.add_argument('--weight-modes', default='cell', help='cell[,player]: extra modes add <head>_pw variants')
    c.add_argument('--min-players', type=int, default=5, help='score only (rank, size) cells with this many players')
    c.add_argument('--extra', default='', help='parquet[,parquet]: per-game columns (see `b3`) joined to A by game_key')
    c.add_argument('--b3-weight-mode', default='cell', choices=['cell', 'player'],
                   help='weight mode of the B3 variants (follow the mode chosen on the A run); paired with A of that mode')
    c.add_argument('--groups', help='b3_tails,b3_blunder,b3_hd (default: every group in --extra)')
    c.add_argument('--emb', help='directory from `emb`: adds the b1lite group (per-fold PCA of mean embeddings)')
    c.add_argument('--m1', action='store_true', help='add the M1 likelihood-curve head (m1, m1_pw) on the same pseudo-queries')
    c.add_argument('--m1-hd', action='store_true', help='also m1_hd: M1 + hd1_rate, hd1_signed, own_black (V14); implies --m1')
    c.add_argument('--m1-end', action='store_true', help='also m1_hd_end: m1_hd + the end group means (needs --extra end.parquet); implies --m1-hd')
    c.add_argument('--emb-stats', default='mean', help='query stats of the b1lite columns: mean[,std,q10,q50,q90]')
    e = sub.add_parser('emb')
    e.add_argument('--v2', required=True, help='directory written by the v2 consolidate (pos, emb, final)')
    e.add_argument('--shards', required=True, help='A shards (game_key, player_id, fold, split)')
    e.add_argument('--out', required=True)
    e.add_argument('--k', type=int, default=v2feat.EMB_K, help='PCA components per half (h_play, h_pool)')
    e.add_argument('--n-sample', type=int, default=v2feat.EMB_SAMPLE, help='positions per PCA fit')
    e.add_argument('--seed', type=int, default=0)
    b = sub.add_parser('b3')
    b.add_argument('--v2', required=True, help='directory written by the v2 consolidate (pos, emb, final)')
    b.add_argument('--out', required=True)
    r = sub.add_parser('refit')
    r.add_argument('--shards', required=True)
    r.add_argument('--head', required=True, choices=sorted(VARIANT_FIT) + ['m1'])
    r.add_argument('--no-hd', action='store_true')
    r.add_argument('--per-size', action='store_true', help='one head per query size (aggregate.PerSizeModel)')
    r.add_argument('--weight-mode', default='cell', choices=['cell', 'player'])
    r.add_argument('--m1-hd', action='store_true', help='head m1: add hd1_rate, hd1_signed, own_black (V14)')
    r.add_argument('--m1-end', action='store_true', help='head m1: add the end group means (needs --extra end.parquet); implies --m1-hd')
    r.add_argument('--out', required=True)
    r.add_argument('--draws', type=int, default=DRAWS)
    r.add_argument('--extra', default='', help='parquet[,parquet]: per-game columns joined by game_key (as cv --extra; '
                                               'A heads; predict_rank --rows ... --extra joins the test files)')
    st = sub.add_parser('stack')
    st.add_argument('--oof', required=True, help='OOF parquet file(s) from cv --oof-out, comma-separated')
    st.add_argument('--variants', help='[alias=]variant[@file], comma-separated (default: every variant of every file)')
    st.add_argument('--out', required=True)
    st.add_argument('--val', help='val-out parquet file(s) with the same variants')
    st.add_argument('--answers', default=f'{ROOT}/data/val/rank_answers.csv', help='val answers (player_id per question)')
    st.add_argument('--blend', help='components of the log-linear blend (default all when <= 3; "none" for no blend)')
    st.add_argument('--gate', help='components whose leave-one-out gain decides keep ("none" for none)')
    st.add_argument('--keep-gain', type=float, default=KEEP_GAIN)
    st.add_argument('--boot', type=int, default=1000)
    st.add_argument('--min-players', type=int, default=5)
    st.add_argument('--shift-cache', help='predict_rank cache directory (test pool) for the opponent-shift check')
    st.add_argument('--shards', help='A shards with split=val rows (shift check)')
    st.add_argument('--shift-head', help='LightGBM A head whose top-20 gain features are checked')
    st.add_argument('--shift-features', help='text file, one query feature per line (instead of the top-20 gain)')
    sh = sub.add_parser('stack-head')
    sh.add_argument('--oof', required=True)
    sh.add_argument('--variants', required=True)
    sh.add_argument('--heads', required=True, help='refit head files, one per variant, same order')
    sh.add_argument('--token-oof', help='eval_subset_tokens --tok-oof-out: fit on its subset queries, add `tok`')
    sh.add_argument('--token-head', help='eval_subset_tokens --head-out (kind m1_tok), embedded last')
    sh.add_argument('--out', required=True)
    bl = sub.add_parser('blend')
    bl.add_argument('--heads', required=True)
    bl.add_argument('--weights', required=True)
    bl.add_argument('--out', required=True)
    sf = sub.add_parser('shift')
    sf.add_argument('--cache', required=True)
    sf.add_argument('--shards', required=True)
    sf.add_argument('--head', required=True)
    sf.add_argument('--features')
    sf.add_argument('--out')
    a = ap.parse_args()
    if a.cmd == 'spec':
        spec_main(a)
    elif a.cmd == 'align':
        align_main(a)
    elif a.cmd == 'cv':
        cv(a.shards, a.out, a.draws, tuple(a.heads.split(',')), a.boot, min_players=a.min_players, oof_out=a.oof_out, val_out=a.val_out,
           weight_modes=tuple(a.weight_modes.split(',')), extra=[p for p in a.extra.split(',') if p],
           groups=a.groups.split(',') if a.groups else None, b3_mode=a.b3_weight_mode, emb=a.emb,
           emb_stats=tuple(a.emb_stats.split(',')), m1_head=a.m1, m1_hd=a.m1_hd, m1_end=a.m1_end)
    elif a.cmd == 'emb':
        emb_main(a.v2, a.shards, a.out, a.k, a.n_sample, a.seed)
    elif a.cmd == 'b3':
        b3_main(a.v2, a.out)
    elif a.cmd == 'stack':
        opt = lambda v: None if v is None else () if v == 'none' else tuple(v.split(','))       # noqa: E731
        feats = [x.strip() for x in open(a.shift_features) if x.strip()] if a.shift_features else None
        shift = dict(cache=a.shift_cache, shards=a.shards, head=a.shift_head, features=feats) if a.shift_cache else None
        stack_report(a.oof.split(','), a.variants.split(',') if a.variants else None, a.out,
                     val=a.val.split(',') if a.val else None, answers=a.answers, blend=opt(a.blend), gate=opt(a.gate),
                     keep_gain=a.keep_gain, n_boot=a.boot, min_players=a.min_players, shift=shift)
    elif a.cmd == 'stack-head':
        stack_head(a.oof.split(','), a.variants.split(','), a.heads.split(','), a.out, token_oof=a.token_oof,
                   token_head=a.token_head)
    elif a.cmd == 'blend':
        blend_head(a.heads.split(','), [float(w) for w in a.weights.split(',')], a.out)
    elif a.cmd == 'shift':
        feats = [x.strip() for x in open(a.features) if x.strip()] if a.features else None
        shift_main(a.cache, a.shards, a.head, features=feats, out=a.out)
    else:
        refit(a.shards, a.head, a.no_hd, a.out, a.draws, per_size=a.per_size, weight_mode=a.weight_mode, m1_hd=a.m1_hd,
              extra=[p for p in a.extra.split(',') if p], m1_end=a.m1_end)


if __name__ == '__main__':
    main()
