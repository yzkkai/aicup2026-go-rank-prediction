"""Rank kill test: can per-game HumanSL likelihoods predict a player's rank at all?

  killtest_rank.py spec    [--out runs/killtest/games.parquet]   (local: needs data/cache/train.parquet)
      40 players per rank (>= 20 same-colour HD 0/1 games each), 20 games each, fixed seed -> games spec
      for scripts/extract_likelihoods.py; prints counts and the exact extract command.
  killtest_rank.py align   [--games runs/killtest/games.parquet]   (run on both machines; digests must match)
  killtest_rank.py report  --shards runs/killtest/shards [--out runs/killtest/report.json]
      player-grouped 5-fold CV with the ridge head: overall and per size, own / opp / both, profile
      families and pairs, mean logp by rank and profile, paired differences (bootstrap over players),
      confusion table and the best-constant floor.
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aicup import aggregate  # noqa: E402
from aicup.metrics import LEVELS  # noqa: E402

PROFILES = ['rank_10k', 'rank_3k', 'rank_2d', 'rank_6d', 'preaz_3k', 'preaz_2d', 'fox_3k', 'fox_2d']
FAMILIES = {f: [p for p in PROFILES if p.startswith(f + '_')] for f in ('rank', 'preaz', 'fox')}
PAIRS = {f: [f'{f}_3k', f'{f}_2d'] for f in ('rank', 'preaz', 'fox')}
SIZES = (5, 10, 15, 20)
PER_RANK, GAMES, MIN_GAMES, SPEC_SEED, REPORT_SEED = 40, 20, 20, 20261107, 0


def build_spec(train, folds, per_rank=PER_RANK, games_per_player=GAMES, seed=SPEC_SEED):
    """Games spec: per rank `per_rank` players from `folds` with >= games_per_player same-colour HD 0/1
    games (colour drawn at random when both qualify), `games_per_player` random such games each.
    `game_idx` is the row position in `train` (same order as the MoveStore); game_key is
    'train:<game_idx>' because game_id restarts for every rank in the real table."""
    rng = np.random.default_rng(seed)
    t = train[['player_id', 'game_id', 'rank', 'color', 'hd']].reset_index(drop=True)
    t['game_idx'] = np.arange(len(t))
    fold_of = folds.set_index('player_id')['fold']
    ok = t[t.hd.isin([0, 1]) & t.player_id.isin(fold_of.index)]
    size = ok.groupby(['player_id', 'color']).size()
    size = size[size >= games_per_player].reset_index()[['player_id', 'color']]
    out = []
    for rank in LEVELS:
        pids = np.sort(ok[ok['rank'] == rank].player_id.unique())
        cand = {p: sorted(g.color.tolist()) for p, g in size[size.player_id.isin(pids)].groupby('player_id')}
        names = sorted(cand)
        if len(names) < per_rank:
            raise ValueError(f'rank {rank}: only {len(names)} eligible players, need {per_rank}')
        for p in rng.choice(names, per_rank, replace=False):
            col = cand[p][rng.integers(len(cand[p]))]
            g = ok[(ok.player_id == p) & (ok.color == col)]
            g = g.iloc[np.sort(rng.choice(len(g), games_per_player, replace=False))]
            out.append(pd.DataFrame({'table': 'train', 'game_idx': g.game_idx.to_numpy(),
                                     'game_key': ('train:' + g.game_idx.astype(str)).to_numpy(), 'own_color': col,
                                     'hd': g.hd.to_numpy(), 'player_id': p, 'rank': rank,
                                     'fold': int(fold_of[p])}))
    return pd.concat(out, ignore_index=True)


SERVER_DIR = os.environ.get('AICUP_SERVER_DIR', '.')        # checkout on the GPU server
SERVER_PY = os.environ.get('AICUP_SERVER_PY', 'python')      # python with torch on the GPU server


def extract_command(games='runs/killtest/games.parquet', out='runs/killtest/shards', profiles=PROFILES, step=5,
                    log='runs/killtest/extract.log'):
    """Server command, correct as printed: GPU 1 only, server venv, run from the checkout."""
    return (f'cd {SERVER_DIR} && umask 077 && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src {SERVER_PY} -W ignore '
            f'scripts/extract_likelihoods.py --games {games} --profiles {",".join(profiles)} --ply-step {step} '
            f'--out {out} > {log} 2>&1')


def align_digest(store, game_idx):
    """sha256 of the concatenated moves of `game_idx` games in order: equal on two machines only if
    game_idx addresses the same games there."""
    import hashlib
    h = hashlib.sha256()
    for i in game_idx:
        h.update(store.game(int(i)).tobytes())
    return h.hexdigest()


def align_main(a):
    from aicup.store import MoveStore
    spec = pd.read_parquet(a.games)
    if 'table' in spec:                                     # full spec: only the rows that index the store
        spec = spec[spec.table == 'train']
    st = MoveStore.load(f'{ROOT}/data/cache/train.npz')     # no rebuild, no data/train.parquet needed
    print(f'{len(st)} games in store, {len(spec)} spec rows')
    print('align sha256', align_digest(st, spec.game_idx.to_numpy()))


def spec_main(a):
    train = pd.read_parquet(f'{ROOT}/data/cache/train.parquet')
    folds = pd.read_parquet(f'{ROOT}/data/val/rank_folds.parquet')
    spec = build_spec(train, folds)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    spec.to_parquet(a.out)
    one = spec.drop_duplicates('player_id')
    print(f'{len(spec)} games, {len(one)} players -> {a.out}')
    print(pd.crosstab(one['rank'], one.own_color).reindex(LEVELS))
    print('\nrun on the GPU machine:\n  ' + extract_command())


def _bootstrap(d, n_boot, rng):
    m = rng.integers(len(d), size=(n_boot, len(d)))
    means = d[m].mean(1)
    return {'mean': float(d.mean()), 'ci95': [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def _player_scores(meta, pq):
    return pd.Series(pq).groupby(meta.player_id.to_numpy()).mean().sort_index()


def report(shards, out, draws=20, seed=REPORT_SEED, n_boot=1000, log=print):
    rows = aggregate.load_shards(shards)
    rng = np.random.default_rng(seed)
    X, meta = aggregate.pseudo_queries(rows, SIZES, draws, rng)

    def cv(cols):
        return aggregate.cross_val(X[cols], meta, aggregate.fit_ridge)

    cols = list(X.columns)
    sel = aggregate.select_columns
    runs = {'both': cv(cols), 'own': cv(sel(cols, side='own')), 'opp': cv(sel(cols, side='opp'))}
    for f, ps in FAMILIES.items():
        runs[f'family_{f}'] = cv(sel(cols, profiles=ps))
    for f, ps in PAIRS.items():
        runs[f'pair_{f}'] = cv(sel(cols, profiles=ps))
    main = runs['both']
    y = meta.y.to_numpy()

    # mean own-side logp per game (average of the three phase means), by rank and profile
    lp = pd.DataFrame({p: rows[[f'own_{ph}_mean_{p}' for ph in ('p0', 'p1', 'p2')]].mean(axis=1) for p in PROFILES})
    lp['rank'] = rows['rank'].to_numpy()
    mean_logp = {r: {p: float(v) for p, v in lp[lp['rank'] == r][PROFILES].mean().items()}
                 for r in LEVELS if (lp['rank'] == r).any()}

    ps = {k: _player_scores(meta, r['per_query']) for k, r in runs.items()}
    brng = np.random.default_rng(seed + 1)
    pairs = [('both_vs_own', 'both', 'own'), ('both_vs_opp', 'both', 'opp'),
             ('rank_vs_fox', 'pair_rank', 'pair_fox'), ('rank_vs_preaz', 'pair_rank', 'pair_preaz'),
             ('preaz_vs_fox', 'pair_preaz', 'pair_fox')]
    paired = {n: _bootstrap((ps[a] - ps[b]).to_numpy(), n_boot, brng) for n, a, b in pairs}

    pred = aggregate.expected_score_decode(main['probs'])
    conf = pd.crosstab(pd.Series(y).map(lambda i: LEVELS[i]).rename('true'),
                       pd.Series(pred).map(lambda i: LEVELS[i]).rename('pred')).reindex(
        index=LEVELS, columns=LEVELS, fill_value=0)
    const = [float(((y == c) * 1.0 + (np.abs(y - c) == 1) * math.exp(-1)).mean()) for c in range(len(LEVELS))]

    sizes = meta['size'].to_numpy()
    both_ci = {'overall': _bootstrap(ps['both'].to_numpy(), n_boot, brng)}
    for s in SIZES:
        both_ci[str(s)] = _bootstrap(_player_scores(meta[sizes == s], main['per_query'][sizes == s]).to_numpy(),
                                     n_boot, brng)
    res = {'overall': {'score': main['score'], 'exact': float((pred == y).mean()), 'ci95': both_ci['overall']['ci95']},
           'both_ci': both_ci,
           'per_size': {str(s): v for s, v in main['per_size'].items()},
           'sides': {k: {'score': runs[k]['score'], 'per_size': {str(s): v for s, v in runs[k]['per_size'].items()}}
                     for k in ('own', 'opp', 'both')},
           'families': {f: {'score': runs[f'family_{f}']['score']} for f in FAMILIES},
           'pairs': {f: {'score': runs[f'pair_{f}']['score']} for f in PAIRS},
           'mean_logp': mean_logp, 'paired': paired,
           'confusion': {r: {c: int(conf.loc[r, c]) for c in LEVELS} for r in LEVELS},
           'constant_floor': max(const), 'n_queries': int(len(meta)), 'n_players': int(meta.player_id.nunique())}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)

    log(f"queries {res['n_queries']}, players {res['n_players']}; best-constant floor {res['constant_floor']:.4f}")
    log(f"overall (ridge, both sides, 8 profiles): {main['score']:.4f}  exact {res['overall']['exact']:.4f}")
    log('\nheadline score, bootstrap over players (95% CI)')
    log(pd.DataFrame(both_ci).T.to_string())
    log('\nscore by query size')
    log(pd.DataFrame({k: runs[k]['per_size'] for k in ('both', 'own', 'opp')}).round(4).to_string())
    log('\nscore by feature set')
    log(pd.Series({k: v['score'] for k, v in runs.items()}).round(4).to_string())
    log('\nmean own logp by rank (rows) and profile (columns)')
    log(pd.DataFrame(mean_logp).T.round(3).to_string())
    log('\npaired score differences (bootstrap over players, 95% CI)')
    log(pd.DataFrame(paired).T.to_string())
    log('\nconfusion (true rows, predicted columns)')
    log(conf.to_string())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('spec')
    s.add_argument('--out', default=f'{ROOT}/runs/killtest/games.parquet')
    g = sub.add_parser('align')
    g.add_argument('--games', default=f'{ROOT}/runs/killtest/games.parquet')
    r = sub.add_parser('report')
    r.add_argument('--shards', required=True)
    r.add_argument('--out', default=f'{ROOT}/runs/killtest/report.json')
    r.add_argument('--draws', type=int, default=20)
    r.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == 'spec':
        spec_main(a)
    elif a.cmd == 'align':
        align_main(a)
    else:
        report(a.shards, a.out, draws=a.draws, n_boot=a.boot)


if __name__ == '__main__':
    main()
