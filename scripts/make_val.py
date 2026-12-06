"""Rebuild the rank validation set to mimic the test format, and write player-grouped folds.

How the frozen files were made (an earlier version of this script, no longer kept; they must
never be rewritten, tests/test_val.py checks their SHA-256):
  heldout_players.txt, pid_candidates.csv, pid_queries.csv, pid_answers.csv
  = 400 player-ID players (100 Black games each as candidates) + 400 rank players (40 per
  rank), all held out of training.
This script only reads those files and writes:
  rank_v1/                 one-time backup of the old rank_queries.csv / rank_answers.csv
                           (the script refuses to run if it already exists)
  rank_players.csv         player_id, rank, usable: held-out players that are not pid players;
                           usable=False for players with < 5 same-colour HD 0/1 games (no query)
  rank_queries.csv         1600 queries, every rank x size cell exactly 40 (sizes 5/10/15/20),
                           4 or 5 queries per usable player, one colour per query, HD 0/1 games
                           only, shuffled rows
  rank_answers.csv         question_id, rank, player_id, draw (the player's query ordinal 0..4),
                           num_games
  rank_folds.parquet       player_id, fold 0..4 for every non-held-out player, stratified by rank

usage: make_val.py --rank-only
"""
import os, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

from aicup.metrics import LEVELS

OUT = f'{ROOT}/data/val'
SIZES = (5, 10, 15, 20)
N_DRAWS, PER_RANK, N_FOLDS = 4, 40, 5
SEED_RANK, SEED_FOLDS = 20261107, 20261108
BIG = 1e6


def query_row(qid, games):
    row = {'question_id': qid, 'num_games': len(games)}
    for i in range(20):
        row[f'sgf_{i + 1}'] = games.sgf_content.iloc[i] if i < len(games) else ''
        row[f'color_{i + 1}'] = games.color.iloc[i] if i < len(games) else ''
    return row


def find_rank_players(df, held):
    cand = pd.read_csv(f'{OUT}/pid_candidates.csv', usecols=['sgf_content'])
    pid = set(df.loc[df.sgf_content.isin(set(cand.sgf_content)), 'player_id'])
    rank_players = sorted(set(held) - pid)
    rp = df.drop_duplicates('player_id').set_index('player_id').loc[rank_players, ['rank']].reset_index()
    assert len(rp) == 400 and (rp['rank'].value_counts().reindex(LEVELS) == PER_RANK).all(), \
        f'expected 400 rank players, 40 per rank, got {len(rp)}: {rp["rank"].value_counts().to_dict()}'
    return rp


def assign_sizes(rp, cap, rng):
    """Per rank: 160 queries (40 per size) over the usable players (cap >= 5), 4 or 5 each, sizes as
    varied as possible per player, restricted players only get sizes they can fill.
    Returns a list of (ordinal, player, size). Fails loudly if a cell cannot be filled."""
    out = []
    for rk, grp in rp[rp.usable].groupby('rank'):
        players = grp.player_id.to_numpy()
        n_q = PER_RANK * len(SIZES)
        extra = n_q - 4 * len(players)
        assert 0 <= extra <= len(players), (rk, len(players))
        full = [p for p in players if cap[p] >= max(SIZES)]
        five = set(rng.choice(full, extra, replace=False)) if extra else set()
        rows = [(p, j) for p in players for j in range(5 if p in five else 4)]
        slots = np.repeat(SIZES, PER_RANK)
        off = {p: int(rng.integers(len(SIZES))) for p in players}
        cost = np.full((len(rows), len(slots)), BIG)
        for i, (p, j) in enumerate(rows):
            for k, s in enumerate(slots):
                if cap[p] >= s:
                    pref = SIZES[(off[p] + j) % len(SIZES)]  # rotate sizes to vary them
                    cost[i, k] = rng.random() * 0.5 + (0.0 if s == pref else 1.0)
        r, c = linear_sum_assignment(cost)
        if (cost[r, c] >= BIG).any():
            bad = sorted({rows[i][0] for i in r[cost[r, c] >= BIG]})
            sys.exit(f'BLOCKED rank {rk}: cannot fill all size cells; players {[(p, cap[p]) for p in bad]}')
        for i, k in zip(r, c):
            out.append((rows[i][1], rows[i][0], int(slots[k])))
    return out


def main():
    dst = f'{OUT}/rank_v1'
    if os.path.exists(dst):
        sys.exit(f'{dst} exists: refusing to overwrite the backup (and the rebuilt files)')
    df = pd.read_parquet(f'{ROOT}/data/train.parquet')
    held = open(f'{OUT}/heldout_players.txt').read().split()
    rp = find_rank_players(df, held)

    # eligible games per player and colour: HD 0 or 1 only
    sub = df[df.player_id.isin(set(rp.player_id))].copy()
    sub['hd'] = sub.sgf_content.str.extract(r'HD\[(\d+)\]')[0].fillna('0').astype(int)
    sub = sub[sub.hd.isin([0, 1])]
    cnt = sub.groupby(['player_id', 'color']).size().unstack(fill_value=0).reindex(rp.player_id, fill_value=0)
    cnt = cnt.reindex(columns=['B', 'W'], fill_value=0)
    colour = np.where(cnt.B >= cnt.W, 'B', 'W')
    colour = pd.Series(colour, index=cnt.index)
    cap = {p: int(cnt.loc[p, colour[p]]) for p in cnt.index}
    restricted = {p: n for p, n in cap.items() if min(SIZES) <= n < max(SIZES)}
    excluded = {p: n for p, n in cap.items() if n < min(SIZES)}
    rp['usable'] = ~rp.player_id.isin(set(excluded))

    rng = np.random.default_rng(SEED_RANK)
    sizes = assign_sizes(rp, cap, rng)
    rank_of = rp.set_index('player_id')['rank']
    pool = {p: g for p, g in sub.groupby('player_id')}

    queries, answers = [], []
    for d, p, k in sizes:
        g = pool[p]
        g = g[g.color == colour[p]]
        g = g.iloc[rng.choice(len(g), k, replace=False)]
        queries.append(query_row('', g))
        answers.append({'rank': rank_of[p], 'player_id': p, 'draw': d, 'num_games': k})
    order = rng.permutation(len(queries))  # shuffle so row order leaks nothing
    for n, i in enumerate(order):
        qid = f'val_r_{n:04d}'
        queries[i]['question_id'] = qid
        answers[i]['question_id'] = qid
    qdf = pd.DataFrame([queries[i] for i in order])
    adf = pd.DataFrame([answers[i] for i in order])[['question_id', 'rank', 'player_id', 'draw', 'num_games']]

    os.makedirs(dst)
    for n in ('rank_queries.csv', 'rank_answers.csv'):
        shutil.copy2(f'{OUT}/{n}', f'{dst}/{n}')
    rp.to_csv(f'{OUT}/rank_players.csv', index=False)
    qdf.to_csv(f'{OUT}/rank_queries.csv', index=False)
    adf.to_csv(f'{OUT}/rank_answers.csv', index=False)

    # player-grouped folds for training players, stratified by rank
    frng = np.random.default_rng(SEED_FOLDS)
    tr = df.drop_duplicates('player_id')[['player_id', 'rank']]
    tr = tr[~tr.player_id.isin(set(held))].sort_values('player_id')
    parts = []
    for rk, g in tr.groupby('rank'):
        g = g.iloc[frng.permutation(len(g))].copy()
        g['fold'] = np.arange(len(g)) % N_FOLDS
        parts.append(g)
    folds = pd.concat(parts)[['player_id', 'fold']].sort_values('player_id').reset_index(drop=True)
    folds.to_parquet(f'{OUT}/rank_folds.parquet', index=False)

    # report
    print(f'queries {len(adf)} | per size {adf.num_games.value_counts().sort_index().to_dict()}')
    print(f'per rank {adf["rank"].value_counts().reindex(LEVELS).to_dict()}')
    print(f'per rank x size cells: {sorted(adf.groupby(["rank", "num_games"]).size().unique())}')
    print(f'excluded players (max fillable colour games < 5), kept held out, usable=False: {excluded}')
    per_player = adf.groupby(['rank', 'player_id']).size()
    for rk in LEVELS:
        print(f'  {rk}: queries/player {per_player[rk].value_counts().sort_index().to_dict()}'
              f' | distinct sizes/player {adf[adf["rank"] == rk].groupby("player_id").num_games.nunique().value_counts().sort_index().to_dict()}')
    hd1 = np.array([[sgf.count('HD[1]') for sgf in row[[f"sgf_{i + 1}" for i in range(20)]]] for _, row in qdf.iterrows()]).sum(1)
    tot = adf.num_games.to_numpy()
    print(f'HD1 share overall {hd1.sum() / tot.sum():.3f} | per size ' +
          str({s: round(float(hd1[tot == s].sum() / tot[tot == s].sum()), 3) for s in SIZES}))
    print(f'players restricted in sizes (max fillable < 20): {len(restricted)} {restricted}')
    print(f'folds: {len(folds)} players, sizes {folds.fold.value_counts().sort_index().to_dict()}')


if __name__ == '__main__':
    if sys.argv[1:] != ['--rank-only']:
        sys.exit(__doc__)
    main()
