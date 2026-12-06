"""Track F extra-games spec: more games per CV-pool player for the AEN store, in the store-spec format.

  make_plus_spec.py --store-spec runs/rank_full/games.parquet --train data/cache/train.parquet --cap 30
                    [--prev runs/rank_plus/tier1.parquet] --seed 20261112 --out runs/rank_plus/tier1.parquet
      new games only: every CV-pool player (a player of the store's split=train rows, never one that also has val /
      held-out rows) is filled up to `cap` games counting the store's games and those of --prev; the extra games are
      drawn at random from the player's other HD 0/1 games of the train table. Rows: table, game_idx, game_key
      (train:<game_idx>), own_color, hd, player_id, rank, fold (the player's store fold), split='train', sgf='', and
      n_own_full / n_opp_full (per-side move counts of the whole game, aicup.rrdata.full_side_counts).
  make_plus_spec.py --combine --store-spec runs/rank_full/games.parquet --tiers T1[,T2] --out runs/rank_plus/games_plus.parquet
      the store spec (n_*_full = NaN: its games are stored at ply step 1) followed by the tiers; for aenstore.append
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

MAX_HD = 1
COLS = ['table', 'game_idx', 'game_key', 'own_color', 'hd', 'player_id', 'rank', 'fold', 'split', 'sgf']


def cv_players(store_spec):
    """{player_id: fold} of the CV pool: players of the split=train rows, minus any player with other rows."""
    tr = store_spec[store_spec['split'] == 'train']
    other = set(store_spec.loc[store_spec['split'] != 'train', 'player_id'])
    folds = tr.groupby('player_id')['fold'].nunique()
    if (folds > 1).any():
        raise ValueError(f'players with several folds: {list(folds[folds > 1].index[:3])}')
    f = tr.groupby('player_id')['fold'].first()
    return {p: int(v) for p, v in f.items() if p not in other}


def plan_tier(store_spec, train, cap, seed, prev=None):
    """New-game rows (COLS, no full counts yet) filling each CV-pool player to `cap` games."""
    players = cv_players(store_spec)
    used = set(store_spec.loc[store_spec['table'] == 'train', 'game_idx'].astype(int))
    have = store_spec[store_spec['split'] == 'train'].groupby('player_id').size().to_dict()
    if prev is not None and len(prev):
        used |= set(prev['game_idx'].astype(int))
        for p, c in prev.groupby('player_id').size().items():
            have[p] = have.get(p, 0) + int(c)
    pool = train[(train['hd'] <= MAX_HD) & train['player_id'].isin(players) & ~train.index.isin(used)]
    by_player = {p: g.index.to_numpy() for p, g in pool.groupby('player_id')}
    rng = np.random.default_rng(seed)
    picks = []
    for p in sorted(players):
        cands = np.sort(by_player.get(p, np.zeros(0, np.int64)))
        k = min(max(cap - have.get(p, 0), 0), len(cands))
        if k:
            picks.append(np.sort(rng.choice(cands, k, replace=False)))
    idx = np.concatenate(picks) if picks else np.zeros(0, np.int64)
    t = train.loc[idx]
    return pd.DataFrame({'table': 'train', 'game_idx': idx.astype(np.int64), 'game_key': [f'train:{i}' for i in idx],
                         'own_color': t['color'].to_numpy(), 'hd': t['hd'].to_numpy().astype(np.int64),
                         'player_id': t['player_id'].to_numpy(), 'rank': t['rank'].to_numpy(),
                         'fold': t['player_id'].map(players).to_numpy().astype(np.int64), 'split': 'train',
                         'sgf': ''})[COLS]


def combine(store_spec, tiers):
    """Store spec (n_*_full NaN) + the tier frames; ValueError on a repeated game_key."""
    sp = store_spec.copy()
    sp['n_own_full'] = np.nan
    sp['n_opp_full'] = np.nan
    out = pd.concat([sp, *tiers], ignore_index=True)
    dup = out['game_key'][out['game_key'].duplicated()]
    if len(dup):
        raise ValueError(f'{len(dup)} game_keys repeated, e.g. {dup.iloc[0]}')
    return out


def with_full_counts(new, tables, log=print):
    """`new` plus n_own_full / n_opp_full; a game that cannot be replayed is dropped (count and first keys logged)."""
    from aicup import rrdata
    keep, rows, bad = [], [], []
    for i in range(len(new)):
        try:
            fc = rrdata.full_side_counts(new.iloc[[i]], tables)
        except ValueError:
            bad.append(new['game_key'].iloc[i])
            continue
        keep.append(i)
        rows.append(fc[['n_own_full', 'n_opp_full']].to_numpy()[0])
    if bad:
        log(f'dropped {len(bad)} games that cannot be replayed, e.g. {bad[:5]}')
    out = new.iloc[keep].reset_index(drop=True)
    out[['n_own_full', 'n_opp_full']] = np.array(rows, np.int64).reshape(-1, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store-spec', required=True)
    ap.add_argument('--train')
    ap.add_argument('--cap', type=int)
    ap.add_argument('--prev')
    ap.add_argument('--seed', type=int, default=20261112)
    ap.add_argument('--combine', action='store_true')
    ap.add_argument('--tiers', help='with --combine: comma separated tier spec files')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sp = pd.read_parquet(a.store_spec)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.combine:
        out = combine(sp, [pd.read_parquet(t) for t in a.tiers.split(',') if t])
        out.to_parquet(a.out, index=False)
        print(f'{len(out)} games -> {a.out}')
        return
    if a.train is None or a.cap is None:
        ap.error('--train and --cap are required without --combine')
    new = plan_tier(sp, pd.read_parquet(a.train), a.cap, a.seed, pd.read_parquet(a.prev) if a.prev else None)
    new = with_full_counts(new, {})
    new.to_parquet(a.out, index=False)
    print(f'{len(new)} new games for {new.player_id.nunique()} players (cap {a.cap}) -> {a.out}')


if __name__ == '__main__':
    main()
