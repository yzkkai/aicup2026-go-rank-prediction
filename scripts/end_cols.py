"""Per-game termination ('end') columns (aicup.endgame) from v2 store directories, for train_rank.py --extra and
predict_rank.py --extra.

usage: end_cols.py --v2 DIR[,DIR...] --games SPEC.parquet --out end.parquet

--games: a games spec with game_key and own_color for every game in the stores (training: runs/rank_full/games.parquet;
test: runs/rank_v2/test_games.parquet from make_test_spec.py). Reads only game_key, side and rank_3k_win of each
pos-*.parquet shard (games never span shards) and the final-*.parquet files. A game in two shards or directories
is an error, as is a game without own_color.
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from aicup import endgame  # noqa: E402


def run(v2_dirs, games, out, log=print):
    own = pd.read_parquet(games, columns=['game_key', 'own_color']).drop_duplicates('game_key').set_index('game_key')['own_color']
    parts = []
    for d in v2_dirs:
        files = sorted(glob.glob(os.path.join(d, 'pos-*.parquet')))
        if not files:
            raise ValueError(f'{d}: no pos-*.parquet')
        for f in files:
            pos = pd.read_parquet(f, columns=endgame.POS_COLS)
            fin = pd.read_parquet(os.path.join(os.path.dirname(f), os.path.basename(f).replace('pos-', 'final-')))
            miss = (set(pos['game_key']) | set(fin['game_key'])) - set(own.index)
            if miss:
                raise ValueError(f'{f}: {len(miss)} games without own_color in {games}, e.g. {sorted(miss)[:3]}')
            parts.append(endgame.game_cols(pos, fin, own))
        log(f'{d}: {len(files)} shards, {sum(len(p) for p in parts)} games so far')
    res = pd.concat(parts, ignore_index=True)
    dup = res['game_key'].duplicated()
    if dup.any():
        raise ValueError(f'{int(dup.sum())} duplicate game_key across shards, e.g. {res.game_key[dup].iloc[0]}')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    res.to_parquet(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    nan = res[list(endgame.COLUMNS)].isna().sum()
    log(f'wrote {out}: {len(res)} games, NaN per column {nan.to_dict()}')
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--v2', required=True, help='comma-separated v2 store directories')
    ap.add_argument('--games', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run([d for d in a.v2.split(',') if d], a.games, a.out)


if __name__ == '__main__':
    main()
