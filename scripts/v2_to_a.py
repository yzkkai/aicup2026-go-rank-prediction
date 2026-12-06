"""A-format per-game shards from v2 stores (aicup.v2rows), for train_rank.py cv/refit and predict_rank.py --rows.

usage: v2_to_a.py --parts DIR[,DIR...] --games SPEC[,SPEC...] --out DIR [--allow-partial]

--parts: v2 run directories (disjoint slices of one games spec, same profiles / ply step / code / checkpoint).
--games: the combined spec, or one spec per part in --parts order (checked against each part's manifest).
Every spec game must be committed (as a row or as bad) unless --allow-partial; the counts are printed.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from aicup import v2rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', required=True)
    ap.add_argument('--games', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--allow-partial', action='store_true', help='run on the committed shards so far')
    a = ap.parse_args()
    v2rows.v2_to_a(a.parts.split(','), a.games.split(','), a.out, a.allow_partial, log=lambda m: print(m, flush=True))


if __name__ == '__main__':
    main()
