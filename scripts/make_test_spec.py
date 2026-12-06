"""Games spec of the rank test set for extract_v2.py (predict_rank.spec_of_tests), so test rows come from the same
v2 extractor and v2_to_a as the training rows.

usage: make_test_spec.py --tests data/tests/rank/tests --out runs/rank_v2/test_games.parquet

One row per test game, columns of runs/rank_full/games.parquet plus `pool`; game_key <question_id>|<i> (i from 0),
as predict_rank --rows looks them up.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
sys.path.insert(0, f'{ROOT}/scripts')
import predict_rank  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tests', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    spec = predict_rank.spec_of_tests(a.tests)
    n_games = sum(len(g) for _, g in predict_rank.read_queries(a.tests))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    spec.to_parquet(a.out)
    print(f'{len(spec)} games of {spec.player_id.nunique()} queries ({n_games - len(spec)} left out as bad) -> {a.out}')
    print(spec.drop_duplicates('player_id').pool.value_counts().to_string())


if __name__ == '__main__':
    main()
