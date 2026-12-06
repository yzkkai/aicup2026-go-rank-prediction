"""Track F extra-games spec (scripts/make_plus_spec.py)."""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location('make_plus_spec', f'{ROOT}/scripts/make_plus_spec.py')
mps = importlib.util.module_from_spec(_s)
_s.loader.exec_module(mps)


def make(n_by_player, stored, hd_of=None, others=()):
    """train frame (index = game_idx) with n games per player; store spec holding `stored[player]` of them."""
    rows, pid_of = [], {}
    for p, n in n_by_player.items():
        for k in range(n):
            rows.append({'player_id': p, 'game_id': f'g{len(rows)}', 'rank': '3D', 'color': 'BW'[k % 2],
                         'hd': (hd_of or {}).get((p, k), 0)})
            pid_of.setdefault(p, []).append(len(rows) - 1)
    train = pd.DataFrame(rows)
    srows = []
    for p, k in stored.items():
        for i in pid_of[p][:k]:
            srows.append({'table': 'train', 'game_idx': i, 'game_key': f'train:{i}', 'own_color': train.color[i],
                          'hd': 0, 'player_id': p, 'rank': '3D', 'fold': int(p[1:]) % 5, 'split': 'train', 'sgf': ''})
    for j, (p, split) in enumerate(others):                                 # val / held-out games (inline sgf)
        srows.append({'table': '', 'game_idx': -1, 'game_key': f'{split}:{j}', 'own_color': 'B', 'hd': 0, 'player_id': p,
                      'rank': '3D', 'fold': -1, 'split': split, 'sgf': '(;B[aa])'})
    return train, pd.DataFrame(srows)


def test_cap_counts_store_games():
    train, sp = make({'p1': 40, 'p2': 50, 'p3': 30}, {'p1': 18, 'p2': 18, 'p3': 18})
    new = mps.plan_tier(sp, train, 40, seed=1)
    n = new.groupby('player_id').size().to_dict()
    assert n == {'p1': 22, 'p2': 22, 'p3': 12}                                # cap 40 - 18 stored; p3 only has 30 games


def test_cap_counts_games_of_hd_filter_and_rows_format():
    hd = {('p1', k): 2 for k in range(20, 30)} | {('p1', k): 1 for k in range(10, 14)}
    train, sp = make({'p1': 30}, {'p1': 5}, hd_of=hd)
    new = mps.plan_tier(sp, train, 60, seed=2)
    assert (train.loc[new.game_idx, 'hd'] <= 1).all() and len(new) == 30 - 5 - 10      # HD >= 2 never drawn
    assert list(new.columns) == mps.COLS and (new.split == 'train').all() and (new.table == 'train').all()
    assert (new.game_key == 'train:' + new.game_idx.astype(str)).all() and (new.fold == 1).all()
    assert (new.own_color.to_numpy() == train.loc[new.game_idx, 'color'].to_numpy()).all()


def test_no_store_duplicates():
    train, sp = make({f'p{i}': 25 for i in range(6)}, {f'p{i}': 10 for i in range(6)})
    new = mps.plan_tier(sp, train, 40, seed=3)
    assert not set(new.game_idx) & set(sp.game_idx) and new.game_idx.is_unique


def test_only_cv_pool_players():
    train, sp = make({'p1': 30, 'p2': 30, 'p3': 30, 'p4': 30}, {'p1': 10, 'p2': 10},
                     others=[('p3', 'val'), ('p4', 'heldout'), ('p2', 'heldout')])
    new = mps.plan_tier(sp, train, 20, seed=4)
    # p3, p4 have no train-split store rows; p2 also has held-out rows -> not in the pool
    assert set(new.player_id) == {'p1'}


def test_tier2_disjoint_from_tier1():
    train, sp = make({f'p{i}': 70 for i in range(5)}, {f'p{i}': 10 for i in range(5)})
    t1 = mps.plan_tier(sp, train, 40, seed=5)
    t2 = mps.plan_tier(sp, train, 60, seed=6, prev=t1)
    assert not set(t1.game_idx) & set(t2.game_idx) and not set(t2.game_idx) & set(sp.game_idx)
    assert (t2.groupby('player_id').size() == 20).all()                       # 60 - 10 stored - 30 in tier 1
    assert (pd.concat([t1, t2]).groupby('player_id').size() == 50).all()
    assert mps.plan_tier(sp, train, 40, seed=5).equals(t1)                    # seeded


def test_combine_adds_nan_full_counts_and_rejects_duplicates():
    train, sp = make({'p1': 30}, {'p1': 5})
    t1 = mps.plan_tier(sp, train, 20, seed=7)
    t1[['n_own_full', 'n_opp_full']] = 7
    out = mps.combine(sp, [t1])
    assert len(out) == len(sp) + len(t1) and out.n_own_full.iloc[:len(sp)].isna().all()
    assert (out.n_own_full.iloc[len(sp):] == 7).all()
    with pytest.raises(ValueError, match='repeated'):
        mps.combine(sp, [t1, t1])


def test_bad_game_dropped_with_log():
    sp = pd.DataFrame({'game_key': ['a', 'b', 'c'], 'own_color': ['B', 'W', 'B'], 'hd': 0,
                       'sgf': ['(;B[aa];W[bb];B[cc])', '(;GM[1])', '(;B[dd];W[ee])']})
    msgs = []
    out = mps.with_full_counts(sp, {}, log=msgs.append)
    assert out.game_key.tolist() == ['a', 'c'] and out.n_own_full.tolist() == [2, 1] and out.n_opp_full.tolist() == [1, 1]
    assert len(msgs) == 1 and 'dropped 1' in msgs[0] and "'b'" in msgs[0]
