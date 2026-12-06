"""v2 store -> A-format per-game rows (aicup.v2rows, scripts/v2_to_a.py) and the multi-part v2 consolidate."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import train_rank  # noqa: E402
from aicup import aggregate, extract, m1, v2, v2rows  # noqa: E402
from test_v2 import PROFILES, QUIET, StubModel, fake_profile_row, read_run, sgf, stub_features  # noqa: E402,F401

NAMES = ['rank_10k', 'rank_3k', 'rank_2d', 'rank_6d']


# ---------- a_rows_from_pos: parity with extract.game_row ----------

def v2_pos(key, logp, own_black, hd, names):
    """v2-style pos rows of one game whose moves are all sampled (step 1): Black on even plies."""
    n = len(logp)
    plies = np.arange(n)
    black = plies % 2 == 0
    own = black == own_black
    df = pd.DataFrame({'game_key': key, 'ply': plies.astype(np.int16), 'side': np.where(own, 'own', 'opp').astype(object),
                       'phase': v2._phase(plies), 'hd': np.int8(hd)})
    for j, p in enumerate(names):
        df[f'{p}_logp'] = logp[:, j]
        df[f'{p}_rank'] = np.int16(1)
    return df


@pytest.mark.parametrize('own_color', ['B', 'W'])
@pytest.mark.parametrize('hd', [0, 1])
def test_a_rows_match_game_row(own_color, hd):
    rng = np.random.default_rng(3 + hd)
    lens = (1, 2, 37, 50, 51, 149, 150, 151, 263)
    logps = {f'g{i}': rng.normal(-2, 1, (n, len(NAMES))).astype(np.float32) for i, n in enumerate(lens)}
    pos = pd.concat([v2_pos(k, lp, own_color == 'B', hd, NAMES) for k, lp in logps.items()], ignore_index=True)
    pos = pos.sample(frac=1, random_state=0).reset_index(drop=True)          # row order must not matter
    games = pd.DataFrame({'table': 'train', 'game_idx': np.arange(len(lens)), 'game_key': list(logps),
                          'own_color': own_color, 'hd': hd, 'player_id': 'p', 'rank': '3D', 'fold': 2,
                          'split': 'train', 'sgf': ''})
    rows = v2rows.a_rows_from_pos(pos, games, NAMES)
    assert rows.game_key.tolist() == list(logps)                              # spec order
    assert list(rows.columns[:9]) == ['table', 'game_idx', 'game_key', 'own_color', 'hd', 'player_id', 'rank',
                                      'fold', 'split']
    assert 'sgf' not in rows
    for (k, lp), n in zip(logps.items(), lens):
        plies = np.arange(n)
        want = extract.game_row(lp, plies, plies % 2 == 0, own_color == 'B', NAMES)
        r = rows.set_index('game_key').loc[k]
        assert r.n_moves == n and r.n_plies == n and r.hd == hd and r['rank'] == '3D'
        for c, v in want.items():
            if np.isnan(v):
                assert np.isnan(r[c]), c
            else:
                assert abs(r[c] - v) < 1e-9, c


def test_a_rows_refuse_gaps_and_unknown_games():
    lp = np.zeros((10, len(NAMES)), np.float32)
    pos = v2_pos('g0', lp, True, 0, NAMES)
    games = pd.DataFrame({'game_key': ['g0'], 'own_color': ['B'], 'hd': [0]})
    with pytest.raises(ValueError, match='plies'):
        v2rows.a_rows_from_pos(pos.drop(index=4), games, NAMES)
    with pytest.raises(ValueError, match='not in the games spec'):
        v2rows.a_rows_from_pos(pos.assign(game_key='zz'), games, NAMES)
    with pytest.raises(ValueError, match='final'):                         # n_moves from the final row disagrees
        v2rows.a_rows_from_pos(pos, games, NAMES, final=pd.DataFrame({'game_key': ['g0'], 'n_moves': [12]}))


# ---------- two-part fake v2 store ----------

LENS = [30, 200, 7, 61, 40, 90, 120, 55, 33]               # 7 moves: unreplayable (bad)


def make_split_spec(tmp_path, n=9):
    """A combined spec with A's columns and its alternate-row halves (as runs/rank_v2/games_part{0,1})."""
    spec = pd.DataFrame({'table': '', 'game_idx': -1, 'game_key': [f'g{i}' for i in range(n)],
                         'own_color': ['B', 'W', 'W', 'B', 'B', 'W', 'B', 'W', 'B'][:n], 'hd': [0, 1] * 4 + [0],
                         'player_id': [f'p{i % 3}' for i in range(n)], 'rank': '1D', 'fold': [i % 3 for i in range(n)],
                         'split': 'train', 'sgf': [sgf(m) for m in LENS[:n]]})
    spec.to_parquet(tmp_path / 'games.parquet')
    for k in (0, 1):
        spec.iloc[k::2].reset_index(drop=True).to_parquet(tmp_path / f'games_part{k}.parquet')
    return spec


def run_parts(tmp_path, profiles=PROFILES, step=1):
    make_split_spec(tmp_path)
    for k in (0, 1):
        v2.run(tmp_path / f'games_part{k}.parquet', profiles, step, tmp_path / f'part{k}', StubModel(), shard_size=2,
               feature_iter=stub_features, **QUIET)
    return [str(tmp_path / 'part0'), str(tmp_path / 'part1')]


def test_v2_to_a_two_parts_gives_m1_sums_of_the_logp(tmp_path):
    parts = run_parts(tmp_path)
    tot = v2rows.v2_to_a(parts, [str(tmp_path / 'games.parquet')], str(tmp_path / 'a'), **QUIET)
    assert tot == {'games': 9, 'rows': 8, 'bad': 1, 'missing': 0, 'shards': 5}
    man = json.load(open(tmp_path / 'a' / 'manifest.json'))
    assert man['ply_step'] == 1 and man['profiles'] == PROFILES
    assert man['games_sha256'] == extract._sha256(tmp_path / 'games.parquet')
    assert len(man['parts']) == 2 and man['parts'][0]['manifest']['code_version'] == v2.V2_VERSION
    rows = train_rank._load(str(tmp_path / 'a'))
    assert sorted(rows.game_key) == sorted(f'g{i}' for i in range(9) if i != 2)
    assert train_rank._bad_keys(str(tmp_path / 'a')) == {'g2'}
    sums = m1.game_sums(rows, PROFILES, 1)
    pos = pd.concat([read_run(p)[0] for p in parts], ignore_index=True)
    for side in ('own', 'opp'):
        s = pos[pos.side == side].groupby('game_key')[[f'{p}_logp' for p in PROFILES]].sum()
        for p in PROFILES:
            got = pd.Series(sums[f'{side}_sum_{p}'].to_numpy(), index=rows.game_key)
            np.testing.assert_allclose(got.loc[s.index].to_numpy(), s[f'{p}_logp'].to_numpy(), atol=1e-4)
        n = pd.Series(sums[f'{side}_n'].to_numpy(), index=rows.game_key)
        assert (n.loc[s.index].to_numpy() == pos[pos.side == side].groupby('game_key').size().to_numpy()).all()


def test_v2_to_a_rows_equal_a_extraction_at_step_1(tmp_path):
    parts = run_parts(tmp_path)
    v2rows.v2_to_a(parts, [str(tmp_path / 'games.parquet')], str(tmp_path / 'a'), **QUIET)
    extract.run(tmp_path / 'games.parquet', PROFILES, 1, tmp_path / 'ref', StubModel(), feature_iter=stub_features,
                **QUIET)
    got = aggregate.load_shards(str(tmp_path / 'a')).sort_values('game_key').reset_index(drop=True)
    want = aggregate.load_shards(str(tmp_path / 'ref')).sort_values('game_key').reset_index(drop=True)
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got, want, check_exact=False, atol=1e-9, rtol=0)


def test_v2_to_a_per_part_specs_are_checked_against_their_manifests(tmp_path):
    parts = run_parts(tmp_path)
    specs = [str(tmp_path / f'games_part{k}.parquet') for k in (0, 1)]
    tot = v2rows.v2_to_a(parts, specs, str(tmp_path / 'a'), **QUIET)
    assert tot['rows'] == 8 and tot['missing'] == 0
    with pytest.raises(ValueError, match='games_sha256'):
        v2rows.v2_to_a(parts, specs[::-1], str(tmp_path / 'b'), **QUIET)


def test_v2_to_a_checks_coverage_and_allow_partial(tmp_path):
    parts = run_parts(tmp_path)
    os.remove(os.path.join(parts[1], 'pos-00001.parquet'))         # part1's second shard not committed yet
    with pytest.raises(ValueError, match='missing'):
        v2rows.v2_to_a(parts, [str(tmp_path / 'games.parquet')], str(tmp_path / 'a'), **QUIET)
    logs = []
    tot = v2rows.v2_to_a(parts, [str(tmp_path / 'games.parquet')], str(tmp_path / 'a'), allow_partial=True,
                         log=logs.append)
    assert tot['missing'] == 2 and tot['rows'] == 6 and 'missing' in '\n'.join(logs)
    # a spec that lacks a game of the store
    spec = pd.read_parquet(tmp_path / 'games.parquet')
    spec[spec.game_key != 'g0'].to_parquet(tmp_path / 'short.parquet')
    with pytest.raises(ValueError, match='not in the games spec'):
        v2rows.v2_to_a(parts, [str(tmp_path / 'short.parquet')], str(tmp_path / 'c'), allow_partial=True, **QUIET)


def test_v2_to_a_refuses_overlap_and_mismatched_parts(tmp_path):
    parts = run_parts(tmp_path)
    with pytest.raises(ValueError, match='more than one part'):
        v2rows.v2_to_a([parts[0], parts[0]], [str(tmp_path / 'games.parquet')], str(tmp_path / 'a'), **QUIET)
    v2.run(tmp_path / 'games_part1.parquet', ['rank_3k'], 1, tmp_path / 'other', StubModel(), shard_size=2,
           feature_iter=stub_features, **QUIET)
    with pytest.raises(ValueError, match='profiles'):
        v2rows.v2_to_a([parts[0], str(tmp_path / 'other')], [str(tmp_path / 'games.parquet')], str(tmp_path / 'b'),
                       **QUIET)


# ---------- consolidate of several parts ----------

def test_consolidate_two_parts_roundtrip(tmp_path):
    parts = run_parts(tmp_path, step=3)
    v2.consolidate(parts, tmp_path / 'dest', **QUIET)
    pos, emb, final = v2.load(tmp_path / 'dest')
    runs = [read_run(p) for p in parts]
    pd.testing.assert_frame_equal(pos.drop(columns='row'), pd.concat([r[0] for r in runs], ignore_index=True))
    assert pos.row.tolist() == list(range(len(pos)))
    assert np.array_equal(np.asarray(emb), np.concatenate([r[1] for r in runs]))
    pd.testing.assert_frame_equal(final, pd.concat([r[2] for r in runs], ignore_index=True))
    man = json.load(open(tmp_path / 'dest' / 'manifest.json'))
    assert man['profiles'] == PROFILES and man['ply_step'] == 3 and [p['dir'] for p in man['parts']] == parts
    p2, e2, f2 = v2.consolidate(parts, None, **QUIET)
    pd.testing.assert_frame_equal(p2, pos)
    # B3 reads the merged store unchanged
    train_rank.b3_main(str(tmp_path / 'dest'), str(tmp_path / 'b3.parquet'))
    b3 = pd.read_parquet(tmp_path / 'b3.parquet')
    assert sorted(b3.game_key) == sorted(set(pos.game_key))


def test_consolidate_refuses_overlap_and_mismatched_parts(tmp_path):
    parts = run_parts(tmp_path, step=3)
    with pytest.raises(ValueError, match='more than one part'):
        v2.consolidate([parts[0], parts[0]], tmp_path / 'd1', **QUIET)
    v2.run(tmp_path / 'games_part1.parquet', ['rank_3k'], 3, tmp_path / 'other', StubModel(), shard_size=2,
           feature_iter=stub_features, **QUIET)
    with pytest.raises(ValueError, match='profiles'):
        v2.consolidate([parts[0], str(tmp_path / 'other')], tmp_path / 'd2', **QUIET)
    assert not (tmp_path / 'd2' / 'pos.parquet').exists()
