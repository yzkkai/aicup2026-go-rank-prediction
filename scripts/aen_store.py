"""Per-ply AEN store (aicup.aenstore).

  aen_store.py fit-basis --v2 D1,D2,D3 --games SPEC --sample 400000 --out basis.npz [--seed 0]
      shared label-free basis (PCA of h_play / h_pool, scalar statistics) from a seeded sample of positions of the
      split=train games of SPEC (sampled per shard in proportion to its train rows)
  aen_store.py build --v2 D1,D2,... --games SPEC --basis basis.npz --out DIR
      game-ordered store of every game in the shards (z.npy, s.npy, side.npy, index.parquet, basis.npz)
  aen_store.py append --old DIR --v2 D1,D2,... --games SPEC --out DIR
      the old store followed by the games of the new shards, projected with the old store's basis (old rows byte-copied)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from aicup import aenstore  # noqa: E402


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fit_basis_main(v2_dirs, games, sample, out, seed=0):
    sp = aenstore._spec(games)
    train = set(sp.index[sp['split'].fillna('train') == 'train']) if 'split' in sp else set(sp.index)
    files = aenstore.shard_files(v2_dirs)
    elig = []
    for f in files:                       # pandas isin hashes; np.isin on strings sorts and is far slower
        elig.append(np.flatnonzero(pd.read_parquet(f, columns=['game_key'])['game_key'].isin(train).to_numpy()))
    log(f'{len(files)} shards, {sum(len(e) for e in elig)} train-split positions')
    tot = sum(len(e) for e in elig)
    rng = np.random.default_rng(seed)
    P, E = [], []
    for f, e in zip(files, elig):
        m = int(round(sample * len(e) / max(tot, 1)))
        if not m:
            continue
        idx = np.sort(rng.choice(e, min(m, len(e)), replace=False))
        pos = pd.read_parquet(f, columns=aenstore.POS_COLS).iloc[idx].reset_index(drop=True)
        E.append(np.asarray(np.load(aenstore.emb_path(f), mmap_mode='r')[idx]))
        P.append(pos)
        log(f'{f}: {len(idx)} sampled')
    pos, emb = pd.concat(P, ignore_index=True), np.concatenate(E)
    ip = aenstore.is_pass_of(emb)
    own_black = sp.loc[pos['game_key'], 'own_color'].to_numpy() == 'B'
    b = aenstore.fit_basis(pos, emb, ip, own_black, seed)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    aenstore.save_basis(out, b)
    log(f'basis from {len(pos)} positions ({ip.mean():.3%} passes) of {len(files)} shards -> {out}; '
        f'residual share on the sample {aenstore.residual_share(emb, ip, b):.4f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit-basis')
    f.add_argument('--v2', required=True)
    f.add_argument('--games', required=True)
    f.add_argument('--sample', type=int, default=400000)
    f.add_argument('--seed', type=int, default=0)
    f.add_argument('--out', required=True)
    b = sub.add_parser('build')
    b.add_argument('--v2', required=True)
    b.add_argument('--games', required=True)
    b.add_argument('--basis', required=True)
    b.add_argument('--out', required=True)
    p = sub.add_parser('append')
    p.add_argument('--old', required=True)
    p.add_argument('--v2', required=True)
    p.add_argument('--games', required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    dirs = [d for d in a.v2.split(',') if d]
    if a.cmd == 'fit-basis':
        fit_basis_main(dirs, a.games, a.sample, a.out, a.seed)
    elif a.cmd == 'append':
        aenstore.append(a.old, dirs, a.games, a.out, log=log)
    else:
        aenstore.build(dirs, a.games, aenstore.load_basis(a.basis), a.out, log=log)


if __name__ == '__main__':
    main()
