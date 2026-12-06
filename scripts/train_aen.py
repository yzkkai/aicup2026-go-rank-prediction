"""AEN cross-fit (plan docs/superpowers/plans/2026-11-10-evidence-net.md, Task 6) on the per-ply store (aicup.aenstore).

  train_aen.py train --store STORE --oof OOF --arm ARM --epochs E --out DIR [--folds 0,1] [--seeds 0,1,2]
      one model per (fold, seed) on the train-split players outside the fold (aicup.aen.train_fold), saved as
      DIR/models/fold{f}_seed{s}.pt; an existing file is kept (resume; seeds can run as parallel processes).
  train_aen.py score --store STORE --oof OOF --val VAL --shards A_ROWS --heldout HO --out DIR
      OOF rows scored by their own fold's models only; val and held-out queries by the mean over folds of each
      fold's logits (seeds averaged inside a fold, aicup.aen.query_logits). Writes DIR/oof_aen.parquet (OOF row order
      and keys), val_aen.parquet (VAL rows on question_id, size), heldout_aen.parquet (HO rows), params.json
      (config, per-fold params, model_set_id).
  train_aen.py train-full --store STORE --arm ARM --epochs E --out DIR [--seeds 0,1,2]
      one model per seed on EVERY train-split player of the store (the CV pool; inner split as in a fold), saved as
      DIR/models/fold0_seed{s}.pt with full=True (a single pseudo-fold, so `test` / `head` work on the dir).
      `score` on such a dir needs no --oof: it writes val_aen / heldout_aen / params.json only (no OOF frame).
  train_aen.py epochs --store STORE --oof OOF --arm ARM --epochs E --out DIR [--fold 0] [--every 2]
      epoch-transfer check: fold `fold`, seed 0, full data; at every `every` epochs the score of the OOF
      pseudo-queries of the inner (refit) players with the current net, written to DIR/epochs.json.
  train_aen.py test --store TESTSTORE --cv DIR --out GV.parquet
      game vectors of every test game for every model (aicup.aen.game_vectors), for predict_rank --aen-vectors;
      column model_set_id names the model set (fold, then seed order).
  train_aen.py head --cv DIR --out HEAD.pkl
      head of kind `aen` (the models' scalar params, model_set_id): a component for train_rank.py blend;
      predict_rank reads its game vectors from --aen-vectors and refuses vectors of another model set.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [f'{ROOT}/src', HERE]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aicup import aen, aggregate  # noqa: E402

OOF_KEYS = ['player_id', 'size', 'draw', 'fold', 'y', 'game_keys']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_store(d):
    ix = pd.read_parquet(os.path.join(d, 'index.parquet'))
    st = {k: np.load(os.path.join(d, f'{k}.npy'), mmap_mode='r') for k in ('z', 's')}
    st['side'] = np.load(os.path.join(d, 'side.npy'))
    return st, ix


def check_oof(oof, index):
    """ValueError unless every OOF query's games are train-split store games of its own player and the query's fold
    is that player's store fold."""
    tr = index[index.split == 'train']
    owner = pd.Series(tr.player_id.to_numpy(), index=tr.game_key)
    pfold = tr.groupby('player_id')['fold'].first()
    keys = [g for ks in oof.game_keys for g in ks]
    miss = [g for g in keys if g not in owner.index]
    if miss:
        raise ValueError(f'OOF games not among the train-split store games: {miss[:3]}')
    n = np.array([len(ks) for ks in oof.game_keys])
    who = owner.reindex(keys).to_numpy()
    if (who != np.repeat(oof.player_id.to_numpy(), n)).any():
        raise ValueError('OOF query games belong to another player')
    bad = oof.fold.to_numpy() != pfold.reindex(oof.player_id).to_numpy()
    if bad.any():
        raise ValueError(f'{int(bad.sum())} OOF rows have a fold different from their player\'s store fold')


def align_val(vfile, qids, sizes, keys):
    """Game-key tuples in vfile row order, matched on (question_id, size); ValueError on a missing or extra query."""
    at = {(str(q), int(s)): k for q, s, k in zip(qids, sizes, keys)}
    want = [(str(q), int(s)) for q, s in zip(vfile.question_id, vfile['size'])]
    if len(at) != len(qids) or sorted(at) != sorted(want):
        raise ValueError(f'val queries differ from the val file: {len(set(at) ^ set(want))} unmatched')
    return [at[w] for w in want]


def _model_path(out, f, s):
    return os.path.join(out, 'models', f'fold{f}_seed{s}.pt')


def _fold_players(oof):
    return oof.groupby('player_id')['fold'].first()


FULL_FOLD = 0          # train-full writes its models as a single pseudo-fold, so test / head / checked_models apply


def _train_one(store, ix, players, cfg, s, f, path, device, out, prep, log, full=False):
    import torch
    if os.path.exists(path):
        m = torch.load(path, map_location='cpu', weights_only=False)
        saved = m['cfg']
        if bool(m.get('full', False)) != full:
            raise ValueError(f'{path}: a {"full-pool" if m.get("full") else "fold"} model, this run trains '
                             f'{"full-pool" if full else "fold"} models: use a separate --out')
        if _cfg_key(saved) != _cfg_key(dataclasses.asdict(cfg)):
            raise ValueError(f'{path}: saved config {_cfg_key(saved)} differs from this run '
                             f'{_cfg_key(dataclasses.asdict(cfg))}')
        log(f'fold {f} seed {s}: kept {path}')
        return
    try:                                               # claim the job: two processes never train the same model
        lock = os.open(path + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        log(f'fold {f} seed {s}: {path}.lock exists (another process), skipped')
        return
    try:
        t0 = time.time()
        c = dataclasses.replace(cfg, seeds=(s,))
        states, params = aen.train_fold(store, ix, players, c, device, log=log, prep=prep)
        tmp = f'{path}.{os.getpid()}.tmp'
        m = {'state': states[0], 'params': params[0], 'cfg': dataclasses.asdict(c), 'fold': int(f), 'seed': int(s)}
        if full:
            m['full'] = True
        torch.save(m, tmp)
        os.replace(tmp, path)
        log(f'fold {f} seed {s}: {time.time() - t0:.0f}s, {len(players)} players -> {path}')
    finally:
        os.close(lock)
        os.remove(path + '.lock')


def train_models(store, ix, oof, cfg, device, out, folds=None, seeds=None, log=log, prep=None):
    check_oof(oof, ix)
    os.makedirs(os.path.join(out, 'models'), exist_ok=True)
    pf = _fold_players(oof)
    prep = prep or aen.prepare(store, ix)
    for f in (folds if folds is not None else sorted(pf.unique())):
        players = sorted(pf.index[pf != f])
        for s in (seeds if seeds is not None else cfg.seeds):
            _train_one(store, ix, players, cfg, s, f, _model_path(out, f, s), device, out, prep, log)


def train_full(store, ix, cfg, device, out, seeds=None, log=log, prep=None):
    """Full-pool models (Task 10): one per seed on EVERY train-split player of the store (the CV pool, inner split
    inside aen.train_fold as in a fold), saved as DIR/models/fold0_seed{s}.pt with full=True. They serve val /
    held-out / test only (score_full); there is no OOF for them."""
    os.makedirs(os.path.join(out, 'models'), exist_ok=True)
    players = sorted(ix[ix.split == 'train'].player_id.unique())
    leak = set(players) & set(ix[ix.split != 'train'].player_id)
    if leak:
        raise ValueError(f'train-full: {len(leak)} players also appear in non-train splits, e.g. {sorted(leak)[:3]}')
    prep = prep or aen.prepare(store, ix)
    for s in (seeds if seeds is not None else cfg.seeds):
        _train_one(store, ix, players, cfg, s, FULL_FOLD, _model_path(out, FULL_FOLD, s), device, out, prep, log,
                   full=True)


def is_full(out):
    """True when the model dir holds train-full models."""
    import torch
    d = os.path.join(out, 'models')
    fn = next(f for f in sorted(os.listdir(d)) if f.endswith('.pt'))
    return bool(torch.load(os.path.join(d, fn), map_location='cpu', weights_only=False).get('full', False))


def _cfg_key(c):
    return {k: v for k, v in c.items() if k != 'seeds'}


def load_models(out):
    """{fold: [(state, params), ...] in seed order}. ValueError when the models' configs differ (seeds aside) or
    the folds do not hold the same seed set."""
    import torch
    d = os.path.join(out, 'models')
    got, cfgs, fulls = {}, {}, {}
    for fn in sorted(os.listdir(d)):
        if fn.endswith('.pt'):
            m = torch.load(os.path.join(d, fn), map_location='cpu', weights_only=False)
            fulls[fn] = bool(m.get('full', False))
            got.setdefault(m['fold'], []).append((m['seed'], m['state'], m['params']))
            cfgs[fn] = json.dumps(_cfg_key(m['cfg']), sort_keys=True)
    if len(set(fulls.values())) > 1:
        raise ValueError(f'{d} mixes full-pool and fold models: {sorted(fulls.items())}')
    if len(set(cfgs.values())) > 1:
        raise ValueError(f'models of different config in {d}: {sorted(set(cfgs.values()))}')
    seeds = {f: sorted(s for s, _, _ in v) for f, v in got.items()}
    if len({tuple(v) for v in seeds.values()}) > 1:
        raise ValueError(f'folds hold different seed sets: {seeds}')
    return {f: [(st, p) for _, st, p in sorted(v, key=lambda t: t[0])] for f, v in sorted(got.items())}


def config_of(out, arm=None):
    import torch
    d = os.path.join(out, 'models')
    fn = next(f for f in sorted(os.listdir(d)) if f.endswith('.pt'))
    c = torch.load(os.path.join(d, fn), map_location='cpu', weights_only=False)['cfg']
    c['seeds'] = tuple(c['seeds'])
    return aen.AENConfig(**c)


def score(store, ix, oof, val_keys, ho, models, cfg, device, prep=None, log=lambda *a: None):
    """{'oof', 'val', 'heldout'}: (n, 10) probabilities (see the module docstring)."""
    prep = prep or aen.prepare(store, ix)
    fold = oof.fold.to_numpy()
    P = np.full((len(oof), 10), np.nan)
    ho_keys = list(ho.game_keys) if ho is not None else []
    Lv, Lh = np.zeros((len(val_keys), 10)), np.zeros((len(ho_keys), 10))
    for f, ms in models.items():
        states, params = [s for s, _ in ms], [p for _, p in ms]
        q = np.flatnonzero(fold == f)
        qk = [list(oof.game_keys[i]) for i in q]
        want = {g for k in qk for g in k} | {g for k in val_keys for g in k} | {g for k in ho_keys for g in k}
        games = sorted(g for g in want if g in prep.at.index)      # a game missing from the store is skipped
        gv = aen.game_vectors(store, ix, games, states, params, cfg, device, prep=prep)
        P[q] = aen.probs(_finite(aen.query_logits(gv, qk, params), 'OOF'))
        if len(val_keys):
            Lv += _finite(aen.query_logits(gv, val_keys, params), 'val')
        if len(ho_keys):
            Lh += _finite(aen.query_logits(gv, ho_keys, params), 'held-out')
        log(f'fold {f}: {len(q)} OOF rows, {len(games)} games scored, {len(want) - len(games)} not in the store')
    if np.isnan(P).any():
        raise ValueError(f'{int(np.isnan(P).any(1).sum())} OOF rows have no fold model')
    return {'oof': P, 'val': aen.probs(Lv / len(models)), 'heldout': aen.probs(Lh / len(models))}


def score_full(store, ix, val_keys, ho, models, cfg, device, prep=None, log=lambda *a: None):
    """{'val', 'heldout'}: (n, 10) probabilities of the full-pool models (one pseudo-fold; seeds averaged inside
    aen.query_logits). Same value as `score` would give for val / held-out with this single fold; no OOF."""
    prep = prep or aen.prepare(store, ix)
    ho_keys = list(ho.game_keys) if ho is not None else []
    Lv, Lh = np.zeros((len(val_keys), 10)), np.zeros((len(ho_keys), 10))
    for f, ms in models.items():
        states, params = [s for s, _ in ms], [p for _, p in ms]
        want = {g for k in val_keys for g in k} | {g for k in ho_keys for g in k}
        games = sorted(g for g in want if g in prep.at.index)      # a game missing from the store is skipped
        gv = aen.game_vectors(store, ix, games, states, params, cfg, device, prep=prep)
        if len(val_keys):
            Lv += _finite(aen.query_logits(gv, val_keys, params), 'val')
        if len(ho_keys):
            Lh += _finite(aen.query_logits(gv, ho_keys, params), 'held-out')
        log(f'fold {f} (full pool): {len(games)} games scored, {len(want) - len(games)} not in the store')
    return {'val': aen.probs(Lv / len(models)), 'heldout': aen.probs(Lh / len(models))}


def _finite(L, what):
    """L unchanged; ValueError when a query with games (a non-NaN row) has a non-finite logit."""
    rows = ~np.isnan(L).all(1)
    if not np.isfinite(L[rows]).all():
        raise ValueError(f'{what}: non-finite logits in {int((~np.isfinite(L[rows])).any(1).sum())} queries')
    return L


def _with_probs(frame, P):
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(P, columns=[f'p_aen_{k}' for k in range(10)])], axis=1)


def write_frames(out, oof, vfile, ho, res, models, cfg):
    if oof is not None:                                  # train-full models have no OOF
        o = oof[OOF_KEYS].copy()
        o['game_keys'] = [list(g) for g in o.game_keys]
        _with_probs(o, res['oof']).to_parquet(os.path.join(out, 'oof_aen.parquet'))
    if vfile is not None:
        _with_probs(vfile[['question_id', 'size', 'y']], res['val']).to_parquet(os.path.join(out, 'val_aen.parquet'))
    if ho is not None:
        h = ho[[c for c in ('player_id', 'size', 'draw', 'y', 'own_color', 'game_keys') if c in ho]].copy()
        h['game_keys'] = [list(g) for g in h.game_keys]
        _with_probs(h, res['heldout']).to_parquet(os.path.join(out, 'heldout_aen.parquet'))
    allp = [p for f in sorted(models) for _, p in models[f]]
    with open(os.path.join(out, 'params.json'), 'w') as fh:
        json.dump({'cfg': dataclasses.asdict(cfg), 'folds': {str(f): [p for _, p in models[f]] for f in sorted(models)},
                   'model_set_id': aen.model_set_id(allp)}, fh, indent=1, default=float)


def val_keys_from_shards(shards, vfile, val_dir):
    import train_rank as T
    rows = T._load(shards)
    vrows = rows[rows.split == 'val'].reset_index(drop=True)
    _, mv, _ = T.val_matrix(vrows, T._bad_keys(shards), pd.read_csv(f'{val_dir}/rank_queries.csv'),
                            pd.read_csv(f'{val_dir}/rank_answers.csv'), aggregate.game_columns(vrows)[:1])
    gk = vrows.game_key.to_numpy()
    return align_val(vfile, mv.question_id, mv['size'], [tuple(gk[list(r)]) for r in mv.rows])


def write_head(out, params, cfg):
    """Head file of kind `aen`: no game-row features; query logits come from precomputed game vectors."""
    params = [dict(p) for p in params]
    aggregate.save_head(out, None, 'aen', [], [], [], 1, False, params=params, model_set_id=aen.model_set_id(params),
                        cfg=dict(cfg))


def checked_models(cv):
    """load_models(cv), refused unless every fold holds models and their model_set_id equals params.json's (the
    model set that `score` used for the OOF / val frames behind the blend weights)."""
    models = load_models(cv)
    pj = os.path.join(cv, 'params.json')
    if not os.path.exists(pj):
        raise ValueError(f'{pj} missing: run score first')
    want = json.load(open(pj))
    got = aen.model_set_id(_flat(models)[1])
    if sorted(map(int, want['folds'])) != sorted(models) or got != want['model_set_id']:
        raise ValueError(f'{cv}: models (folds {sorted(models)}, model_set_id {got}) differ from params.json '
                         f'(folds {sorted(want["folds"])}, {want["model_set_id"]})')
    return models


def _flat(models):
    return ([s for f in sorted(models) for s, _ in models[f]], [p for f in sorted(models) for _, p in models[f]])


def epochs_check(store, ix, oof, cfg, device, out, fold=0, every=2, log=log):
    """Epoch-transfer check (Task 6 Step 6)."""
    pf = _fold_players(oof)
    prep = aen.prepare(store, ix)
    curve = []

    def on_epoch(seed, ep, net, inner):
        if ep % every and ep != cfg.epochs:
            return
        q = oof[oof.player_id.isin(set(inner))].reset_index(drop=True)
        st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        p = {**aen.params_of(net), 'state_digest': aen.state_digest(st)}
        games = sorted({g for k in q.game_keys for g in k})
        gv = aen.game_vectors(store, ix, games, [st], [p], cfg, device, prep=prep)
        P = aen.probs(aen.query_logits(gv, [list(k) for k in q.game_keys], [p]))
        w = aggregate.query_weights(q, 'cell')
        s = float(w @ aggregate.per_query_score(P, q.y.to_numpy()) / w.sum())
        curve.append({'epoch': ep, 'score': s, 'n_queries': len(q)})
        log(f'epoch {ep}: inner score {s:.4f} ({len(q)} queries)')
        with open(os.path.join(out, 'epochs.json'), 'w') as fh:
            json.dump(curve, fh, indent=1)

    os.makedirs(out, exist_ok=True)
    aen.train_fold(store, ix, sorted(pf.index[pf != fold]), dataclasses.replace(cfg, seeds=(0,)), device, log=log,
                   prep=prep, on_epoch=on_epoch)
    return curve


def aen_score(P, y):
    return float(aggregate.per_query_score(P, y).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['train', 'train-full', 'score', 'epochs', 'test', 'head'])
    for k in ('store', 'oof', 'val', 'shards', 'heldout', 'out', 'cv', 'arm', 'folds', 'seeds'):
        ap.add_argument(f'--{k}')
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--val-dir', default=f'{ROOT}/data/val')
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(',')] if s else None   # noqa: E731
    if a.cmd == 'head':
        models, cfg = checked_models(a.cv), config_of(a.cv)
        _, params = _flat(models)
        write_head(a.out, params, dataclasses.asdict(cfg))
        log(f'wrote {a.out}: {len(params)} models, model_set_id {aen.model_set_id(params)}')
        return
    if a.cmd == 'test':
        store, ix = load_store(a.store)
        models, cfg = checked_models(a.cv), config_of(a.cv)
        states, params = _flat(models)
        gv = aen.game_vectors(store, ix, list(ix.game_key), states, params, cfg, a.device)
        gv['model_set_id'] = aen.model_set_id(params)
        gv.to_parquet(a.out)
        log(f'wrote {a.out}: {len(gv)} games, {len(params)} models, model_set_id {aen.model_set_id(params)}')
        return
    if a.cmd == 'train-full':
        if not a.arm or not a.epochs or not a.store or not a.out:
            raise SystemExit('train-full needs --store, --arm, --epochs and --out')
        store, ix = load_store(a.store)
        cfg = aen.AENConfig(arm=a.arm, epochs=a.epochs, **({'seeds': tuple(ints(a.seeds))} if a.seeds else {}))
        train_full(store, ix, cfg, a.device, a.out, seeds=ints(a.seeds))
        log('DONE')
        return
    store, ix = load_store(a.store)
    if a.cmd == 'score' and is_full(a.out):                  # full-pool models: val / held-out only
        if not (a.val and a.shards):
            raise SystemExit('score needs --val and --shards')
        models, cfg = load_models(a.out), config_of(a.out)
        if sorted(models) != [FULL_FOLD]:
            raise SystemExit(f'full-pool model dir must hold pseudo-fold {FULL_FOLD} only, got {sorted(models)}')
        if a.seeds and len(models[FULL_FOLD]) != len(ints(a.seeds)):
            raise SystemExit(f'expected seeds {a.seeds}, found {len(models[FULL_FOLD])} models')
        vfile = pd.read_parquet(a.val, columns=['question_id', 'size', 'y'])
        vkeys = val_keys_from_shards(a.shards, vfile, a.val_dir)
        ho = pd.read_parquet(a.heldout) if a.heldout else None
        res = score_full(store, ix, vkeys, ho, models, cfg, a.device, log=log)
        write_frames(a.out, None, vfile, ho, res, models, cfg)
        log(f'val {aen_score(res["val"], vfile.y.to_numpy()):.4f}')
        log('DONE')
        return
    oof = pd.read_parquet(a.oof)
    oof['game_keys'] = [list(g) for g in oof.game_keys]
    if a.cmd in ('train', 'epochs'):
        if not a.arm or not a.epochs:
            raise SystemExit(f'{a.cmd} needs --arm and --epochs')
        cfg = aen.AENConfig(arm=a.arm, epochs=a.epochs, **({'seeds': tuple(ints(a.seeds))} if a.seeds else {}))
        if a.cmd == 'train':
            train_models(store, ix, oof, cfg, a.device, a.out, folds=ints(a.folds), seeds=ints(a.seeds))
        else:
            check_oof(oof, ix)
            epochs_check(store, ix, oof, cfg, a.device, a.out, fold=a.fold, every=a.every)
        log('DONE')
        return
    check_oof(oof, ix)
    models, cfg = load_models(a.out), config_of(a.out)
    nf = oof.fold.nunique()
    if sorted(models) != sorted(oof.fold.unique()) or len({len(v) for v in models.values()}) != 1:
        raise SystemExit(f'incomplete model set: {{fold: n_seeds}} = {{{", ".join(f"{f}: {len(v)}" for f, v in models.items())}}}, {nf} folds')
    if a.seeds and any(len(v) != len(ints(a.seeds)) for v in models.values()):
        raise SystemExit(f'expected seeds {a.seeds} in every fold')
    vfile = pd.read_parquet(a.val, columns=['question_id', 'size', 'y'])
    vkeys = val_keys_from_shards(a.shards, vfile, a.val_dir)
    ho = pd.read_parquet(a.heldout) if a.heldout else None
    res = score(store, ix, oof, vkeys, ho, models, cfg, a.device, log=log)
    write_frames(a.out, oof, vfile, ho, res, models, cfg)
    y = oof.y.to_numpy()
    log(f'OOF mean score {aggregate.per_query_score(res["oof"], y).mean():.4f} (unbalanced); '
        f'val {aggregate.per_query_score(res["val"], vfile.y.to_numpy()).mean():.4f}')
    log('DONE')


if __name__ == '__main__':
    main()
