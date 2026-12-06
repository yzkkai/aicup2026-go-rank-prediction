"""KataGo HumanSL move likelihoods: features, rank profiles, batched log pi_r(move | position).

KataGo's Python code is imported on first use and torch only in `load`, so feature workers stay
light. The KataGo tree comes from scripts/fetch_katago.sh; KATAGO_DIR overrides where it lives.
"""
import datetime
import functools
import hashlib
import getpass
import multiprocessing as mp
import os
import sys
from collections import deque

import numpy as np

KATAGO_DIR = os.environ.get('KATAGO_DIR', f'/tmp/{getpass.getuser()}/katago')
CKPT = os.path.join(KATAGO_DIR, 'b18c384nbt-humanv0.ckpt')

N = 19
_MODEL_VERSION = 14                                 # input layout of b18c384nbt-humanv0
_KOMI = {0: 6.5, 1: 0.5}                            # FAQ Q13: HD1 has no komi, draws go to White
_RANKS = {f'{9 - i}d': i + 1 for i in range(9)} | {f'{i + 1}k': i + 10 for i in range(20)}
_FAMILIES = {                                       # name: (game date, is Fox source)
    'rank': (datetime.date(2020, 3, 1), False),
    'preaz': (datetime.date(2016, 9, 1), False),
    'fox': (datetime.date(2020, 3, 1), True),
}


def available():
    """True when KataGo's Python code is installed."""
    return os.path.isdir(os.path.join(KATAGO_DIR, 'KataGo', 'python', 'katago'))


@functools.lru_cache(maxsize=None)
def _katago():
    path = os.path.join(KATAGO_DIR, 'KataGo', 'python')
    if path not in sys.path:
        sys.path.append(path)
    from katago.game.board import Board, IllegalMoveError
    from katago.game.features import Features
    from katago.game.gamestate import GameState
    from katago.game.sgfmetadata import SGFMetadata
    return Board, IllegalMoveError, Features({'version': _MODEL_VERSION}, N), GameState, SGFMetadata


def profile_meta(family, black_rank, white_rank):
    """KataGo SGFMetadata of the profile `{family}_{black_rank}_{white_rank}` (see sgfmetadata.cpp).
    `fox` is `rank` with source Fox."""
    if family not in _FAMILIES:
        raise ValueError(f'unknown profile family {family!r}')
    if black_rank not in _RANKS or white_rank not in _RANKS:
        raise ValueError(f'unknown rank {black_rank!r} or {white_rank!r}')
    _, _, _, _, SGFMetadata = _katago()
    date, fox = _FAMILIES[family]
    return SGFMetadata(
        inverseBRank=_RANKS[black_rank], inverseWRank=_RANKS[white_rank],
        bIsHuman=True, wIsHuman=True, gameRatednessIsUnknown=True,
        tcIsUnknown=False, tcIsByoYomi=True,
        mainTimeSeconds=1200, periodTimeSeconds=30, byoYomiPeriods=5,
        gameDate=date, source=SGFMetadata.SOURCE_FOX if fox else SGFMetadata.SOURCE_KGS)


def profile_row(family, black_rank, white_rank, next_is_black):
    """Metadata row of KataGo's profile `{family}_{black_rank}_{white_rank}` (see sgfmetadata.cpp).
    Own and opponent slots follow the side to move. `fox` is `rank` with source Fox."""
    meta = profile_meta(family, black_rank, white_rank)
    Board = _katago()[0]
    return meta.get_metadata_row(Board.BLACK if next_is_black else Board.WHITE, N * N)


def _history_boards(boards, moves, t, pla, opp):
    """Boards the ladder planes see. Python's Features reads boards[t-1] and boards[t-2] as they are,
    but the engine stops at a colour break and reuses the newer board (nninputs.cpp, fillRowV7)."""
    view = {t: boards[t]}
    alternates = t >= 1 and moves[t - 1][0] == opp
    if t >= 1:
        view[t - 1] = boards[t - 1] if alternates else view[t]
    if t >= 2:
        view[t - 2] = boards[t - 2] if alternates and moves[t - 2][0] == pla else view[t - 1]
    return view


def position_features(game, plies, hd, include_final=False):
    """KataGo inputs for the positions before moves[plies]: bin (n, 22, 19, 19) uint8, glob (n, 19).
    With include_final, one more row (the last) for the position after the last move, the side to move
    being the colour opposite the last mover; then the whole game must replay.
    Raises ValueError when a ply is out of range, hd is not 0 or 1, or the game cannot be replayed
    up to and including the latest played move (the last move with include_final) under Japanese rules."""
    Board, IllegalMoveError, features, GameState, _ = _katago()
    if hd not in _KOMI:
        raise ValueError(f'HD{hd} is not modelled')
    if include_final and len(game.moves) == 0:
        raise ValueError('a game with no moves has no final position')
    plies = np.asarray(plies, np.int64)
    if len(plies) == 0 and not include_final:
        return np.zeros((0, 22, N, N), np.uint8), np.zeros((0, 19), np.float32)
    if len(plies) and (plies.min() < 0 or plies.max() >= len(game.moves)):
        raise ValueError('ply out of range')
    rules = dict(GameState.RULES_JAPANESE, whiteKomi=_KOMI[hd])
    rows = {}
    for i, t in enumerate(plies.tolist()):
        rows.setdefault(t, []).append(i)
    end = len(game.moves)                           # index of the final position
    n_rows = len(plies) + int(include_final)
    keep = {t - k for t in list(rows) + ([end] if include_final else []) for k in range(3)}
    # the feature ladders read two earlier boards

    board = Board(size=N)
    last = end - 1 if include_final else int(plies.max())
    moves = [(Board.BLACK if c == 1 else Board.WHITE, board.loc(int(p) % N, int(p) // N))
             for p, c in zip(game.moves[:last + 1], game.colors[:last + 1])]
    # fill_row_features writes N(HW)C rows
    rows_bin = np.zeros((n_rows, N * N, 22), np.uint8)
    glob = np.zeros((n_rows, 19), np.float32)
    boards = {}
    for t, (pla, loc) in enumerate(moves):
        if t in keep:
            boards[t] = board.copy()
        opp = Board.get_opp(pla)
        if t in rows:
            view = _history_boards(boards, moves, t, pla, opp)
            for i in rows[t]:
                features.fill_row_features(board, pla, opp, view, moves, t, rules, rows_bin, glob, i)
        if board.board[loc] == Board.EMPTY and board.would_be_suicide(pla, loc):
            raise IllegalMoveError('multi-stone suicide')
        board.play(pla, loc)
    if include_final:
        boards[end] = board.copy()
        opp = moves[-1][0]                          # the last mover
        pla = Board.get_opp(opp)
        view = _history_boards(boards, moves, end, pla, opp)
        features.fill_row_features(board, pla, opp, view, moves, end, rules, rows_bin, glob, n_rows - 1)
    return rows_bin.reshape(n_rows, N, N, 22).transpose(0, 3, 1, 2), glob


def _features_job(job):
    """position_features(*job), None for a bad game. A job asking for the final row (4th element True)
    whose game fails after its last sampled ply falls back to the plies alone (the caller sees
    len(plies) rows), so v2 keeps the same games as A."""
    try:
        return position_features(*job)
    except ValueError:
        if len(job) > 3 and job[3] and len(job[1]) > 0:
            try:
                return position_features(*job[:3])
            except ValueError:
                return None
        return None


def _get(result, timeout):
    try:
        return result.get(timeout)
    except mp.TimeoutError:
        raise RuntimeError(f'a feature worker gave no result in {timeout}s (killed, e.g. out of memory?)') from None


def iter_features(jobs, workers, timeout=1800, lookahead=None):
    """Yield position_features(*job) for each (game, plies, hd[, include_final]), in order, None for a
    bad game (see _features_job for the include_final fallback).
    At most `lookahead` jobs (default 2 * workers) are in flight, so a slow consumer does not fill
    memory; a consumer that works in large batches (v2) wants more, so workers keep busy. A job that
    returns nothing within `timeout` seconds (its worker was killed) raises RuntimeError.
    Workers are spawned and re-import the caller's __main__: scripts using this must import torch
    and humansl.load only inside main()."""
    if workers <= 1:
        yield from map(_features_job, jobs)
        return
    lookahead = 2 * workers if lookahead is None else max(int(lookahead), 1)
    with mp.get_context('spawn').Pool(workers) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.apply_async(_features_job, (job,)))
            if len(pending) >= lookahead:
                yield _get(pending.popleft(), timeout)
        while pending:
            yield _get(pending.popleft(), timeout)


def _any_neighbour(x):
    out = np.zeros_like(x)
    out[:, 1:] |= x[:, :-1]
    out[:, :-1] |= x[:, 1:]
    out[:, :, 1:] |= x[:, :, :-1]
    out[:, :, :-1] |= x[:, :, 1:]
    return out


def legal_mask(bin):
    """Legal moves of the side to move, (n, 362) bool, last entry pass, read from the input planes:
    an empty point that is not the ko point and is not suicide. Planes 1, 2, 3, 6 are own stones,
    opponent stones, stones in atari, ko point."""
    own, opp, atari, ko = (bin[:, c].astype(bool) for c in (1, 2, 3, 6))
    empty = ~(own | opp)
    alive = _any_neighbour(empty) | _any_neighbour(own & ~atari) | _any_neighbour(opp & atari)
    points = (empty & ~ko & alive).reshape(len(bin), N * N)
    return np.concatenate([points, np.ones((len(bin), 1), bool)], axis=1)


class HumanSL:
    def __init__(self, net, device, batch_size=1024):
        self.net = net.eval()
        self.device = device
        self.batch_size = batch_size
        self.amp = True                             # fp16 trunk on CUDA, as A was extracted
        self.ckpt_sha256 = None

    def log_policy(self, bin, glob, rows):
        """Log-probabilities over the 362 moves, masked as KataGo masks them, for aligned
        (b, 22, 19, 19), (b, 19), (b, 192) batches. Illegal entries are -inf."""
        import torch
        dev = self.device
        with torch.inference_mode():
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp and dev.startswith('cuda')):
                out = self.net(torch.from_numpy(bin).to(dev, torch.float32, non_blocking=True),
                               torch.from_numpy(glob).to(dev, non_blocking=True),
                               input_meta=torch.from_numpy(rows).to(dev, non_blocking=True))
            logits = out[0][0][:, 0].float()
            logits = logits.masked_fill(torch.from_numpy(~legal_mask(bin)).to(dev), -torch.inf)
            return torch.log_softmax(logits, dim=1).cpu().numpy()

    def forward_all(self, bin, glob, rows, moves, embed=True, debug_trunk=False, legal=None):
        """One forward pass per position for aligned (b, 22, 19, 19), (b, 19), (b, 192) inputs; moves (b,)
        is the played point (0..360), 361 for a pass or -1 for none (a final position). Returns numpy:
          logp (b, 362) float32, masked as log_policy masks it;
          win_stm, score_stm, lead_stm (b,) float32 for the side to move, from KataGo's postprocessing;
          h_play, h_pool (b, 384) float32 (only with embed): the trunk output (after the trunk's final
            norm and activation, the heads' input) at the played point (zeros for pass / none) and its
            board mean, reduced on the GPU;
          trunk (b, 384, 19, 19) float32 only with debug_trunk.
        Batches of self.batch_size; illegal played moves are not checked here (logp is -inf there).
        `legal` (b, 362) is legal_mask(bin), computed here when not given (v2 passes it, computed once
        for all profiles)."""
        moves = np.asarray(moves, np.int64)
        rows = np.asarray(rows, np.float32)
        n = len(moves)
        legal = legal_mask(bin) if legal is None else legal
        parts = [self._forward_chunk(bin[s:s + self.batch_size], glob[s:s + self.batch_size],
                                     rows[s:s + self.batch_size], moves[s:s + self.batch_size],
                                     legal[s:s + self.batch_size], embed, debug_trunk)
                 for s in range(0, n, self.batch_size)]
        if not parts:
            empty = {'logp': np.zeros((0, 362), np.float32), 'win_stm': np.zeros(0, np.float32),
                     'score_stm': np.zeros(0, np.float32), 'lead_stm': np.zeros(0, np.float32)}
            if embed:
                empty.update(h_play=np.zeros((0, 384), np.float32), h_pool=np.zeros((0, 384), np.float32))
            return empty
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _forward_chunk(self, bin, glob, rows, moves, legal, embed, debug_trunk):
        import torch
        from katago.train.model_pytorch import ExtraOutputs
        dev = self.device
        with torch.inference_mode():
            extra = ExtraOutputs(['trunkfinal'])      # reported after norm_trunkfinal + act_trunkfinal
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp and dev.startswith('cuda')):
                out = self.net(torch.from_numpy(bin).to(dev, torch.float32, non_blocking=True),
                               torch.from_numpy(glob).to(dev, non_blocking=True),
                               input_meta=torch.from_numpy(rows).to(dev, non_blocking=True),
                               extra_outputs=extra)
            # KataGo's own postprocessing (KataGo d91ea855, python/katago/train/model_pytorch.py
            # Model.postprocess_single_heads_output, lines 4337-4387: value_logits = out_value {win, loss,
            # noresult}; pred_scoremean = out_miscvalue[:, 0] * scoremean_multiplier; pred_lead =
            # out_miscvalue[:, 2] * lead_multiplier; multipliers 20.0, lines 3164-3175), read as
            # python/katago/game/gamestate.py get_model_outputs does (lines 133-161: value =
            # softmax(value_logits), scoremean, lead), all for the side to move.
            post = self.net.postprocess_single_heads_output(out[0])
            policy_logits, value_logits, scoremean, lead = post[0], post[1], post[8], post[10]
            logits = policy_logits[:, 0].float().masked_fill(torch.from_numpy(~legal).to(dev), -torch.inf)
            res = {'logp': torch.log_softmax(logits, dim=1),
                   'win_stm': torch.softmax(value_logits.float(), dim=1)[:, 0],
                   'score_stm': scoremean.float(), 'lead_stm': lead.float()}
            trunk = extra.returned['trunkfinal']                # (b, C, 19, 19), fp16 under amp; full-board mask
            if embed:
                flat = trunk.flatten(2)                         # (b, C, 361)
                mv = torch.from_numpy(moves).to(dev)
                on = ((mv >= 0) & (mv < N * N)).float()
                idx = mv.clamp(0, N * N - 1).view(-1, 1, 1).expand(-1, flat.shape[1], 1)
                res['h_play'] = flat.gather(2, idx).squeeze(2).float() * on[:, None]
                res['h_pool'] = flat.sum(2, dtype=torch.float32) / flat.shape[2]
            if debug_trunk:
                res['trunk'] = trunk.float()
            return {k: v.float().cpu().numpy() for k, v in res.items()}

    def move_logp(self, bin, glob, moves, profile_rows):
        """log pi(moves[i] | position i) for every profile, (n, n_profiles) float32. profile_rows is
        (n_profiles, 192), or (n, n_profiles, 192) when rows depend on the side to move.
        Raises ValueError if a played move is illegal in its position."""
        moves = np.asarray(moves, np.int64)
        n = len(moves)
        rows = np.asarray(profile_rows, np.float32)
        if rows.ndim == 2:
            rows = np.broadcast_to(rows, (n,) + rows.shape)
        if not legal_mask(bin)[np.arange(n), moves].all():
            raise ValueError('a played move is illegal in its position')
        p = rows.shape[1]
        out = np.empty((n, p), np.float32)
        for start in range(0, n * p, self.batch_size):
            pos, prof = np.divmod(np.arange(start, min(start + self.batch_size, n * p)), p)
            logp = self.log_policy(bin[pos], glob[pos], np.array(rows[pos, prof]))
            out[pos, prof] = logp[np.arange(len(pos)), moves[pos]]
        return out


def load(ckpt, device):
    """Load the raw weights: they reproduce the engine's b18c384nbt-humanv0.bin.gz, SWA weights do not."""
    _katago()
    from katago.train.load_model import load_model
    net, _, _ = load_model(ckpt, use_swa=False, device=device, pos_len=N, verbose=False)
    if net.config['version'] != _MODEL_VERSION or 'metadata_encoder' not in net.config:
        raise ValueError(f'{ckpt} is not the HumanSL checkpoint')
    model = HumanSL(net, device)
    h = hashlib.sha256()
    with open(ckpt, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    model.ckpt_sha256 = h.hexdigest()
    return model
