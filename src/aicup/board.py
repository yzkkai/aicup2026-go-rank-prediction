"""Fast numba board replay."""
import numba as nb
import numpy as np

N = 19
NN = N * N


@nb.njit(cache=True)
def _neighbors():
    nbr = -np.ones((NN, 4), np.int32)
    for p in range(NN):
        r, c = p // N, p % N
        k = 0
        if r > 0:
            nbr[p, k] = p - N; k += 1
        if r < N - 1:
            nbr[p, k] = p + N; k += 1
        if c > 0:
            nbr[p, k] = p - 1; k += 1
        if c < N - 1:
            nbr[p, k] = p + 1; k += 1
    return nbr


NBR = _neighbors()


@nb.njit(cache=True)
def alternating_colors(n):
    """Colours of n moves when Black starts and colours strictly alternate."""
    out = np.empty(n, np.int8)
    for t in range(n):
        out[t] = 1 if t % 2 == 0 else -1
    return out


@nb.njit(cache=True)
def _remove_if_dead(board, start, nbr, stack, seen, mark):
    """Remove the group at `start` if it has no liberties. Returns stones removed."""
    color = board[start]
    sp = 0
    stack[sp] = start; sp += 1
    seen[start] = mark
    n = 0
    while sp > 0:
        sp -= 1
        p = stack[sp]
        stack[NN + n] = p  # group members stored in the upper half
        n += 1
        for k in range(4):
            q = nbr[p, k]
            if q < 0:
                break
            if board[q] == 0:
                return 0
            if board[q] == color and seen[q] != mark:
                seen[q] = mark
                stack[sp] = q; sp += 1
    for i in range(n):
        board[stack[NN + i]] = 0
    return n


@nb.njit(cache=True)
def replay(moves, colors):
    """Board after every move: states[t] = position after t moves (states[0] empty).
    colors[t] is +1 black / -1 white. Shape (len+1, 361) int8."""
    nbr = NBR
    T = len(moves)
    states = np.zeros((T + 1, NN), np.int8)
    board = np.zeros(NN, np.int8)
    stack = np.empty(2 * NN, np.int32)
    seen = np.zeros(NN, np.int32)
    mark = 0
    for t in range(T):
        p = moves[t]
        col = colors[t]
        board[p] = col
        for k in range(4):
            q = nbr[p, k]
            if q < 0:
                break
            if board[q] == -col:
                mark += 1
                _remove_if_dead(board, q, nbr, stack, seen, mark)
        mark += 1
        _remove_if_dead(board, p, nbr, stack, seen, mark)  # suicide (should not happen)
        states[t + 1] = board
    return states
