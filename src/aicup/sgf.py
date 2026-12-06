"""SGF parsing: moves as point indices (r*19+c, uint16) with explicit colours."""
import re
from dataclasses import dataclass

import numpy as np

N = 19
_MOVE_RE = re.compile(r';([BW])\[([^\]]*)\]')
_HD_RE = re.compile(r'HD\[(\d+)\]')
_COORD_RE = re.compile(r'[a-s]{2}')


@dataclass
class Game:
    moves: np.ndarray   # uint16 point indices, passes excluded
    colors: np.ndarray  # int8, +1 black / -1 white, aligned with moves
    hd: int = 0


def hd_value(sgf: str) -> int:
    """The HD[n] handicap tag of an SGF string, 0 when absent."""
    m = _HD_RE.search(sgf)
    return int(m.group(1)) if m else 0


def parse(sgf: str) -> Game:
    """Parse one SGF string. `B[]`, `W[]`, `B[tt]`, `W[tt]` are passes and are dropped.
    Raises ValueError on a bad coordinate or when the game has no moves."""
    mv, col = [], []
    for c, xy in _MOVE_RE.findall(sgf):
        if xy in ('', 'tt'):
            continue
        if not _COORD_RE.fullmatch(xy):
            raise ValueError(f'bad move coordinate {xy!r}')
        mv.append((ord(xy[1]) - 97) * N + (ord(xy[0]) - 97))
        col.append(1 if c == 'B' else -1)
    if not mv:
        raise ValueError('no moves in SGF')
    return Game(np.array(mv, np.uint16), np.array(col, np.int8), hd_value(sgf))
