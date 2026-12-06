import numpy as np
import pytest

from aicup.sgf import parse


def test_parse_keeps_hd_and_colours():
    g = parse('(;SZ[19]HD[1];B[pd];W[dp])')
    assert g.hd == 1 and list(g.colors) == [1, -1] and len(g.moves) == 2


def test_parse_skips_pass_without_raising():
    g = parse('(;SZ[19]HD[0];B[pd];W[];B[dp])')
    assert len(g.moves) == 2 and list(g.colors) == [1, 1]


def test_parse_tt_is_pass_and_missing_hd_is_zero():
    g = parse('(;SZ[19];B[pd];W[tt];B[dp])')
    assert g.hd == 0 and len(g.moves) == 2 and list(g.colors) == [1, 1]
    assert g.moves.dtype == np.uint16 and g.colors.dtype == np.int8


def test_parse_point_index():
    assert list(parse('(;B[ba];W[ab])').moves) == [1, 19]


@pytest.mark.parametrize('bad', ['(;SZ[19])', '(;B[pd];W[zz])', '(;B[p])', ''])
def test_parse_bad_input_raises(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_hd_value():
    from aicup.sgf import hd_value
    assert hd_value('(;SZ[19]HD[1];B[dd])') == 1 and hd_value('(;SZ[19];B[dd])') == 0
