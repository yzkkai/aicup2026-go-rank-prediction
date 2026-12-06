"""scripts/accept.py: the pooled acceptance rule R5 of the evidence-net design."""
import importlib.util
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('accept', f'{ROOT}/scripts/accept.py')
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def test_se_pub_from_changed_answers():
    assert A.se_public(27) == pytest.approx(0.5 * np.sqrt(27) / 400)


def test_accept_end_group_regression():
    r = A.decide(cv=(0.0018, 0.0009), val=(0.0049, 0.004), public=(-0.012, 27))
    assert r['verdict'] == 'REJECT' and r['public_floor_ok'] is False


def test_precision_weighted_estimate_and_accept():
    r = A.decide(cv=(0.004, 0.001), val=(0.004, 0.002), heldout=(0.004, 0.003), public=(0.0, 10))
    w = np.array([1 / 0.001 ** 2, 1 / 0.002 ** 2, 1 / 0.003 ** 2, 1 / A.se_public(10) ** 2])
    est = (w * np.array([0.004, 0.004, 0.004, 0.0])).sum() / w.sum()
    assert r['estimate'] == pytest.approx(est) and r['se'] == pytest.approx(w.sum() ** -0.5)
    assert r['z'] >= 1.5 and r['verdict'] == 'ACCEPT'


def test_low_z_rejects_and_missing_parts_are_skipped():
    r = A.decide(cv=(0.0005, 0.0008), public=(0.0002, 23))
    assert r['verdict'] == 'REJECT' and r['public_floor_ok'] and r['z'] < 1.5
    assert set(r['parts']) == {'cv', 'public'}


def test_public_required_and_valho_exclusive():
    with pytest.raises(ValueError, match='public'):
        A.decide(cv=(0.004, 0.001))
    with pytest.raises(ValueError, match='valho'):
        A.decide(cv=(0.004, 0.001), val=(0.001, 0.002), valho=(0.001, 0.002), public=(0.0, 4))


def test_cli_parses_pairs(capsys):
    A.main(['--cv', '0.004,0.001', '--val', '0.004,0.002', '--public', '0.001,12'])
    assert 'ACCEPT' in capsys.readouterr().out
