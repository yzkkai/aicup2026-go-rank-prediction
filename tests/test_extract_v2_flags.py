"""extract_v2.py flags that need no GPU (humansl.load and v2.run are faked)."""
import importlib.util
import os
import sys
import types

import pytest

from aicup import humansl, v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_main(monkeypatch, extra):
    spec = importlib.util.spec_from_file_location('extract_v2_cli', f'{ROOT}/scripts/extract_v2.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = types.SimpleNamespace(amp=True, batch_size=0)
    seen = {}
    monkeypatch.setattr(humansl, 'load', lambda ckpt, device: model)
    monkeypatch.setattr(v2, '_check_profiles', lambda names: None)      # needs KataGo's python code
    monkeypatch.setattr(v2, 'run', lambda *a, **k: seen.update(model_amp=model.amp))
    monkeypatch.setattr(sys, 'argv', ['extract_v2.py', '--games', 'g.parquet', '--profiles', 'rank_3k',
                                      '--ply-step', '3', '--out', 'o', *extra])
    mod.main()
    return model, seen


def test_no_amp_sets_amp_false_before_the_run(monkeypatch):
    model, seen = run_main(monkeypatch, ['--no-amp'])
    assert model.amp is False and seen['model_amp'] is False


def test_amp_stays_on_by_default(monkeypatch):
    model, seen = run_main(monkeypatch, [])
    assert model.amp is True and seen['model_amp'] is True
