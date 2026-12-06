"""Pooled acceptance rule R5 (docs/superpowers/specs/2026-11-10-evidence-net-design.md, section 5 item 4).

  python scripts/accept.py --cv D,SE [--val D,SE] [--heldout D,SE] [--valho D,SE] --public D,N_CHANGED

Each part is a paired delta (candidate minus base, expected score) with its player-level SE. The public SE comes
from the number of public answers that changed: se_pub = 0.5 * sqrt(n_changed) / 400 (each changed answer moves the
public mean by at most about 1/400 with spread about 0.5). Estimate = precision-weighted mean of the parts (weights
1 / SE^2), se = (sum of weights)^-1/2, z = estimate / se.
ACCEPT when estimate > 0, z >= 1.5 and the public delta is not below the floor -1.5 * se_pub; otherwise REJECT.
"""
import argparse
import json

import numpy as np

Z_MIN, FLOOR_SE = 1.5, 1.5


def se_public(n_changed):
    return 0.5 * np.sqrt(max(int(n_changed), 1)) / 400


def decide(cv=None, val=None, heldout=None, valho=None, public=None):
    """Parts are (delta, se) pairs, public is (delta, n_changed, required: the floor needs it); None parts are left
    out. valho (val + held-out pooled) excludes val and heldout (same players twice)."""
    if public is None:
        raise ValueError('the rule needs the public delta (--public D,N_CHANGED)')
    if valho is not None and (val is not None or heldout is not None):
        raise ValueError('give --valho or --val / --heldout, not both')
    parts = {k: (float(d), float(s)) for k, v in (('cv', cv), ('val', val), ('heldout', heldout), ('valho', valho))
             if v is not None for d, s in [v]}
    floor_ok = True
    if public is not None:
        d, n = public
        parts['public'] = (float(d), se_public(n))
        floor_ok = bool(float(d) >= -FLOOR_SE * se_public(n))
    if not parts:
        raise ValueError('no parts given')
    d = np.array([v[0] for v in parts.values()])
    w = np.array([1.0 / v[1] ** 2 for v in parts.values()])
    est, se = float((w * d).sum() / w.sum()), float(w.sum() ** -0.5)
    z = est / se
    ok = est > 0 and z >= Z_MIN and floor_ok
    return {'parts': parts, 'estimate': est, 'se': se, 'z': z, 'public_floor_ok': floor_ok,
            'public_floor': -FLOOR_SE * parts['public'][1] if public is not None else None,
            'verdict': 'ACCEPT' if ok else 'REJECT'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pair = lambda s: tuple(float(x) for x in s.split(','))   # noqa: E731
    for k in ('cv', 'val', 'heldout', 'valho', 'public'):
        ap.add_argument(f'--{k}', type=pair)
    a = ap.parse_args(argv)
    r = decide(a.cv, a.val, a.heldout, a.valho, a.public)
    print(json.dumps(r, indent=1))
    print(r['verdict'])
    return r


if __name__ == '__main__':
    main()
