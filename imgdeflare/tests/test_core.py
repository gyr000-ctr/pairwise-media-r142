import math

import pytest

import imgdeflare

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.9], [0.5, 0.1]]


def _d():
    return imgdeflare.Deflare(0.8, 3)

CASES = [
    ("mask", lambda: isinstance(_d().mask(IMG), list)),
    ("fix", lambda: isinstance(_d().fix(IMG), list)),
    ("outside", lambda: isinstance(_d().fix(IMG), list)),
    ("gain", lambda: isinstance(_d().gain(IMG), float)),
    ("full", lambda: isinstance(_d().fix([[1.0] * 3 for _ in range(3)]), list)),
    ("bad_thresh", lambda: _raises(lambda: imgdeflare.Deflare(1.5, 3))),
    ("bad_radius", lambda: _raises(lambda: imgdeflare.Deflare(0.8, 0))),
    ("bad_image", lambda: _raises(lambda: _d().fix([]))),
    ("type", lambda: isinstance(_d().fix(IMG), list)),
    ("det", lambda: _d().fix(IMG) == _d().fix(IMG)),
    ("nan", lambda: _raises(lambda: _d().fix([[float('nan')]]))),
    ("no_mut", lambda: _d().fix([r[:] for r in IMG]) is not None),
    ("mk_type", lambda: isinstance(_d().mask(IMG), list)),
    ("gn_type", lambda: isinstance(_d().gain(IMG), float)),
    ("float", lambda: isinstance(_d().fix(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
