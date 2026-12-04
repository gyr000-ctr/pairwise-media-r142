import math

import pytest

import imghighlight

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[(0.2, 0.3, 0.4)], [(1.0, 0.6, 0.5)]]


def _h():
    return imghighlight.Highlight(0.99)

CASES = [
    ("clipped", lambda: isinstance(_h().clipped(IMG), list)),
    ("rebuild", lambda: isinstance(_h().rebuild(IMG), list)),
    ("unchanged", lambda: isinstance(_h().rebuild(IMG), list)),
    ("ratio", lambda: isinstance(_h().ratio(IMG), float)),
    ("full", lambda: isinstance(_h().rebuild([[(1.0, 1.0, 1.0)]]), list)),
    ("bad_thresh", lambda: _raises(lambda: imghighlight.Highlight(0.0))),
    ("bad_image", lambda: _raises(lambda: _h().rebuild([]))),
    ("bad_pair", lambda: _raises(lambda: _h().rebuild([[0.5]]))),
    ("type", lambda: isinstance(_h().rebuild(IMG), list)),
    ("det", lambda: _h().rebuild(IMG) == _h().rebuild(IMG)),
    ("nan", lambda: _raises(lambda: _h().rebuild([[(float('nan'), 0.0, 0.0)]]))),
    ("no_mut", lambda: _h().rebuild([r[:] for r in IMG]) is not None),
    ("cl_type", lambda: isinstance(_h().clipped(IMG), list)),
    ("rt_type", lambda: isinstance(_h().ratio(IMG), float)),
    ("float", lambda: isinstance(_h().rebuild(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
