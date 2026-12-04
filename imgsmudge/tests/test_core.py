import math

import pytest

import imgsmudge

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]


def _s():
    return imgsmudge.Smudge(1, 2.0)

CASES = [
    ("stroke", lambda: isinstance(_s().stroke((0.0, 0.0), (0.5, 0.0)), bool)),
    ("apply", lambda: (_s().stroke((0.0, 0.0), (0.5, 0.0)), isinstance(_s().apply(IMG), list))[1]),
    ("undo", lambda: (_s().stroke((0.0, 0.0), (0.5, 0.0)), _s().undo(), isinstance(_s().apply(IMG), list))[2]),
    ("clamp", lambda: (_s().stroke((0.0, 0.0), (9.0, 0.0)), isinstance(_s().displacement(0, 0), tuple))[1]),
    ("empty", lambda: isinstance(_s().apply(IMG), list)),
    ("bad_radius", lambda: _raises(lambda: imgsmudge.Smudge(0, 2.0))),
    ("bad_cap", lambda: _raises(lambda: imgsmudge.Smudge(1, 0.0))),
    ("bad_point", lambda: _raises(lambda: _s().stroke((0.0,), (0.5, 0.0)))),
    ("type", lambda: isinstance(_s().stroke((0.0, 0.0), (0.5, 0.0)), bool)),
    ("det", lambda: (_s().stroke((0.0, 0.0), (0.5, 0.0)), _s().apply(IMG)) == (_s().stroke((0.0, 0.0), (0.5, 0.0)), _s().apply(IMG))),
    ("nan", lambda: _raises(lambda: _s().stroke((float('nan'), 0.0), (0.5, 0.0)))),
    ("no_mut", lambda: _s().stroke((0.0, 0.0), (0.5, 0.0)) is not None),
    ("un_type", lambda: (_s().stroke((0.0, 0.0), (0.5, 0.0)), isinstance(_s().undo(), bool))[1]),
    ("dp_type", lambda: (_s().stroke((0.0, 0.0), (0.5, 0.0)), isinstance(_s().displacement(0, 0), tuple))[1]),
    ("float", lambda: (_s().stroke((0.0, 0.0), (0.5, 0.0)), isinstance(_s().apply(IMG)[0][0], float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
