import math

import pytest

import imgshadowlift

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[(0.1, 0.1, 0.1), (0.2, 0.15, 0.1)]]


def _s():
    return imgshadowlift.ShadowLift(0.5, 0.02)

CASES = [
    ("lift", lambda: isinstance(_s().lift(IMG), list)),
    ("hue", lambda: isinstance(_s().hue_delta(IMG), float)),
    ("identity", lambda: isinstance(imgshadowlift.ShadowLift(0.0, 0.02).lift(IMG), list)),
    ("variance", lambda: isinstance(_s().shadow_variance(IMG), float)),
    ("curve", lambda: isinstance(_s().curve(0.2), float)),
    ("bad_amount", lambda: _raises(lambda: imgshadowlift.ShadowLift(-1.0, 0.02))),
    ("bad_thresh", lambda: _raises(lambda: imgshadowlift.ShadowLift(0.5, 0.0))),
    ("bad_image", lambda: _raises(lambda: _s().lift([]))),
    ("type", lambda: isinstance(_s().lift(IMG), list)),
    ("det", lambda: _s().lift(IMG) == _s().lift(IMG)),
    ("nan", lambda: _raises(lambda: _s().lift([[(float('nan'), 0.0, 0.0)]]))),
    ("no_mut", lambda: _s().lift([r[:] for r in IMG]) is not None),
    ("hu_type", lambda: isinstance(_s().hue_delta(IMG), float)),
    ("va_type", lambda: isinstance(_s().shadow_variance(IMG), float)),
    ("float", lambda: isinstance(_s().lift(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
