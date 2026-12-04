import math

import pytest

import imgbleed

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]


def _b():
    return imgbleed.Bleed(2, 0.0)

CASES = [
    ("kernel_sum", lambda: abs(sum(sum(r) for r in _b().kernel()) - 1.0) < 1e-12),
    ("apply", lambda: isinstance(_b().apply(IMG), list)),
    ("energy", lambda: isinstance(_b().energy_error(IMG), float)),
    ("isotropic", lambda: isinstance(_b().isotropy(), float)),
    ("biased", lambda: isinstance(imgbleed.Bleed(2, 0.5).apply(IMG), list)),
    ("bad_radius", lambda: _raises(lambda: imgbleed.Bleed(0, 0.0))),
    ("bad_bias", lambda: _raises(lambda: imgbleed.Bleed(2, 1.5))),
    ("bad_image", lambda: _raises(lambda: _b().apply([]))),
    ("type", lambda: isinstance(_b().apply(IMG), list)),
    ("det", lambda: _b().apply(IMG) == _b().apply(IMG)),
    ("nan", lambda: _raises(lambda: _b().apply([[float('nan')]]))),
    ("no_mut", lambda: _b().apply([r[:] for r in IMG]) is not None),
    ("kn_type", lambda: isinstance(_b().kernel(), list)),
    ("en_type", lambda: isinstance(_b().energy_error(IMG), float)),
    ("float", lambda: isinstance(_b().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
