"""imgbleed 属性测试：覆盖题面中的可测约束。"""

import math
import time

import pytest

import imgbleed


def _sum(values):
    return math.fsum(values)


def _total(image):
    return _sum(float(v) for row in image for v in row)


def _centroid(impulse, x0, y0):
    h, w = len(impulse), len(impulse[0])
    total = _total(impulse)
    cx = _sum(impulse[y][x] * x for y in range(h) for x in range(w)) / total
    cy = _sum(impulse[y][x] * y for y in range(h) for x in range(w)) / total
    return cx - x0, cy - y0


def _delta(w, h, x0, y0):
    return [[1.0 if (x, y) == (x0, y0) else 0.0 for x in range(w)] for y in range(h)]


RADII = [1, 2, 3, 8, 16]


@pytest.mark.parametrize("radius", RADII)
@pytest.mark.parametrize("bias", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_kernel_weights_sum_to_one(radius, bias):
    kernel = imgbleed.Bleed(radius, bias).kernel()
    assert len(kernel) == 2 * radius + 1
    assert all(len(row) == 2 * radius + 1 for row in kernel)
    assert abs(_sum(sum(row) for row in kernel) - 1.0) <= 1e-12
    assert all(w >= 0.0 for row in kernel for w in row)


@pytest.mark.parametrize("radius", RADII)
@pytest.mark.parametrize("bias", [0.0, 0.5, 1.0])
def test_energy_is_conserved(radius, bias):
    image = [[(x * 7 + y * 3) % 11 / 10.0 for x in range(17)] for y in range(13)]
    bleed = imgbleed.Bleed(radius, bias)
    out = bleed.apply(image)
    assert abs(_total(out) - _total(image)) <= 0.01 * abs(_total(image))
    assert bleed.energy_error(image) <= 0.01


def test_bias_is_isotropic_at_zero():
    for radius in RADII:
        bleed = imgbleed.Bleed(radius, 0.0)
        assert bleed.isotropy() == 1.0
        assert bleed.directionality() == 0.0
        kernel = bleed.kernel()
        n = 2 * radius + 1
        for y in range(n):
            for x in range(n):
                assert kernel[y][x] == kernel[y][n - 1 - x]
                assert kernel[y][x] == kernel[n - 1 - y][x]


@pytest.mark.parametrize("radius", [1, 2, 4, 8])
def test_directionality_monotone_in_bias(radius):
    biases = [i / 10.0 for i in range(11)]
    iso = [imgbleed.Bleed(radius, b).isotropy() for b in biases]
    directional = [imgbleed.Bleed(radius, b).directionality() for b in biases]
    assert all(iso[i] >= iso[i + 1] - 1e-15 for i in range(len(biases) - 1))
    assert all(
        directional[i] <= directional[i + 1] + 1e-15
        for i in range(len(biases) - 1)
    )

    # 测得输出质心偏移随偏置单调增大。
    shifts = []
    for b in biases:
        out = imgbleed.Bleed(radius, b).apply(_delta(64, 64, 32, 32))
        shifts.append(_centroid(out, 32, 32)[0])
    assert all(shifts[i] <= shifts[i + 1] + 1e-12 for i in range(len(shifts) - 1))


def test_bias_zero_output_is_symmetric():
    out = imgbleed.Bleed(4, 0.0).apply(_delta(64, 64, 32, 32))
    rows = [sum(out[y][x] for y in range(64)) for x in range(64)]
    cols = [sum(out[y][x] for x in range(64)) for y in range(64)]
    assert max(abs(a - b) for a, b in zip(rows, cols)) <= 1e-12


def test_errors_are_distinguishable():
    with pytest.raises(imgbleed.KernelRadiusError):
        imgbleed.Bleed(0, 0.0)
    with pytest.raises(imgbleed.KernelRadiusError):
        imgbleed.Bleed(2.5, 0.0)
    with pytest.raises(imgbleed.BiasError):
        imgbleed.Bleed(2, 1.5)
    with pytest.raises(imgbleed.BiasError):
        imgbleed.Bleed(2, -0.1)
    with pytest.raises(imgbleed.ImageError):
        imgbleed.Bleed(2, 0.0).apply([])
    # 三类错误互不重叠，且都是 ValueError 的子类。
    assert not issubclass(imgbleed.KernelRadiusError, imgbleed.BiasError)
    assert not issubclass(imgbleed.BiasError, imgbleed.KernelRadiusError)
    for exc in (
        imgbleed.KernelRadiusError,
        imgbleed.BiasError,
        imgbleed.ImageError,
    ):
        assert issubclass(exc, ValueError)


def test_apply_is_pure_and_float():
    image = [[0.2, 0.8], [0.8, 0.2]]
    snapshot = [row[:] for row in image]
    out = imgbleed.Bleed(2, 0.5).apply(image)
    assert image == snapshot
    assert isinstance(out, list)
    assert all(isinstance(v, float) for row in out for v in row)


def test_100k_pixels_under_800ms():
    image = [[((x * 13 + y * 17) % 255) / 255.0 for x in range(400)] for y in range(250)]
    bleed = imgbleed.Bleed(2, 0.5)
    start = time.perf_counter()
    bleed.apply(image)
    assert time.perf_counter() - start <= 0.8
