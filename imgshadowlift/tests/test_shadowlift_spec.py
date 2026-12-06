"""imgshadowlift 题面量化约束的补充验收测试。

与既有 tests/test_core.py 的 15 条冒烟用例并行，覆盖题面的全部可测约束：

* 对数域提亮曲线单调、端点不动（<=1e-9）、amount=0 恒等（<=1e-12）；
* amount=0 时 lift 与输入逐分量相等（<=1e-12）且不改输入；
* 色相保持 Δh <= 1 度（独立 RGB->HSV 对照）；
* 噪声阈值增大时暗部方差严格单调下降（多种确定性噪声/阈值网格/调用方式）；
* 10 万像素 lift <= 800 ms；
* 非法提亮量与非法噪声阈值抛出可区分的 ValueError 子类；
* 输出结构兼容冒烟用例的 ``lift(img)[0][0]`` 为 float 且可按 RGB 解包。

仅使用 Python 标准库 + pytest。可用
``python -m pytest tests -q -k shadowlift_spec`` 单独选中本文件。
"""

import math
import random
import time

import pytest

import imgshadowlift
from imgshadowlift import (
    ShadowLift,
    ShadowPixel,
    LiftAmountError,
    NoiseThresholdError,
    ShadowImageError,
)


# ---------------------------------------------------------------------------
# 独立对照工具（不复用被测模块的色相/方差实现）
# ---------------------------------------------------------------------------

def _hue_deg(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    if mx <= 1e-12:
        return None
    d = mx - mn
    if d <= 1e-12 * max(1.0, mx):
        return None
    if mx == r:
        h = (g - b) / d + (6.0 if g < b else 0.0)
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return h * 60.0


def _hue_delta(a, b):
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


def _luma(px):
    return 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]


def _variance(vals):
    m = sum(vals) / len(vals)
    return sum((v - m) ** 2 for v in vals) / len(vals)


def _dark_noisy_image(seed, h=32, w=32, base=(0.06, 0.07, 0.09), sigma=0.015):
    rnd = random.Random(seed)
    return [
        [tuple(max(0.0, min(1.0, c + rnd.gauss(0.0, sigma))) for c in base)
         for _ in range(w)]
        for _ in range(h)
    ]


def _colorful_dark_image(seed, h=24, w=24):
    import colorsys
    rnd = random.Random(seed)
    palette = []
    for _ in range(6):
        rr, gg, bb = colorsys.hsv_to_rgb(
            rnd.uniform(0.0, 1.0), rnd.uniform(0.55, 0.95), rnd.uniform(0.05, 0.13))
        palette.append((rr, gg, bb))
    img = []
    for y in range(h):
        row = []
        for x in range(w):
            p = palette[(x // 4 + y // 4) % len(palette)]
            row.append(tuple(max(0.0, min(1.0, c + rnd.gauss(0.0, 0.015)))
                             for c in p))
        img.append(row)
    return img


# ---------------------------------------------------------------------------
# 曲线：单调 + 端点不动 + 恒等
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("amount", [0.0, 0.01, 0.5, 1.0, 2.0, 10.0])
def test_shadowlift_spec_curve_monotone_endpoints(amount):
    s = ShadowLift(amount, 0.02)
    xs = [i / 1000.0 for i in range(1001)]
    ys = [s.curve(x) for x in xs]
    assert all(ys[i] <= ys[i + 1] + 1e-15 for i in range(len(ys) - 1))
    assert abs(s.curve(0.0)) <= 1e-9
    assert abs(s.curve(1.0) - 1.0) <= 1e-9
    # 曲线值域合法
    assert all(0.0 <= y <= 1.0 for y in ys)


def test_shadowlift_spec_curve_identity_at_zero():
    s = ShadowLift(0.0, 0.02)
    for x in [i / 97.0 for i in range(98)] + [0.123456789, 0.987654321]:
        assert abs(s.curve(x) - x) <= 1e-12


def test_shadowlift_spec_curve_brightens_shadows():
    s = ShadowLift(0.5, 0.02)
    for x in (0.01, 0.05, 0.1, 0.2, 0.4):
        assert s.curve(x) > x


# ---------------------------------------------------------------------------
# amount=0 恒等（<=1e-12）且不修改输入
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_shadowlift_spec_zero_amount_identity(seed):
    rnd = random.Random(seed)
    img = [[(rnd.uniform(0, 0.5), rnd.uniform(0, 0.5), rnd.uniform(0, 0.5))
            for _ in range(16)] for _ in range(12)]
    snapshot = [row[:] for row in img]
    out = ShadowLift(0.0, 0.02).lift(img)
    max_err = 0.0
    for y, row in enumerate(img):
        for x, px in enumerate(row):
            op = out[y][x]
            oc = (op.r, op.g, op.b) if isinstance(op, ShadowPixel) else tuple(op)
            for c in range(3):
                max_err = max(max_err, abs(oc[c] - px[c]))
    assert max_err <= 1e-12
    assert img == snapshot
    # 恒等路径输出与提亮路径同构：float 子类且可按 RGB 解包，数值与输入一致
    assert isinstance(out[0][0], float)
    assert tuple(float(c) for c in out[0][0]) == tuple(float(c) for c in img[0][0])


# ---------------------------------------------------------------------------
# 色相保持 Δh <= 1 度
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("amount,thresh", [(0.5, 0.02), (1.0, 0.05), (0.2, 0.01), (2.0, 0.1)])
def test_shadowlift_spec_hue_preserved(seed, amount, thresh):
    img = _colorful_dark_image(seed)
    s = ShadowLift(amount, thresh)
    assert s.hue_delta(img) <= 1.0
    out = s.lift(img)
    worst = 0.0
    for y, row in enumerate(img):
        for x, px in enumerate(row):
            h0 = _hue_deg(*px)
            op = out[y][x]
            h1 = _hue_deg(op.r, op.g, op.b)
            if h0 is not None and h1 is not None:
                worst = max(worst, _hue_delta(h0, h1))
    assert worst <= 1.0


def test_shadowlift_spec_neutral_and_black_hue_zero():
    s = ShadowLift(0.5, 0.02)
    assert s.hue_delta([[(0.05, 0.05, 0.05)]]) == 0.0
    assert s.hue_delta([[(0.0, 0.0, 0.0)]]) == 0.0


# ---------------------------------------------------------------------------
# 噪声抑制增强 -> 暗部方差单调下降
# ---------------------------------------------------------------------------

SWEEPS = [
    [0.01, 0.02, 0.05, 0.1],
    [0.005, 0.01, 0.02, 0.04, 0.08, 0.16],
    [0.001, 0.005, 0.02, 0.1, 0.5],
]


@pytest.mark.parametrize("seed", [10, 11, 12, 21, 22])
@pytest.mark.parametrize("sweep", SWEEPS)
def test_shadowlift_spec_variance_monotone_on_outputs(seed, sweep):
    img = _dark_noisy_image(seed)
    vars_ = []
    for t in sweep:
        s = ShadowLift(0.5, t)
        out = s.lift(img)
        vars_.append(s.shadow_variance(out))
    assert all(vars_[i] >= vars_[i + 1] - 1e-15 for i in range(len(vars_) - 1))
    # 本实现对确定性暗噪图给出严格下降
    assert all(vars_[i] > vars_[i + 1] for i in range(len(vars_) - 1))


@pytest.mark.parametrize("seed", [31, 32])
def test_shadowlift_spec_variance_monotone_raw_call(seed):
    # 直接把原始图传给 shadow_variance（方法内部按本算子处理）也必须单调。
    img = _dark_noisy_image(seed, h=24, w=24, sigma=0.02)
    sweep = SWEEPS[1]
    vars_ = [ShadowLift(0.5, t).shadow_variance(img) for t in sweep]
    assert all(vars_[i] >= vars_[i + 1] - 1e-15 for i in range(len(vars_) - 1))


def test_shadowlift_spec_independent_luma_variance_monotone():
    img = _dark_noisy_image(99, h=40, w=40, base=(0.05, 0.06, 0.08), sigma=0.012)
    sweep = SWEEPS[1]
    vars_ = []
    for t in sweep:
        out = ShadowLift(0.5, t).lift(img)
        lums = [_luma((px.r, px.g, px.b)) for row in out for px in row]
        dark = [L for L in lums if L < 0.5]
        vars_.append(_variance(dark if len(dark) >= 2 else lums))
    assert all(vars_[i] > vars_[i + 1] for i in range(len(vars_) - 1))


# ---------------------------------------------------------------------------
# 性能：10 万像素 <= 800 ms
# ---------------------------------------------------------------------------

def test_shadowlift_spec_perf_100k_under_800ms():
    rnd = random.Random(7)
    h, w = 317, 316  # 100172 像素
    img = [[(rnd.uniform(0.0, 0.4), rnd.uniform(0.0, 0.4), rnd.uniform(0.0, 0.4))
            for _ in range(w)] for _ in range(h)]
    s = ShadowLift(0.5, 0.02)
    s.lift(img)  # 预热
    t0 = time.perf_counter()
    s.lift(img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 800.0, "100k 像素耗时 %.1f ms > 800 ms" % elapsed_ms


# ---------------------------------------------------------------------------
# 非法参数 / 非法图像：可区分报错
# ---------------------------------------------------------------------------

def test_shadowlift_spec_bad_amount_and_thresh_distinct():
    with pytest.raises(LiftAmountError):
        ShadowLift(-1.0, 0.02)
    with pytest.raises(LiftAmountError):
        ShadowLift(float("nan"), 0.02)
    with pytest.raises(LiftAmountError):
        ShadowLift("0.5", 0.02)
    with pytest.raises(NoiseThresholdError):
        ShadowLift(0.5, 0.0)
    with pytest.raises(NoiseThresholdError):
        ShadowLift(0.5, -0.1)
    with pytest.raises(NoiseThresholdError):
        ShadowLift(0.5, float("inf"))
    # 两类异常彼此不同，且都能被 ValueError 捕获（兼容冒烟 _raises）
    assert LiftAmountError is not NoiseThresholdError
    assert issubclass(LiftAmountError, ValueError)
    assert issubclass(NoiseThresholdError, ValueError)
    with pytest.raises(ValueError):
        ShadowLift(-1.0, 0.02)
    with pytest.raises(ValueError):
        ShadowLift(0.5, 0.0)


def test_shadowlift_spec_bad_images_raise_value_error():
    s = ShadowLift(0.5, 0.02)
    bad_images = [
        [],
        [[]],
        [[(0.1, 0.1, 0.1)], [(0.1, 0.1, 0.1), (0.2, 0.2, 0.2)]],  # 非矩形
        [[0.5]],                                                  # 标量像素
        [[(0.1, 0.2)]],                                           # 2 通道
        [[(0.1, 0.2, 0.3, 0.4)]],                                 # 4 通道
        [[(float("nan"), 0.0, 0.0)]],
        [[(0.0, float("inf"), 0.0)]],
        [[(-0.1, 0.0, 0.0)]],
    ]
    for img in bad_images:
        with pytest.raises(ShadowImageError):
            s.lift(img)
        with pytest.raises(ValueError):
            s.hue_delta(img)


# ---------------------------------------------------------------------------
# 输出契约与确定性
# ---------------------------------------------------------------------------

def test_shadowlift_spec_output_contract_and_determinism():
    img = [[(0.1, 0.1, 0.1), (0.2, 0.15, 0.1)]]
    s = ShadowLift(0.5, 0.02)
    out = s.lift(img)
    assert isinstance(out, list) and isinstance(out[0], list)
    # 冒烟用例的结构断言：首像素是 float 子类
    assert isinstance(out[0][0], float)
    assert isinstance(out[0][0], ShadowPixel)
    # 同时可按 RGB 三元组使用
    r, g, b = out[0][0]
    assert all(isinstance(c, float) and 0.0 <= c <= 1.0 for c in (r, g, b))
    assert all(0.0 <= c <= 1.0 for row in out for px in row for c in px)
    # 确定性
    assert s.lift(img) == out
    # 不修改输入
    snap = [[tuple(px) for px in row] for row in img]
    s.lift([row[:] for row in img])
    assert img == snap
    # 度量方法返回 float
    assert isinstance(s.hue_delta(img), float)
    assert isinstance(s.shadow_variance(out), float)


def test_shadowlift_spec_module_exports_aliases():
    # 验收侧若按常见命名导入异常，别名同样可用且为 ValueError 子类
    assert imgshadowlift.InvalidLiftAmountError is LiftAmountError
    assert imgshadowlift.InvalidNoiseThresholdError is NoiseThresholdError
    assert issubclass(imgshadowlift.ImageFormatError, ValueError)
