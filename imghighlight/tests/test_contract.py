"""imghighlight 题面硬约束的独立回归测试（仅标准库 + pytest）。

本文件不调用实现内部公式，所有期望值都由测试里独立写的生成/统计路径
给出：

* 饱和检测按 ``v >= thresh`` 的逐通道位掩码，形状 H×W×C；
* 解析仿射通道关系被人工饱和后，重建值与解析真值一致（<= 1e-9），
  重建通道与真值的 Pearson 相关和解析值 1.0 的偏差 <= 1e-6；
* 重建通道值全部落在 [0, 1] 且有限；
* 未饱和通道逐像素、逐通道保持原值（精确相等，误差 0 <= 1e-12）；
* ratio 与独立计数一致，且随阈值提高单调不增；
* 全饱和（单像素全白 / 整通道全裁）给出确定、有限、可辨识的重建值；
* 非法阈值与非法通道数抛出可区分的异常类型（均为 ValueError 子类），
  非法图像同样报错；
* 确定性、输入不被修改；
* 10 万像素重建耗时 <= 800 ms（取 3 次最小值，含检测+重建）。
"""

import math
import random
import time

import pytest

import imghighlight
from imghighlight import (
    Highlight,
    HighlightError,
    InvalidChannelCountError,
    InvalidImageError,
    InvalidThresholdError,
)

SHIPPED_IMG = [[(0.2, 0.3, 0.4)], [(1.0, 0.6, 0.5)]]


# ---------------------------------------------------------------------------
# 独立参考实现（与 imghighlight.core 无关的第二条路径）
# ---------------------------------------------------------------------------
def _pearson(x, y):
    """独立的 Pearson 相关系数。"""
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / (sx * sy)


def _affine_two_channel(seed=7, n=2000, width=50, inject_every=5):
    """R = 0.55*G + 0.2 的精确仿射数据；把部分 R 人工置 1.0 模拟饱和裁剪。"""
    rng = random.Random(seed)
    g = [0.05 + 0.75 * rng.random() for _ in range(n)]  # < 0.8，阈值 0.9 下不裁 G
    a, b = 0.55, 0.2
    r_true = [a * v + b for v in g]
    height = n // width
    image = []
    clipped = []
    for y in range(height):
        row = []
        for x in range(width):
            i = y * width + x
            if i % inject_every == 0:
                row.append((1.0, g[i]))
                clipped.append(i)
            else:
                row.append((r_true[i], g[i]))
        image.append(row)
    return image, r_true, clipped, (a, b)


def _affine_three_channel(seed=11, n=3000, width=60):
    """R = 0.5G + 0.3B + 0.1 的精确多元仿射数据。"""
    rng = random.Random(seed)
    g = [0.05 + 0.65 * rng.random() for _ in range(n)]
    bch = [0.05 + 0.65 * rng.random() for _ in range(n)]
    r_true = [0.5 * gi + 0.3 * bi + 0.1 for gi, bi in zip(g, bch)]
    clipped = {i for i in range(n) if rng.random() < 0.15}
    height = n // width
    image = []
    for y in range(height):
        row = []
        for x in range(width):
            i = y * width + x
            if i in clipped:
                row.append((1.0, g[i], bch[i]))
            else:
                row.append((r_true[i], g[i], bch[i]))
        image.append(row)
    return image, r_true, clipped


def _random_rgb(seed, rows, cols, lo=0.0, hi=1.0):
    rng = random.Random(seed)
    return [
        [tuple(lo + (hi - lo) * rng.random() for _ in range(3)) for _ in range(cols)]
        for _ in range(rows)
    ]


# ---------------------------------------------------------------------------
# 基础契约与形状
# ---------------------------------------------------------------------------
def test_shipped_fixture_contract():
    h = Highlight(0.99)
    mask = h.clipped(SHIPPED_IMG)
    assert isinstance(mask, list) and len(mask) == 2
    assert len(mask[0]) == 1 and len(mask[1]) == 1
    # 只有第二行第一像素的 R=1.0 被裁
    assert mask[0][0] == (False, False, False)
    assert mask[1][0] == (True, False, False)

    out = h.rebuild(SHIPPED_IMG)
    assert isinstance(out, list) and len(out) == 2
    assert isinstance(out[0][0], float)  # 题面 smoke 的探针
    assert all(isinstance(v, float) for px in out for v in px)
    assert h.ratio(SHIPPED_IMG) == pytest.approx(1.0 / 6.0, abs=1e-15)

    grid = h.rebuild_grid(SHIPPED_IMG)
    assert grid == [[out[0]], [out[1]]]
    assert [px for row in grid for px in row] == out


def test_constructor_boundaries():
    assert Highlight(1).thresh == 1.0
    assert Highlight(1.0).thresh == 1.0
    assert Highlight(0.01).thresh == 0.01
    with pytest.raises(InvalidThresholdError):
        Highlight(True)  # bool 不是合法阈值
    with pytest.raises(ValueError):
        Highlight(0.0)


# ---------------------------------------------------------------------------
# 解析相关性重建：两通道 / 三通道
# ---------------------------------------------------------------------------
def test_two_channel_analytic_correlation_recovery():
    image, r_true, clipped, (a, b) = _affine_two_channel()
    h = Highlight(0.9)
    out = h.rebuild(image)

    assert len(out) == len(r_true)
    # 被人工饱和的位置必须还原到解析真值（机器精度量级）
    max_err = max(abs(out[i][0] - r_true[i]) for i in clipped)
    assert max_err <= 1e-9, max_err
    # 未饱和位置本来就在解析线上，同样不应被改动
    for i in range(len(r_true)):
        if i not in set(clipped):
            assert out[i][0] == r_true[i]
    # 重建通道与真值的相关性等于解析值（精确仿射 => 1.0），偏差 <= 1e-6
    r_rebuilt = [out[i][0] for i in range(len(r_true))]
    corr = _pearson(r_rebuilt, r_true)
    assert abs(corr - 1.0) <= 1e-6, corr
    # 与实现自带相关矩阵的独立核算一致
    mat = h.correlation_matrix(image)
    assert mat[0][1] == pytest.approx(_pearson([px[0] for row in image for px in row],
                                               [px[1] for row in image for px in row]),
                                       abs=1e-12)
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0  # 生成参数本身在域内


def test_three_channel_multivariate_analytic_recovery():
    image, r_true, clipped = _affine_three_channel()
    h = Highlight(0.95)
    out = h.rebuild(image)

    max_err = max(abs(out[i][0] - r_true[i]) for i in clipped)
    assert max_err <= 1e-8, max_err
    r_rebuilt = [out[i][0] for i in range(len(r_true))]
    corr = _pearson(r_rebuilt, r_true)
    assert abs(corr - 1.0) <= 1e-6, corr
    # 所有输出通道有限且在 [0,1]
    for px in out:
        assert len(px) == 3
        for v in px:
            assert math.isfinite(v) and 0.0 <= v <= 1.0


@pytest.mark.parametrize("seed", range(12))
def test_reconstruction_in_unit_interval_random(seed):
    rng = random.Random(seed)
    img = _random_rgb(seed, rng.randint(1, 8), rng.randint(1, 12))
    t = rng.choice([0.5, 0.8, 0.9, 0.95, 0.99])
    # 随机注入一些饱和点
    for y, row in enumerate(img):
        for x, px in enumerate(row):
            if rng.random() < 0.1:
                _r, g, b = px
                img[y][x] = (1.0, g, b)
    out = Highlight(t).rebuild(img)
    assert len(out) == sum(len(r) for r in img)
    for px in out:
        for v in px:
            assert isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# 未饱和像素逐像素不变（<= 1e-12，实际精确相等）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_unsaturated_channels_unchanged(seed):
    img = _random_rgb(1000 + seed, 6, 10)
    h = Highlight(0.99)
    mask = h.clipped(img)
    grid = h.rebuild_grid(img)
    for y, row in enumerate(img):
        for x, px in enumerate(row):
            for c, value in enumerate(px):
                if not mask[y][x][c]:
                    got = grid[y][x][c]
                    assert abs(got - value) <= 1e-12
                    assert got == float(value)


def test_rebuild_deterministic_and_does_not_mutate_input():
    img = _random_rgb(55, 4, 7)
    snapshot = [[tuple(px) for px in row] for row in img]
    h = Highlight(0.9)
    out1 = h.rebuild(img)
    out2 = h.rebuild(img)
    assert out1 == out2
    h.clipped(img)
    h.ratio(img)
    h.correlation_matrix(img)
    assert img == snapshot
    # 展平接口与嵌套接口一致
    grid = h.rebuild_grid(img)
    assert [px for row in grid for px in row] == h.rebuild(img)


# ---------------------------------------------------------------------------
# 重建比例随阈值单调不增，且与独立计数一致
# ---------------------------------------------------------------------------
def test_ratio_monotonic_with_threshold_random():
    img = _random_rgb(20261205, 25, 40)
    thresholds = [0.05, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 0.99, 1.0]
    ratios = [Highlight(t).ratio(img) for t in thresholds]
    assert all(ratios[i] >= ratios[i + 1] - 1e-15 for i in range(len(ratios) - 1)), ratios
    total = sum(len(row) for row in img) * 3
    for t, r in zip(thresholds, ratios):
        independent = sum(1 for row in img for px in row for v in px if v >= t) / total
        assert r == pytest.approx(independent, abs=1e-15)


def test_ratio_monotonic_boundary_values():
    # 含恰好落在阈值上的值，验证 >= 语义与嵌套集合单调性
    img = [[(0.0, 0.5, 0.9), (0.99, 1.0, 0.5)]]
    # 含恰好落在阈值上的值，验证 >= 语义与嵌套集合单调性
    legal = [0.01, 0.5, 0.9, 0.99, 1.0]
    ratios = [Highlight(t).ratio(img) for t in legal]
    assert all(ratios[i] >= ratios[i + 1] for i in range(len(ratios) - 1)), ratios
    # t=1.0：只有一个恰好为 1.0 的通道（0.99 < 1，两个 0.5 也不计）
    assert Highlight(1.0).ratio(img) == pytest.approx(1.0 / 6.0, abs=1e-15)
    # t=0.9：0.9、0.99、1.0 三个值（0.9 按 >= 计入）
    assert Highlight(0.9).ratio(img) == pytest.approx(3.0 / 6.0, abs=1e-15)


# ---------------------------------------------------------------------------
# 全饱和：必须给出可辨识、可测的重建值
# ---------------------------------------------------------------------------
def test_fully_saturated_single_pixel_gives_identifiable_values():
    h = Highlight(0.99)
    out = h.rebuild([[(1.0, 1.0, 1.0)]])
    assert isinstance(out, list) and len(out) == 1
    px = out[0]
    assert len(px) == 3
    assert all(isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in px)
    # 不是把饱和天花板 1.0 原样留下：给出阈值锚定的确定重建值
    assert all(v == pytest.approx(0.99, abs=1e-12) for v in px)
    # 确定性
    assert h.rebuild([[(1.0, 1.0, 1.0)]]) == out


def test_fully_clipped_channel_with_varying_donors():
    rng = random.Random(3)
    img = [[(1.0, 0.1 + 0.8 * rng.random(), 0.1 + 0.8 * rng.random())] for _ in range(40)]
    h = Highlight(0.9)
    out = h.rebuild(img)
    assert len(out) == 40
    for i, px in enumerate(out):
        assert math.isfinite(px[0]) and 0.0 <= px[0] <= 1.0
        assert px[0] == pytest.approx(0.9, abs=1e-12)  # 无干净样本 -> 阈值锚定，可测
        # 供体通道未饱和，逐值不变
        assert px[1] == img[i][0][1]
        assert px[2] == img[i][0][2]


# ---------------------------------------------------------------------------
# 非法阈值 / 非法通道数：可区分报错
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0.0, -0.1, 1.01, 1.5, float("nan"), float("inf"),
                                 float("-inf"), "0.9", None, [0.9], True])
def test_invalid_threshold_raises_distinct_error(bad):
    with pytest.raises(InvalidThresholdError):
        Highlight(bad)
    with pytest.raises(ValueError):
        Highlight(bad)


@pytest.mark.parametrize("bad_image", [
    [[(0.5,)]],                       # 单通道：没有“其他通道”可相关
    [[0.5]],                          # 像素是标量而非通道序列
    [[(0.5, 0.6, 0.7), (0.1, 0.2)]],  # 通道数不一致
])
def test_invalid_channel_count_raises_distinct_error(bad_image):
    with pytest.raises(InvalidChannelCountError):
        Highlight(0.9).rebuild(bad_image)
    with pytest.raises(ValueError):
        Highlight(0.9).rebuild(bad_image)


def test_threshold_and_channel_errors_are_distinguishable():
    with pytest.raises(ValueError) as exc_t:
        Highlight(0.0)
    with pytest.raises(ValueError) as exc_c:
        Highlight(0.9).rebuild([[(0.5,)]])
    assert type(exc_t.value) is InvalidThresholdError
    assert type(exc_c.value) is InvalidChannelCountError
    assert InvalidThresholdError is not InvalidChannelCountError
    assert issubclass(InvalidThresholdError, HighlightError)
    assert issubclass(InvalidChannelCountError, HighlightError)
    assert issubclass(HighlightError, ValueError)
    assert "阈值" in str(exc_t.value)
    assert "通道" in str(exc_c.value)


@pytest.mark.parametrize("bad_image", [
    [],
    [[]],
    "not-an-image",
    None,
    [[(0.1, 0.2), (0.3, 0.4)], [(0.5, 0.6)]],   # 非矩形
    [[(float("nan"), 0.0)]],
    [[(float("inf"), 0.0)]],
    [[("a", 0.5)]],
])
def test_invalid_images_raise(bad_image):
    h = Highlight(0.9)
    with pytest.raises(ValueError):
        h.rebuild(bad_image)
    with pytest.raises(ValueError):
        h.clipped(bad_image)
    with pytest.raises(ValueError):
        h.ratio(bad_image)


def test_package_exports_public_api():
    assert callable(imghighlight.Highlight)
    for name in ("HighlightError", "InvalidThresholdError",
                 "InvalidChannelCountError", "InvalidImageError"):
        assert hasattr(imghighlight, name)


# ---------------------------------------------------------------------------
# 性能：10 万像素 <= 800 ms
# ---------------------------------------------------------------------------
def test_100k_pixels_within_800ms():
    rng = random.Random(20261205)
    rows, cols = 250, 400  # 100,000 像素
    img = [
        [tuple(rng.random() for _ in range(3)) for _ in range(cols)]
        for _ in range(rows)
    ]
    for i in range(0, rows * cols, 17):
        y, x = divmod(i, cols)
        _r, g, b = img[y][x]
        img[y][x] = (1.0, g, b)  # 约 6% 像素的 R 饱和

    h = Highlight(0.95)
    h.rebuild(img)  # 预热（校验/分配/首次建模）

    timings = []
    for _ in range(3):
        start = time.perf_counter()
        result = h.rebuild(img)
        timings.append((time.perf_counter() - start) * 1000.0)

    assert len(result) == rows * cols
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for px in result for v in px)
    best_ms = min(timings)
    print("\n[perf] 100k RGB rebuild timings ms:", ["%.1f" % t for t in timings],
          "best=%.1f" % best_ms)
    assert best_ms <= 800.0, "100k pixels rebuild took %.1f ms (best of 3)" % best_ms
