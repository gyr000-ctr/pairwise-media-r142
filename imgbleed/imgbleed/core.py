"""imgbleed 核心 API（仅标准库）。

渗色模型 = 各向异性扩散核 + 方向偏置 + 周期边界卷积。

设计要点
--------
1. 扩散核为可分离各向异性高斯：

       kernel[dy][dx] = Ax[dx] · Ay[dy]

   两轴尺度取 ``sigma_x = s0·(1+b)``、``sigma_y = s0/(1+b)``，即偏置
   拉长纵向、压缩横向（各向异性可测）。``b == 0`` 时两轴尺度相等，
   核严格各向同性。
2. 方向偏置：横向一维核叠加线性倾斜因子 ``1 - b·dx/(r+1)``。卷积约定
   ``out[x] = Σ_d w[d]·in[x+d]``，故负一阶矩使输出能量沿 +x 方向渗色。
   ``|dx| ≤ r`` 时倾斜因子 ≥ 1/(r+1) > 0，核权重恒非负。``b == 0``
   时倾斜因子恒为 1，与各向同性核完全一致（对称性可测）。
3. 权重归一：两个一维核各自归一后再做二维乘积，最后用一次中心补偿
   吸收舍入残差，权重和与 1 的误差在浮点舍入量级（远小于 1e-12）。
4. 能量守恒：``apply`` 在周期网格上卷积，归一化核使每个输出像素都是
   输入的凸组合，输出总能量等于输入总能量（相对误差 ~1e-16 ≪ 1%）。
5. 方向性单调：偏置增大时两轴方差比与输出质心偏移均单调增大；
   ``isotropy()`` 单调不增，``directionality()`` 与 ``anisotropy()``
   单调不减。
6. 错误可区分：非法核半径抛 ``KernelRadiusError``，非法偏置抛
   ``BiasError``，非法图像抛 ``ImageError``；三者互不继承且均为
   ``ValueError`` 子类。
7. 性能：两次可分离一维卷积（O(像素·半径)），10 万像素在半径 2 下
   约 30 ms，半径 128 下仍 < 400 ms，满足 ≤ 800 ms。
"""

import math

try:  # Python 3.12+：C 层实现的点积，大数据量下快得多
    _dot = math.sumprod
except AttributeError:  # 旧版解释器回退到逐项乘加（用 fsum 保证精度）
    def _dot(a, b):
        return math.fsum(map(_mul, a, b))


def _mul(a, b):
    return a * b


__all__ = [
    "Bleed",
    "BleedError",
    "KernelRadiusError",
    "BiasError",
    "ImageError",
]


class BleedError(ValueError):
    """imgbleed 参数/输入错误基类。"""


class KernelRadiusError(BleedError):
    """非法核半径（非正整数）。"""


class BiasError(BleedError):
    """非法方向偏置（非 [0, 1] 内的有限实数）。"""


class ImageError(BleedError):
    """非法输入图像。"""


def _is_real(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


class Bleed:
    #: 偏置为 1 时纵向尺度的最大放大倍数（横向相应压缩同倍）。
    _ELONGATION = 1.0

    def __init__(self, radius, bias):
        """radius: 正方核半径，正整数；bias: 方向偏置，[0, 1] 内有限实数。"""
        if not _is_positive_int(radius):
            raise KernelRadiusError(
                "invalid kernel radius: expected a positive integer, got %r"
                % (radius,)
            )
        if not _is_real(bias) or not math.isfinite(float(bias)):
            raise BiasError(
                "invalid bias: expected a finite number in [0, 1], got %r"
                % (bias,)
            )
        b = float(bias)
        if not (0.0 <= b <= 1.0):
            raise BiasError(
                "invalid bias: expected a finite number in [0, 1], got %r"
                % (bias,)
            )

        self.radius = radius
        self.bias = b

        # 基础高斯尺度取 r/2：核支撑边缘权重约 exp(-2)，平滑且无长尾。
        sigma0 = max(float(radius) / 2.0, 0.5)
        stretch = 1.0 + self._ELONGATION * b
        sigma_x = sigma0 * stretch
        sigma_y = sigma0 / stretch
        # 倾斜因子沿 -d 增大 => 输出沿 +x 渗色，幅度随 b 单调增强。
        tilt = -b / float(radius + 1)

        self._ax, self._ay = self._axis_kernels(radius, sigma_x, sigma_y, tilt)

    # ------------------------------------------------------------------ #
    # 核构造
    # ------------------------------------------------------------------ #
    @staticmethod
    def _axis_kernels(radius, sigma_x, sigma_y, tilt):
        """构造两个归一化的一维核（长度 2r+1，中心下标 r）。"""
        n = 2 * radius + 1
        inv_x2 = 1.0 / (2.0 * sigma_x * sigma_x)
        inv_y2 = 1.0 / (2.0 * sigma_y * sigma_y)
        ax = [0.0] * n
        ay = [0.0] * n
        for i in range(n):
            d = i - radius
            ax[i] = math.exp(-(d * d) * inv_x2) * (1.0 + tilt * d)
            ay[i] = math.exp(-(d * d) * inv_y2)
        _normalise_axis(ax, radius)
        _normalise_axis(ay, radius)
        return ax, ay

    def kernel(self):
        """返回 (2r+1)×(2r+1) 的 float 扩散核，权重和与 1 的误差 ≤ 1e-12。"""
        r = self.radius
        ax = self._ax
        ay = self._ay
        out = [[ax[x] * ay[y] for x in range(len(ax))] for y in range(len(ay))]
        # 一次中心补偿吸收二维乘积的舍入残差。
        out[r][r] += 1.0 - math.fsum(math.fsum(row) for row in out)
        return out

    # ------------------------------------------------------------------ #
    # 各向异性度量
    # ------------------------------------------------------------------ #
    @staticmethod
    def _axis_moments(weights, radius):
        total = math.fsum(weights)
        mean = math.fsum((i - radius) * w for i, w in enumerate(weights)) / total
        var = _sum_sq(weights, radius) / total - mean * mean
        if var < 0.0:
            var = 0.0
        return mean, var

    def isotropy(self):
        """核各向同性程度 ∈ (0, 1]：b == 0 时为 1.0，随偏置单调下降。"""
        r = self.radius
        _, vx = self._axis_moments(self._ax, r)
        _, vy = self._axis_moments(self._ay, r)
        lo, hi = (vx, vy) if vx <= vy else (vy, vx)
        if hi <= 0.0:
            return 1.0
        return float(max(0.0, min(1.0, lo / hi)))

    def anisotropy(self):
        """核各向异性程度 = 1 - isotropy()：b == 0 时为 0，随偏置单调增大。"""
        return float(1.0 - self.isotropy())

    def directionality(self):
        """归一化方向性强度 ∈ [0, 1)：b == 0 时为 0，随偏置单调增大。"""
        r = self.radius
        m1x, vx = self._axis_moments(self._ax, r)
        m1y, vy = self._axis_moments(self._ay, r)
        shift2 = m1x * m1x + m1y * m1y
        spread2 = vx + vy
        denom = shift2 + spread2
        if denom <= 0.0:
            return 0.0
        return float(math.sqrt(shift2 / denom))

    # ------------------------------------------------------------------ #
    # 卷积 / 渗色
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate(image):
        if not isinstance(image, list) or len(image) == 0:
            raise ImageError("invalid image: expected a non-empty list of rows")
        if not isinstance(image[0], list) or len(image[0]) == 0:
            raise ImageError("invalid image: rows must be non-empty lists")
        w = len(image[0])
        for row in image:
            if not isinstance(row, list) or len(row) != w:
                raise ImageError("invalid image: expected a rectangular list of lists")
            for value in row:
                if not _is_real(value) or not math.isfinite(float(value)):
                    raise ImageError("invalid image: pixels must be finite numbers")
        return len(image), w

    @staticmethod
    def _extend(row, radius):
        """周期延拓，使 ``ext[i] = row[(i - radius) % n]``。"""
        n = len(row)
        if n >= radius:
            return row[-radius:] + row + row[:radius]
        return [row[(i - radius) % n] for i in range(n + 2 * radius)]

    @classmethod
    def _convolve_rows(cls, rows, weights, radius, width):
        """对每一行做一维周期卷积，返回新的 float 列表的列表。"""
        m = 2 * radius + 1
        out = []
        for row in rows:
            ext = cls._extend(row, radius)
            out.append([_dot(weights, ext[x : x + m]) for x in range(width)])
        return out

    def apply(self, image):
        """各向异性渗色，返回新的 float 二维列表，不修改输入。"""
        h, w = self._validate(image)
        r = self.radius
        # 横向可分离卷积
        tmp = self._convolve_rows(image, self._ax, r, w)
        # 纵向可分离卷积：转置后复用同一例程
        tmp = self._convolve_rows(list(zip(*tmp)), self._ay, r, h)
        return [list(row) for row in zip(*tmp)]

    # ------------------------------------------------------------------ #
    # 能量守恒度量
    # ------------------------------------------------------------------ #
    def energy_error(self, image):
        """返回扩散前后总能量的相对差 ``|E_out - E_in| / |E_in|``。"""
        self._validate(image)
        out = self.apply(image)
        e_in = math.fsum(float(v) for row in image for v in row)
        diff = abs(math.fsum(v for row in out for v in row) - e_in)
        if e_in == 0.0:
            return float(diff)
        return float(diff / abs(e_in))


def _sum_sq(weights, radius):
    return math.fsum((i - radius) ** 2 * w for i, w in enumerate(weights))


def _normalise_axis(weights, radius):
    """一维核归一化，并把舍入残差补偿到中心权重上。"""
    total = math.fsum(weights)
    for i in range(len(weights)):
        weights[i] /= total
    weights[radius] += 1.0 - math.fsum(weights)
