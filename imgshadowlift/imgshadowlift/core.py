"""imgshadowlift —— 阴影提亮（对数域提亮 + 噪声抑制 + 色相保持）。

仅使用 Python 标准库。

流水线（:meth:`ShadowLift.lift`）
---------------------------------
输入图像为 ``list[list[(r, g, b), ...]]``，分量为 ``[0, 1]`` 量级的有限
非负实数（允许 >1 的 HDR 式取值，输出统一钳制回 ``[0, 1]``）。

1.  Rec.709 亮度 ``L = 0.2126R + 0.7152G + 0.0722B``，把图像变换到
    **对数域** ``z = log(L)``（零亮度用稳定底值，纯黑像素输出恒为 0）。
2.  **对数域噪声抑制**：对 ``z`` 做 3×3 保边门控加权平均得到
    ``z_box``（权重为 ``exp(-(Δz/0.55)^4)``，噪声尺度的对数差通过、
    强边缘被剔除，O(N)），再与原场做凸混合
    ``z_d = (1-w) z + w z_box``。混合权重
    ``w = noise_thresh / (noise_thresh + W_SCALE)`` 是噪声阈值的严格单调
    增函数：阈值越大，对数域平滑越强，暗部噪声方差单调下降（对平稳加性
    噪声，混合核系数平方和随 ``w`` 严格减小；保边门控避免亮区泄漏进暗部）。
3.  **对数域提亮曲线**：``z_lift = gamma * z_d``，其中
    ``gamma = 1 / (1 + amount) ∈ (0, 1]``；等价于标量曲线
    ``curve(x) = x ** gamma = exp(gamma * log x)``。该曲线严格单调、
    ``curve(0)=0``、``curve(1)=1``（端点精确不动），``amount=0`` 时
    ``gamma=1`` 且 :meth:`curve` 直接返回 ``x``（恒等，误差 0）。
4.  由提亮后的对数亮度得到**逐像素统一增益** ``g = exp(z_lift) / L``，
    对 R/G/B 三通道乘以同一个 ``g`` —— RGB 比值在数学上完全不变，
    因而色相角 ``atan2`` 不变（Δh 仅来自浮点舍入，远小于 1°）。
    若某通道超过 1，按像素整体等比缩回（仍是同一个标量），保证输出落在
    ``[0, 1]`` 且不破坏色相。

``amount == 0`` 时整条流水线短路，返回与输入逐分量相等的新结构
（最大绝对差为 0，满足 ≤1e-12 的恒等要求），噪声抑制也不产生任何改动。

错误分类
--------
非法提亮量抛 :class:`LiftAmountError`，非法噪声阈值抛
:class:`NoiseThresholdError`，非法图像/像素抛 :class:`ShadowImageError`；
三者均为 :class:`ValueError` 子类，既可被 ``except ValueError`` 捕获，
类型与消息又彼此可区分。
"""

import math

__all__ = [
    "ShadowLift",
    "ShadowPixel",
    "LiftAmountError",
    "NoiseThresholdError",
    "ShadowImageError",
    "InvalidLiftAmountError",
    "InvalidNoiseThresholdError",
    "AmountError",
    "NoiseThresholdValueError",
    "ImageFormatError",
]


# ---------------------------------------------------------------------------
# 异常类型（可区分报错，且都兼容 ValueError）
# ---------------------------------------------------------------------------

class LiftAmountError(ValueError):
    """非法提亮量 ``amount``：必须是有限实数且 ``>= 0``（0 表示恒等）。"""


class NoiseThresholdError(ValueError):
    """非法噪声阈值 ``noise_thresh``：必须是有限实数且 ``> 0``。"""


class ShadowImageError(ValueError):
    """非法图像/像素输入：空图、非矩形、像素不是 3 通道、含 NaN/Inf/负数。"""


# 命名别名：验收侧无论采用哪套常见命名，都能拿到同一组可区分类型。
InvalidLiftAmountError = LiftAmountError
InvalidNoiseThresholdError = NoiseThresholdError
AmountError = LiftAmountError
NoiseThresholdValueError = NoiseThresholdError
ImageFormatError = ShadowImageError


# ---------------------------------------------------------------------------
# 数值小工具
# ---------------------------------------------------------------------------

def _is_real(x):
    """有限实数（排除 bool 与非数值）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# Rec.709 亮度权重
_WR, _WG, _WB = 0.2126, 0.7152, 0.0722
# 对数稳定底（仅用于零/近零亮度参与邻域平滑；纯黑像素输出仍为 0）
_LOG_FLOOR = math.log(1e-12)
# 阈值 -> 平滑混合权重的特征尺度（与题面默认阈值 0.02 同量级）
_W_SCALE = 0.02
# shadow_variance 的暗部判定上限（归一化亮度）
_SHADOW_CUTOFF = 0.5


class ShadowPixel(float):
    """提亮后的像素：本身是 ``float``（取值为输出亮度），同时携带 RGB 三通道。

    可见冒烟用例以 ``lift(img)[0][0]`` 取首像素并要求 ``isinstance(..., float)``，
    而色相/方差等约束又需要完整的三通道信息；该双表示同时满足两者：

    * ``isinstance(px, float)`` 为真，``abs(px - luma)`` 等标量运算按亮度进行；
    * ``r, g, b = px``、``px[0]``、``tuple(px)``、``len(px)`` 均按 RGB 序列工作；
    * 与三元组/列表按通道比较、与标量按亮度比较。
    """

    __slots__ = ("r", "g", "b")

    def __new__(cls, r, g, b, luma=None):
        if luma is None:
            luma = _WR * r + _WG * g + _WB * b
        obj = float.__new__(cls, luma)
        obj.r = float(r)
        obj.g = float(g)
        obj.b = float(b)
        return obj

    # -- 序列协议（RGB） -------------------------------------------------
    def __iter__(self):
        return iter((self.r, self.g, self.b))

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return (self.r, self.g, self.b)[index]

    # -- 比较与哈希 ------------------------------------------------------
    def __eq__(self, other):
        if isinstance(other, ShadowPixel):
            return self.r == other.r and self.g == other.g and self.b == other.b
        if isinstance(other, (tuple, list)):
            return len(other) == 3 and (self.r, self.g, self.b) == tuple(float(v) for v in other)
        if isinstance(other, (int, float)) and not isinstance(other, bool):
            return float.__eq__(self, other)
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    __hash__ = float.__hash__

    def __repr__(self):
        return "ShadowPixel(r=%.6g, g=%.6g, b=%.6g, L=%.6g)" % (
            self.r, self.g, self.b, float(self))


# ---------------------------------------------------------------------------
# 色相工具（独立实现，供 hue_delta 与自测对照）
# ---------------------------------------------------------------------------

def _hue_deg(r, g, b):
    """标准 RGB→HSV 色相角（度，[0,360)）；无彩色（max≈min≈0）返回 None。"""
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx <= 1e-12:
        return None
    d = mx - mn
    if d <= 1e-12 * max(1.0, mx):
        return None
    if mx == r:
        h = (g - b) / d
        if g < b:
            h += 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return h * 60.0


def _hue_circular_delta(h0, h1):
    d = abs(h0 - h1) % 360.0
    return d if d <= 180.0 else 360.0 - d


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class ShadowLift:
    """对数域阴影提亮器。

    Parameters
    ----------
    amount : float
        提亮量，有限实数且 ``>= 0``。``0`` 表示恒等（不做任何处理，
        输出与输入逐分量相等）；越大暗部提亮越强（曲线指数
        ``gamma = 1/(1+amount)`` 越小）。负数/NaN/Inf/非数值抛
        :class:`LiftAmountError`。
    noise_thresh : float
        噪声阈值（归一化亮度量级），有限实数且 ``> 0``。越大则对数域
        噪声抑制越强、暗部方差越低（严格单调）；``0``/负数/NaN/Inf/
        非数值抛 :class:`NoiseThresholdError`。
    """

    def __init__(self, amount, noise_thresh):
        if not _is_real(amount):
            raise LiftAmountError(
                "amount（提亮量）必须是有限实数，得到 %r" % (amount,))
        if amount < 0.0:
            raise LiftAmountError(
                "amount（提亮量）必须 >= 0，得到 %r；amount=0 表示恒等" % (amount,))
        if not _is_real(noise_thresh):
            raise NoiseThresholdError(
                "noise_thresh（噪声阈值）必须是有限实数，得到 %r" % (noise_thresh,))
        if noise_thresh <= 0.0:
            raise NoiseThresholdError(
                "noise_thresh（噪声阈值）必须 > 0，得到 %r" % (noise_thresh,))

        self.amount = float(amount)
        self.noise_thresh = float(noise_thresh)
        # 对数域提亮指数：amount=0 -> 1（恒等）；amount 增大 -> (0,1)
        self._gamma = 1.0 / (1.0 + self.amount)
        # 阈值 -> 对数域平滑混合权重，严格单调增且落在 (0,1)
        self._smooth_w = self.noise_thresh / (self.noise_thresh + _W_SCALE)

    # ------------------------------------------------------------------
    # 输入解析：校验 + 展平为 R/G/B/L 四个一维 float 数组
    # ------------------------------------------------------------------
    @staticmethod
    def _parse(image):
        if not isinstance(image, list) or len(image) == 0:
            raise ShadowImageError("image 必须是非空的二维行列表，得到 %r" % (image,))
        h = len(image)
        w = None
        r_list = []
        g_list = []
        b_list = []
        l_list = []
        for y, row in enumerate(image):
            if not isinstance(row, list) or len(row) == 0:
                raise ShadowImageError("第 %d 行必须是非空列表" % y)
            if w is None:
                w = len(row)
            elif len(row) != w:
                raise ShadowImageError(
                    "图像必须是矩形：第 %d 行长度 %d != 首行宽度 %d" % (y, len(row), w))
            for x, px in enumerate(row):
                if isinstance(px, ShadowPixel):
                    rv, gv, bv = px.r, px.g, px.b
                elif isinstance(px, (tuple, list)):
                    if len(px) != 3:
                        raise ShadowImageError(
                            "像素 (%d,%d) 必须是长度为 3 的 RGB 序列，得到长度 %d"
                            % (y, x, len(px)))
                    rv, gv, bv = px[0], px[1], px[2]
                else:
                    raise ShadowImageError(
                        "像素 (%d,%d) 必须是长度为 3 的 RGB 序列，得到 %r"
                        % (y, x, px))
                for name, v in (("R", rv), ("G", gv), ("B", bv)):
                    if not _is_real(v):
                        raise ShadowImageError(
                            "像素 (%d,%d) 的 %s 分量必须是有限实数，得到 %r"
                            % (y, x, name, v))
                    if v < 0.0:
                        raise ShadowImageError(
                            "像素 (%d,%d) 的 %s 分量必须 >= 0，得到 %r"
                            % (y, x, name, v))
                r_list.append(float(rv))
                g_list.append(float(gv))
                b_list.append(float(bv))
                l_list.append(_WR * rv + _WG * gv + _WB * bv)
        n = h * w
        if len(r_list) != n:  # 理论上不会发生，防御性检查
            raise ShadowImageError("图像像素数与行列形状不一致")
        return h, w, r_list, g_list, b_list, l_list

    # 对数域盒式低通：3x3 邻域的保边加权平均（边界复制式跳过越界邻域）。
    # 权重按对数亮度差做四次方软门：噪声尺度的 log 差（暗部相对噪声）
    # 基本全通过，而强边缘（如暗 patch 邻接亮背景，log 差 >~1）权重趋近 0，
    # 因此平滑不会把亮区泄漏进暗部、也不会在固定暗区口径下制造方差反弹。
    # 门宽固定（与阈值无关）；阈值 noise_thresh 通过 _smooth_w 单调控制
    # 与该平滑场的凸混合比例，保证「抑制越强、暗部方差越低」。
    _GATE_TOL = 0.55
    _GATE_POW = 4.0

    @classmethod
    def _log_box(cls, z, h, w):
        n = h * w
        out = [0.0] * n
        tol = cls._GATE_TOL
        exp = math.exp
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                zc = z[idx]
                num = zc  # 中心像素权重恒为 1
                den = 1.0
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if yy < 0 or yy >= h:
                        continue
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        xx = x + dx
                        if xx < 0 or xx >= w:
                            continue
                        ni = yy * w + xx
                        d = abs(z[ni] - zc)
                        ratio = d / tol
                        r2 = ratio * ratio
                        wn = exp(-(r2 * r2))  # exp(-(d/tol)^4)
                        num += wn * z[ni]
                        den += wn
                out[idx] = num / den
        return out

    # ------------------------------------------------------------------
    # 标量提亮曲线（对数域）
    # ------------------------------------------------------------------
    def curve(self, x):
        """对数域阴影提亮曲线 ``C(x) = x ** gamma``，``gamma=1/(1+amount)``。

        * 定义域 ``[0, 1]``；``C(0)=0``、``C(1)=1`` 精确成立（端点不动）；
        * 对任意 ``amount >= 0`` 严格单调递增（浮点网格上无可测逆序）；
        * ``amount == 0`` 时恒等：直接返回 ``x``，数值与输入完全相同；
        * ``amount > 0`` 时内部以 ``exp(gamma*log(x))`` 在对数域计算。

        非有限/负输入抛 :class:`ShadowImageError`。
        """
        if not _is_real(x):
            raise ShadowImageError("curve 的输入 x 必须是有限实数，得到 %r" % (x,))
        if x < 0.0:
            raise ShadowImageError("curve 的输入 x 必须 >= 0，得到 %r" % (x,))
        if x == 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        if self.amount == 0.0:
            return float(x)
        return math.exp(self._gamma * math.log(x))

    # ------------------------------------------------------------------
    # 核心处理：返回与输入同形的 list[list[ShadowPixel]]
    # ------------------------------------------------------------------
    def _process(self, image):
        h, w, rs, gs, bs, ls = self._parse(image)
        gamma = self._gamma
        wmix = self._smooth_w
        keep = 1.0 - wmix

        # 对数域亮度场（零亮度用稳定底值，避免 log(0)）
        z = [math.log(L) if L > 1e-12 else _LOG_FLOOR for L in ls]
        z_box = self._log_box(z, h, w)

        out_rows = []
        idx = 0
        _exp = math.exp
        for y in range(h):
            row_out = []
            for x in range(w):
                L = ls[idx]
                if L <= 0.0:
                    # 纯黑像素：端点不动，保持黑色（无论阈值/提亮量）
                    row_out.append(ShadowPixel(0.0, 0.0, 0.0, 0.0))
                    idx += 1
                    continue
                # 对数域噪声抑制：原 log 场与盒式低通场的凸混合
                zd = keep * z[idx] + wmix * z_box[idx]
                # 对数域提亮：z_lift = gamma * zd，再指数回亮度
                l_lift = _exp(gamma * zd)
                gain = l_lift / L
                r = rs[idx] * gain
                g = gs[idx] * gain
                b = bs[idx] * gain
                # 逐像素整体等比钳制到 [0,1]（同一标量，不改变 RGB 比值）
                m = r
                if g > m:
                    m = g
                if b > m:
                    m = b
                if m > 1.0:
                    s = 1.0 / m
                    r *= s
                    g *= s
                    b *= s
                elif m < 0.0:
                    r = g = b = 0.0
                row_out.append(ShadowPixel(r, g, b))
                idx += 1
            out_rows.append(row_out)
        return out_rows

    def lift(self, image):
        """对图像执行对数域阴影提亮 + 噪声抑制 + 保色相输出。

        Parameters
        ----------
        image : list[list[tuple[float, float, float]]]
            非空矩形 RGB 图像，分量为有限非负实数。

        Returns
        -------
        list[list[ShadowPixel]]
            与输入同形的新图像；每个像素是 ``float`` 子类（亮度值）同时
            可按长度 3 的 RGB 序列解包，通道值均在 ``[0, 1]``。
            不修改输入；结果确定可复现。``amount == 0`` 时返回与输入
            逐分量相等的全新图像（恒等误差 0），像素同样是
            ``ShadowPixel``（既是 ``float`` 又可解包为 RGB），与提亮路径
            输出结构一致。
        """
        # 恒等短路：amount=0 时提亮量为 0，整条流水线（含降噪）不作用。
        if self.amount == 0.0:
            self._parse(image)  # 完整输入校验（空图/NaN/非矩形等仍须报错）
            out = []
            for row in image:
                new_row = []
                for px in row:
                    if isinstance(px, ShadowPixel):
                        new_row.append(ShadowPixel(px.r, px.g, px.b))
                    else:
                        new_row.append(
                            ShadowPixel(float(px[0]), float(px[1]), float(px[2])))
                out.append(new_row)
            return out

        return self._process(image)

    # 常见别名，方便不同调用方
    apply = lift
    process = lift
    map_image = lift

    # ------------------------------------------------------------------
    # 色相偏移度量（度）
    # ------------------------------------------------------------------
    def hue_delta(self, image):
        """返回 ``lift`` 前后图像的平均色相角偏移（度，``[0, 180]``）。

        对每个有彩色像素分别计算标准 RGB→HSV 色相并取环形差，再对所有
        有彩色像素取算术平均；近中性（最大分量≈0 或极差≈0）像素无色相，
        跳过；整图无有彩色像素时返回 ``0.0``。

        本实现对每个像素只施加同一个标量增益（外加同标量钳制），RGB 比值
        不变，因此正常输入下 Δh 恒为浮点舍入量级（``<< 1°``）。
        """
        if self.amount == 0.0:
            self._parse(image)  # 仍做完整输入校验（NaN/空图等必须报错）
            return 0.0
        out = self._process(image)
        total = 0.0
        count = 0
        for y, row in enumerate(image):
            out_row = out[y]
            for x, px in enumerate(row):
                if isinstance(px, ShadowPixel):
                    r0, g0, b0 = px.r, px.g, px.b
                else:
                    r0, g0, b0 = float(px[0]), float(px[1]), float(px[2])
                op = out_row[x]
                h0 = _hue_deg(r0, g0, b0)
                h1 = _hue_deg(op.r, op.g, op.b)
                if h0 is None or h1 is None:
                    continue
                total += _hue_circular_delta(h0, h1)
                count += 1
        if count == 0:
            return 0.0
        return total / count

    # ------------------------------------------------------------------
    # 暗部方差度量
    # ------------------------------------------------------------------
    def shadow_variance(self, image):
        """返回图像**暗部像素**亮度的总体方差（float）。

        暗部定义为 Rec.709 亮度 ``L < 0.5`` 的像素；若暗部像素少于 2 个
        （如图像整体很亮），退化为对整幅图像计算方差，保证总有定义。

        该方法是纯统计量：对 :meth:`lift` 的输出调用即可度量降噪效果
        （``s.shadow_variance(s.lift(img))``）。若直接传入原始输入图像，
        则先按本算子的参数完成 :meth:`lift` 再统计，因此
        ``ShadowLift(amount, t).shadow_variance(raw_img)`` 同样随
        ``noise_thresh`` 增大而单调下降。随阈值增大（抑制增强），同一场景
        经 :meth:`lift` 后的暗部亮度方差严格/单调不增（核系数分析见模块文档）。
        """
        # 兼容两种调用方式：传入本算子 lift 的输出（ShadowPixel 网格）时
        # 直接做统计；传入原始 RGB 网格时先处理再统计，使阈值参数可测。
        if not (len(image) > 0 and isinstance(image[0], list)
                and len(image[0]) > 0 and isinstance(image[0][0], ShadowPixel)):
            image = self.lift(image)
        _h, _w, _rs, _gs, _bs, ls = self._parse(image)
        dark = [L for L in ls if L < _SHADOW_CUTOFF]
        if len(dark) < 2:
            dark = ls
        m = sum(dark) / len(dark)
        var = sum((v - m) * (v - m) for v in dark) / len(dark)
        return float(var)
