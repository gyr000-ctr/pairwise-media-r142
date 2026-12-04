"""imghighlight 核心 API（高光重建：饱和检测 + 通道相关性 + 重建）。

仅使用 Python 标准库。

数据约定
--------
``image`` 是 ``list[行]``，每行是 ``list[像素]``，每个像素是长度为 C 的
tuple/list 通道值（归一化实数，C >= 2，同一图像通道数一致）。

输出形状（与 tests/test_core.py 的探针一致）
--------------------------------------------
* ``clipped(image)`` 返回 H×W×C 的嵌套布尔掩码，``mask[y][x][c]`` 为 True
  表示该通道值 ``v >= thresh``，即被饱和裁剪；
* ``rebuild(image)`` 返回**按行优先展平的像素列表**，每个元素是长度 C 的
  float 元组，因此 ``rebuild(image)[i][c]`` 是第 i 个像素第 c 通道的重建值
  （``rebuild(image)[0][0]`` 即第一个像素的第一通道，是 float）；
* ``rebuild_grid(image)`` 返回与输入同构的 H×W 嵌套像素列表。

重建方法
--------
1. 按阈值逐通道检测饱和位（``v >= thresh``），未饱和通道原样保留
   （拷贝出的 float 值与输入逐位相等，误差为 0）。
2. 取“所有通道都未饱和”的干净像素，在一次扫描中累积通道一阶/二阶矩，
   对每个被裁剪通道 c 用其余 C-1 个通道做带截距的多元仿射最小二乘
   （正规方程 + 部分主元高斯消元）。数据满足解析仿射关系时，系数与
   预测值只含浮点舍入误差（~1e-15 量级），相关性与解析式一致到 1e-6。
3. 矩阵退化（样本不足/完全共线）时退化为与目标通道 Pearson 相关性最强的
   单通道仿射回归；再退化为按干净像素通道均值做的等斜率增量传播。
4. 完全没有干净像素（如整图全饱和）时，裁剪通道用阈值本身作为可辨识的
   保守重建值（阈值是“可靠未饱和”的上界），保证有限、确定、可测。
5. 对同一像素内多个通道同时被裁剪的情况做两轮不动点重预测（供体通道
   使用上一轮重建值），最后把所有重建通道钳制到 [0, 1]。

``ratio(image)`` 返回被裁剪通道数 / 总通道数；阈值提高时裁剪集合嵌套
缩小，故该比例关于阈值单调不增。
"""

import math

__all__ = [
    "Highlight",
    "HighlightError",
    "InvalidThresholdError",
    "InvalidChannelCountError",
    "InvalidImageError",
]


class HighlightError(ValueError):
    """imghighlight 所有报错的共同基类；本身是 ValueError，兼容只捕获 ValueError 的调用方。"""


class InvalidThresholdError(HighlightError):
    """饱和度阈值非法（非有限实数或不在 (0, 1]）。"""


class InvalidChannelCountError(HighlightError):
    """通道数或像素通道结构非法（像素不是通道序列、通道数 < 2、通道数不一致）。"""


class InvalidImageError(HighlightError):
    """图像结构或像素数值非法（空图像、非矩形、非有限数值等）。"""


def _is_finite_number(value):
    """数值且非 bool，并且有限（拒绝 NaN / Inf）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _moment(matrix, a, b):
    """取对称二阶矩矩阵 M[a][b]（只存了上三角）。"""
    if a <= b:
        return matrix[a][b]
    return matrix[b][a]


class Highlight:
    """高光重建器。

    参数
    ----
    thresh: float
        饱和度阈值，必须是有限实数且 ``0 < thresh <= 1``。通道值
        ``v >= thresh`` 判定为饱和裁剪。阈值取 0 会把所有通道判为饱和，
        因此按非法阈值处理。
    """

    def __init__(self, thresh):
        if not _is_finite_number(thresh):
            raise InvalidThresholdError(
                "非法饱和度阈值：阈值必须是 (0, 1] 内的有限实数，收到 %r" % (thresh,)
            )
        t = float(thresh)
        if not (0.0 < t <= 1.0):
            raise InvalidThresholdError(
                "非法饱和度阈值：阈值必须在 (0, 1] 内（0 会把所有通道判为饱和），"
                "收到 %r" % (thresh,)
            )
        self.thresh = t

    # ------------------------------------------------------------------ #
    # 输入校验与规范化
    # ------------------------------------------------------------------ #
    def _prepare(self, image):
        """校验图像并展平为行优先像素。

        返回 (h, w, channels, pixels, clip_bits, n_clipped)。
        ``pixels[i]`` 是该像素的 float 通道元组；``clip_bits[i]`` 的第 c
        位为 1 表示第 c 通道被裁剪。
        """
        if not isinstance(image, list) or len(image) == 0:
            raise InvalidImageError("非法图像：image 必须是非空的行列表，收到 %r" % type(image).__name__)

        h = len(image)
        w = None
        channels = None
        pixels = []
        clip_bits = []
        n_clipped = 0
        t = self.thresh

        for y, row in enumerate(image):
            if not isinstance(row, list) or len(row) == 0:
                raise InvalidImageError("非法图像：第 %d 行必须是非空像素列表" % y)
            if w is None:
                w = len(row)
            elif len(row) != w:
                raise InvalidImageError(
                    "非法图像：图像必须矩形，第 %d 行有 %d 个像素，预期 %d 个"
                    % (y, len(row), w)
                )

            for x, pixel in enumerate(row):
                if not isinstance(pixel, (tuple, list)):
                    raise InvalidChannelCountError(
                        "非法通道数：第 %d 行第 %d 列的像素必须是通道值的 tuple/list，"
                        "收到 %s：%r" % (y, x, type(pixel).__name__, pixel)
                    )

                c = len(pixel)
                if c < 2:
                    raise InvalidChannelCountError(
                        "非法通道数：跨通道相关性重建至少需要 2 个通道，"
                        "第 %d 行第 %d 列像素只有 %d 个通道" % (y, x, c)
                    )
                if channels is None:
                    channels = c
                elif c != channels:
                    raise InvalidChannelCountError(
                        "非法通道数：通道数不一致，首个像素有 %d 个通道，"
                        "第 %d 行第 %d 列像素有 %d 个" % (channels, y, x, c)
                    )

                values = []
                mask = 0
                for ch, value in enumerate(pixel):
                    if not _is_finite_number(value):
                        raise InvalidImageError(
                            "非法图像：第 %d 行第 %d 列第 %d 通道的值必须是有限数值，"
                            "收到 %r" % (y, x, ch, value)
                        )
                    fv = float(value)
                    values.append(fv)
                    if fv >= t:
                        mask |= 1 << ch
                        n_clipped += 1

                pixels.append(tuple(values))
                clip_bits.append(mask)

        return h, w, channels, pixels, clip_bits, n_clipped

    # ------------------------------------------------------------------ #
    # 饱和检测
    # ------------------------------------------------------------------ #
    def clipped(self, image):
        """返回与图像同构的 H×W×C 布尔饱和掩码（True = 该通道被裁剪）。"""
        h, w, c, _pixels, clip_bits, _n = self._prepare(image)
        mask_grid = []
        index = 0
        for _y in range(h):
            row_mask = []
            for _x in range(w):
                bits = clip_bits[index]
                index += 1
                row_mask.append(tuple(bool((bits >> ch) & 1) for ch in range(c)))
            mask_grid.append(row_mask)
        return mask_grid

    # ------------------------------------------------------------------ #
    # 重建比例
    # ------------------------------------------------------------------ #
    def ratio(self, image):
        """被裁剪通道占全部通道的比例（[0,1] 的 float）。

        对固定图像，阈值 t 越高，满足 v >= t 的通道集合越小，因此
        ratio 关于阈值单调不增（由集合包含关系保证）。
        """
        _h, _w, c, pixels, _bits, n_clipped = self._prepare(image)
        total = len(pixels) * c
        return float(n_clipped) / float(total) if total else 0.0

    # ------------------------------------------------------------------ #
    # 通道相关性矩阵（公开的可观测接口，便于独立核对）
    # ------------------------------------------------------------------ #
    def correlation_matrix(self, image):
        """返回全部像素上的通道 Pearson 相关矩阵（C×C float 列表）。"""
        _h, _w, c, pixels, _bits, _n = self._prepare(image)
        n = len(pixels)
        means = [0.0] * c
        for px in pixels:
            for ch in range(c):
                means[ch] += px[ch]
        inv_n = 1.0 / n
        means = [m * inv_n for m in means]

        cov = [[0.0] * c for _ in range(c)]
        for px in pixels:
            delta = [px[ch] - means[ch] for ch in range(c)]
            for a in range(c):
                da = delta[a]
                row_a = cov[a]
                for b in range(a, c):
                    row_a[b] += da * delta[b]

        matrix = [[0.0] * c for _ in range(c)]
        for a in range(c):
            var_a = cov[a][a]
            for b in range(c):
                sab = _moment(cov, a, b)
                denom = math.sqrt(max(0.0, var_a) * max(0.0, cov[b][b]))
                if denom > 0.0:
                    matrix[a][b] = sab / denom
                elif a == b and var_a > 0.0:
                    matrix[a][b] = 1.0
                else:
                    matrix[a][b] = 0.0
        return matrix

    # ------------------------------------------------------------------ #
    # 重建主流程
    # ------------------------------------------------------------------ #
    def rebuild_grid(self, image):
        """重建并返回与输入同构的 H×W 嵌套像素列表（像素为 float 元组）。"""
        h, w, c, pixels, clip_bits, _n = self._prepare(image)
        rebuilt = self._reconstruct(pixels, clip_bits, c)
        return [rebuilt[y * w:(y + 1) * w] for y in range(h)]

    def rebuild(self, image):
        """重建高光裁剪通道，返回行优先展平的像素列表（每个像素为 float 元组）。

        未饱和通道的值与输入逐值相同；被裁剪通道由其他通道的相关性模型
        估计并钳制到 [0, 1]。结果确定，不修改输入。
        """
        _h, _w, c, pixels, clip_bits, _n = self._prepare(image)
        return self._reconstruct(pixels, clip_bits, c)

    # ------------------------------------------------------------------ #
    # 内部：相关性建模与逐通道预测
    # ------------------------------------------------------------------ #
    def _clean_moments(self, pixels, clip_bits, c):
        """累积“全干净像素”（无任何通道被裁剪）上的一阶/二阶矩。"""
        n_clean = 0
        sum_v = [0.0] * c
        sum_vv = [[0.0] * c for _ in range(c)]
        for i, px in enumerate(pixels):
            if clip_bits[i] != 0:
                continue
            n_clean += 1
            for a in range(c):
                va = px[a]
                sum_v[a] += va
                row_a = sum_vv[a]
                for b in range(a, c):
                    row_a[b] += va * px[b]
        return n_clean, sum_v, sum_vv

    @staticmethod
    def _solve_normal_equations(matrix_a, vector_b):
        """部分主元高斯消元解 A x = b；奇异/病态返回 None。"""
        m = len(vector_b)
        aug = [matrix_a[i][:] + [vector_b[i]] for i in range(m)]

        for col in range(m):
            pivot_row = col
            pivot_abs = abs(aug[col][col])
            for r in range(col + 1, m):
                value = abs(aug[r][col])
                if value > pivot_abs:
                    pivot_abs = value
                    pivot_row = r
            col_scale = 0.0
            for r in range(m):
                av = abs(aug[r][col])
                if av > col_scale:
                    col_scale = av
            # 相对阈值：主元相对于该列量级过小即视为秩亏
            if pivot_abs <= 1e-14 * (1.0 + col_scale):
                return None
            if pivot_row != col:
                aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

            pivot = aug[col][col]
            for r in range(col + 1, m):
                factor = aug[r][col] / pivot
                if factor == 0.0:
                    continue
                row_r = aug[r]
                row_c = aug[col]
                for k in range(col, m + 1):
                    row_r[k] -= factor * row_c[k]

        x = [0.0] * m
        for i in range(m - 1, -1, -1):
            acc = aug[i][m]
            row_i = aug[i]
            for k in range(i + 1, m):
                acc -= row_i[k] * x[k]
            x[i] = acc / row_i[i]

        if not all(math.isfinite(v) for v in x):
            return None
        return x

    def _fit_target_model(self, target, donors, c, n_clean, sum_v, sum_vv):
        """为目标通道拟合预测模型，返回 (kind, payload...)；无法拟合返回 None。

        优先级：多元仿射 OLS -> 最强单供体仿射回归 -> 干净均值增量模型。
        """
        # ---- Level 1：[1, 其余通道] 上的多元最小二乘 ----
        m = c  # 截距 + (c-1) 个供体，共 c 个系数
        a_mat = [[0.0] * m for _ in range(m)]
        b_vec = [0.0] * m

        a_mat[0][0] = float(n_clean)
        b_vec[0] = sum_v[target]
        for k, donor in enumerate(donors, start=1):
            a_mat[0][k] = sum_v[donor]
            a_mat[k][0] = sum_v[donor]
            b_vec[k] = _moment(sum_vv, donor, target)
        for k1, d1 in enumerate(donors, start=1):
            for k2, d2 in enumerate(donors, start=1):
                a_mat[k1][k2] = _moment(sum_vv, d1, d2)

        beta = self._solve_normal_equations(a_mat, b_vec)
        if beta is not None:
            return ("ols", beta, donors)

        # ---- Level 2：与目标 Pearson 相关性最强的单供体仿射回归 ----
        if n_clean >= 2:
            mean_t = sum_v[target] / n_clean
            var_t = _moment(sum_vv, target, target) - sum_v[target] ** 2 / n_clean
            best = None  # (|r|, donor, slope, intercept)
            for donor in donors:
                mean_d = sum_v[donor] / n_clean
                var_d = _moment(sum_vv, donor, donor) - sum_v[donor] ** 2 / n_clean
                cov_td = _moment(sum_vv, target, donor) - sum_v[target] * sum_v[donor] / n_clean
                if var_d <= 1e-18 * (1.0 + _moment(sum_vv, donor, donor)):
                    continue  # 供体在干净像素上是常数，无相关性可学
                slope = cov_td / var_d
                intercept = mean_t - slope * mean_d
                denom = math.sqrt(max(0.0, var_t) * max(0.0, var_d))
                corr = cov_td / denom if denom > 0.0 else 0.0
                score = abs(corr)
                if best is None or score > best[0]:
                    best = (score, donor, slope, intercept)
            if best is not None and all(math.isfinite(v) for v in best[2:]):
                return ("pair", best[1], best[2], best[3])

        # ---- Level 3：干净像素均值上的等斜率增量传播 ----
        if n_clean > 0:
            means = [s / n_clean for s in sum_v]
            return ("delta", means, donors)

        # ---- Level 4：无任何干净像素，阈值锚定 ----
        return ("anchor", self.thresh)

    @staticmethod
    def _predict_raw(model, target, values):
        """用模型对单个像素的当前通道值做预测（不钳制）。"""
        kind = model[0]
        if kind == "ols":
            _kind, beta, donors = model
            pred = beta[0]
            for k, donor in enumerate(donors, start=1):
                pred += beta[k] * values[donor]
            return pred
        if kind == "pair":
            _kind, donor, slope, intercept = model
            return intercept + slope * values[donor]
        if kind == "delta":
            _kind, means, donors = model
            # 每个供体相对干净均值的增量按单位斜率传播到目标，再对供体取平均
            pred = means[target]
            for donor in donors:
                pred += values[donor] - means[donor]
            return pred / len(donors)
        # anchor
        return model[1]

    def _reconstruct(self, pixels, clip_bits, c):
        n = len(pixels)
        clipped_positions = [
            (i, ch)
            for i in range(n)
            for ch in range(c)
            if (clip_bits[i] >> ch) & 1
        ]

        # 没有任何裁剪通道：逐像素原样返回（值完全相同）
        if not clipped_positions:
            return [tuple(px) for px in pixels]

        n_clean, sum_v, sum_vv = self._clean_moments(pixels, clip_bits, c)

        # 只为确实存在裁剪的目标通道拟合模型
        clipped_targets = sorted({ch for _i, ch in clipped_positions})
        models = {}
        for target in clipped_targets:
            donors = [ch for ch in range(c) if ch != target]
            models[target] = self._fit_target_model(
                target, donors, c, n_clean, sum_v, sum_vv
            )

        # 工作副本（未饱和通道保持原始 float，不做任何改动）
        out = [list(px) for px in pixels]

        def fill_pass():
            for i, ch in clipped_positions:
                pred = self._predict_raw(models[ch], ch, out[i])
                if not math.isfinite(pred):
                    pred = self.thresh
                if pred < 0.0:
                    pred = 0.0
                elif pred > 1.0:
                    pred = 1.0
                out[i][ch] = pred

        # 第一遍使用原始供体值；再做两轮重预测，让同像素内互为裁剪的
        # 供体通道使用上一轮重建值（对单通道裁剪的常见情形结果不变）。
        fill_pass()
        for _iteration in range(2):
            before = [out[i][ch] for i, ch in clipped_positions]
            fill_pass()
            after = [out[i][ch] for i, ch in clipped_positions]
            if before == after:
                break

        return [tuple(row) for row in out]
