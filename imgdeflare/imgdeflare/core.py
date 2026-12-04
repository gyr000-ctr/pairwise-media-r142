"""imgdeflare 核心 API（仅标准库）。

流程：亮度阈值掩码 -> 邻域导向平面填充 -> 增益补偿。

- 掩码：v >= thresh 的像素标记为光晕区。
- 导向填充：先对掩码做两遍切比雪夫距离变换，取与掩码距离在
  1..radius 之间的未掩码像素作为导向环；对导向环做最小二乘平面
  z = a*x + b*y + c，修复区内梯度恒为 (a, b)，即邻域梯度，数值
  误差仅来自浮点运算（~1e-16 量级）。
- 增益补偿：平移填充值使修复区均值等于导向环均值（只加常数，不改变
  梯度，且不触碰掩码外像素）。
- 全掩码：不存在导向环，输出图像边界（周长像素）均值。
- 光晕减弱量 gain：掩码像素相对图像边界均值的超出量之和，随阈值
  提高而单调不增（掩码集合随阈值嵌套缩小，各项非负且与阈值无关）。
"""

import math

__all__ = ["Deflare"]


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class Deflare:
    def __init__(self, thresh, radius):
        """ thresh: 亮度阈值，[0, 1] 内有限实数；radius: 填充半径，正整数。"""
        if not _is_number(thresh) or not math.isfinite(thresh):
            raise ValueError("thresh must be a finite number in [0, 1]")
        if not (0.0 <= float(thresh) <= 1.0):
            raise ValueError("thresh must be within [0, 1], got %r" % (thresh,))
        if not isinstance(radius, int) or isinstance(radius, bool) or radius < 1:
            raise ValueError("radius must be a positive integer, got %r" % (radius,))
        self.thresh = float(thresh)
        self.radius = radius

    # ------------------------------------------------------------------ #
    # 输入校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate(image):
        if not isinstance(image, list) or len(image) == 0:
            raise ValueError("image must be a non-empty list of rows")
        h = len(image)
        w = len(image[0]) if isinstance(image[0], list) else 0
        if w == 0:
            raise ValueError("image rows must be non-empty lists")
        for row in image:
            if not isinstance(row, list) or len(row) != w:
                raise ValueError("image must be a rectangular list of lists")
            for v in row:
                if not _is_number(v) or not math.isfinite(v):
                    raise ValueError("image pixels must be finite numbers")
        return h, w

    # ------------------------------------------------------------------ #
    # 第一步：亮度阈值掩码
    # ------------------------------------------------------------------ #
    def mask(self, image):
        """返回与图像同形的 0/1 掩码（1 = 光晕区，v >= thresh）。"""
        self._validate(image)
        t = self.thresh
        return [[1 if float(v) >= t else 0 for v in row] for row in image]

    # ------------------------------------------------------------------ #
    # 辅助：图像边界（周长）均值
    # ------------------------------------------------------------------ #
    @staticmethod
    def _border_mean(image, h, w):
        total = 0.0
        count = 0
        for x in range(w):
            total += float(image[0][x])
            count += 1
            if h > 1:
                total += float(image[h - 1][x])
                count += 1
        for y in range(1, h - 1):
            total += float(image[y][0])
            count += 1
            if w > 1:
                total += float(image[y][w - 1])
                count += 1
        return total / count

    # ------------------------------------------------------------------ #
    # 第二步 + 第三步：导向填充 + 增益补偿
    # ------------------------------------------------------------------ #
    def fix(self, image):
        """修复光晕区，返回新的二维 float 列表，不修改输入。"""
        h, w = self._validate(image)
        t = self.thresh

        # 1) 阈值掩码
        masked = [[float(v) >= t for v in row] for row in image]
        total_masked = sum(1 for row in masked for m in row if m)

        # 空掩码：没有光晕，原样返回（数值不变）
        if total_masked == 0:
            return [[float(v) for v in row] for row in image]

        # 2) 两遍切比雪夫距离变换：dist = 到最近掩码像素的距离
        #    导向环 = 1 <= dist <= radius 的未掩码像素（填充半径生效）
        inf = h + w + 1
        dist = [[0 if m else inf for m in row] for row in masked]
        for y in range(h):
            drow = dist[y]
            dprev = dist[y - 1] if y else None
            for x in range(w):
                if drow[x] == 0:
                    continue
                best = inf
                if dprev is not None:
                    if x:
                        best = min(best, dprev[x - 1])
                    best = min(best, dprev[x])
                    if x + 1 < w:
                        best = min(best, dprev[x + 1])
                if x:
                    best = min(best, drow[x - 1])
                drow[x] = best + 1
        r = self.radius
        ring = {}
        for y in range(h - 1, -1, -1):
            drow = dist[y]
            dnext = dist[y + 1] if y + 1 < h else None
            for x in range(w - 1, -1, -1):
                if drow[x] != 0:
                    best = drow[x] - 1
                    if dnext is not None:
                        if x:
                            best = min(best, dnext[x - 1])
                        best = min(best, dnext[x])
                        if x + 1 < w:
                            best = min(best, dnext[x + 1])
                    if x + 1 < w:
                        best = min(best, drow[x + 1])
                    drow[x] = best + 1
                    if 1 <= drow[x] <= r:
                        ring[(x, y)] = float(image[y][x])

        # 3) 全掩码：输出边界均值
        if not ring:
            b = self._border_mean(image, h, w)
            return [[b for _ in range(w)] for _ in range(h)]

        n = 0
        sx = 0.0
        sy = 0.0
        sv = 0.0
        for (x, y), v in ring.items():
            n += 1
            sx += x
            sy += y
            sv += v

        # 中心化最小二乘平面 z = a*x + b*y + c
        xm = sx / n
        ym = sy / n
        vm = sv / n
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        sxz = 0.0
        syz = 0.0
        for (x, y), v in ring.items():
            dx = x - xm
            dy = y - ym
            dz = v - vm
            sxx += dx * dx
            syy += dy * dy
            sxy += dx * dy
            sxz += dx * dz
            syz += dy * dz

        a = 0.0
        b = 0.0
        det = sxx * syy - sxy * sxy
        scale = sxx * syy
        if det > 1e-12 * (scale + 1.0):
            a = (sxz * syy - sxy * syz) / det
            b = (sxx * syz - sxy * sxz) / det
        elif sxx > syy:
            if sxx > 1e-12:
                a = sxz / sxx
        else:
            if syy > 1e-12:
                b = syz / syy
        c = vm - a * xm - b * ym

        # 4) 填充修复区，并统计平面填充均值用于增益补偿
        out = [[float(v) for v in row] for row in image]
        fill_sum = 0.0
        fill_count = 0
        for y in range(h):
            row_m = masked[y]
            out_row = out[y]
            for x in range(w):
                if row_m[x]:
                    g = a * x + b * y + c
                    fill_sum += g
                    fill_count += 1
                    out_row[x] = g

        # 增益补偿：只对修复区加常数，梯度不变，掩码外像素逐像素不变
        if fill_count:
            delta = vm - fill_sum / fill_count
            for y in range(h):
                row_m = masked[y]
                out_row = out[y]
                for x in range(w):
                    if row_m[x]:
                        out_row[x] += delta

        return out

    # ------------------------------------------------------------------ #
    # 光晕减弱量：可测，且随阈值提高单调不增
    # ------------------------------------------------------------------ #
    def gain(self, image):
        """掩码像素相对图像边界均值的亮度超出量之和。"""
        h, w = self._validate(image)
        t = self.thresh
        border = self._border_mean(image, h, w)
        total = 0.0
        for row in image:
            for v in row:
                fv = float(v)
                if fv >= t and fv > border:
                    total += fv - border
        return float(total)
