"""imgsmudge 核心 API：笔刷位移场 + 路径累积 + 撤销栈（仅使用 Python 标准库）。

设计要点
--------
- 维护一张稀疏位移场 ``field``：整数格点 (x, y) -> (dx, dy)，与图像尺寸解耦，
  涂抹位置在图像外也能记录，``apply`` 时只采样落在图像内的格点。
- 每次 ``stroke`` 把笔刷印章（线性衰减权重）按位移向量逐格点累加到位移场，
  累加后按格点钳制位移长度到 ``cap``。累积只有这一条代码路径，因此“一次累积
  涂抹”与“逐次施加”天然逐位一致。
- 撤销栈用紧凑 ``array`` 保存每个被触碰格点涂抹前的精确值，``undo`` 按 LIFO
  精确回滚（不存在的格点删除，存在的格点恢复原值）。
- 空位移场下 ``apply`` 逐值复制原图，不做任何浮点运算，保证空笔刷零误差。
"""

import math
from array import array

__all__ = ["Smudge", "BrushError", "DisplacementError"]


class BrushError(ValueError):
    """非法笔刷参数（半径或采样点）。"""


class DisplacementError(ValueError):
    """非法位移参数（钳制上限或位移向量）。"""


# 格点坐标编码为单个 int 作为位移场的 key（避免热路径上分配 tuple）。
_KEY_SHIFT = 30
_KEY_MASK = (1 << _KEY_SHIFT) - 1
_KEY_Y_BIAS = 1 << (_KEY_SHIFT - 1)


def _encode_key(x, y):
    return (x << _KEY_SHIFT) | ((y + _KEY_Y_BIAS) & _KEY_MASK)


def _is_real(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _point2(v, exc, name):
    """校验长度为 2 的有限实数坐标序列，返回 (float, float)。"""
    if not isinstance(v, (tuple, list)) or len(v) != 2:
        raise exc("%s 必须是长度为 2 的坐标序列" % name)
    a, b = v
    if not (_is_real(a) and _is_real(b)
            and math.isfinite(a) and math.isfinite(b)):
        raise exc("%s 的坐标必须为有限实数" % name)
    return float(a), float(b)


class Smudge:
    """笔刷涂抹器。

    Parameters
    ----------
    radius : int / float
        笔刷半径（格点数），必须为 >= 1 的有限实数。
    cap : int / float
        单格点位移长度上限，必须为正的有限实数。
    """

    def __init__(self, radius, cap):
        if not _is_real(radius) or not math.isfinite(radius) or radius < 1:
            raise BrushError("笔刷半径必须为 >= 1 的有限实数")
        if not _is_real(cap) or not math.isfinite(cap) or cap <= 0:
            raise DisplacementError("位移上限必须为正的有限实数")

        self._r = int(radius)
        self._cap = float(cap)

        # 预计算笔刷印章：圆内整数格点相对中心的偏移与线性衰减权重。
        r = self._r
        stamp = []
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                dist = math.hypot(ox, oy)
                if dist <= r:
                    stamp.append((ox, oy, 1.0 - dist / r))
        self._stamp = stamp

        # 稀疏位移场：encoded key -> [dx, dy]（始终为钳制后的值）。
        self._field = {}

        # 撤销记录：每条 stroke 触碰过的格点及其涂抹前的精确值。
        self._undo_keys = array("q")
        self._undo_vx = array("d")
        self._undo_vy = array("d")
        self._undo_flag = array("b")  # 1 = 涂抹前该格点不存在
        self._undo_marks = [0]        # 每条 stroke 记录起点，首元素为栈底

    # ------------------------------------------------------------------ 涂抹
    def stroke(self, p, d):
        """在点 ``p`` 处按位移向量 ``d`` 施加一次笔刷，累积到位移场。

        Returns
        -------
        bool : 合法涂抹恒为 ``True``（半径 >= 1 时印章至少覆盖中心格点）。
        """
        px, py = _point2(p, BrushError, "p")
        dx, dy = _point2(d, DisplacementError, "d")

        field = self._field
        cap = self._cap
        keys = self._undo_keys
        vxs = self._undo_vx
        vys = self._undo_vy
        flags = self._undo_flag
        mark = len(keys)
        self._undo_marks.append(mark)

        # 零位移是空涂抹：不改动任何格点，但占用一条撤销记录。
        if dx == 0.0 and dy == 0.0:
            return True

        cx = math.floor(px)
        cy = math.floor(py)
        get = field.get

        for ox, oy, w in self._stamp:
            key = _encode_key(cx + ox, cy + oy)
            old = get(key)
            if old is None:
                nvx = dx * w
                nvy = dy * w
            else:
                nvx = dx * w + old[0]
                nvy = dy * w + old[1]

            mag = math.hypot(nvx, nvy)
            if mag > cap:
                if math.isfinite(mag):
                    scale = cap / mag
                    nvx *= scale
                    nvy *= scale
                else:
                    # 极端大数导致 hypot 溢出时，按最大分量归一化。
                    m = abs(nvx) if abs(nvx) >= abs(nvy) else abs(nvy)
                    nvx = cap * nvx / m
                    nvy = cap * nvy / m

            if old is None:
                field[key] = [nvx, nvy]
                keys.append(key)
                vxs.append(0.0)
                vys.append(0.0)
                flags.append(1)
            else:
                keys.append(key)
                vxs.append(old[0])
                vys.append(old[1])
                flags.append(0)
                old[0] = nvx
                old[1] = nvy

        return True

    # ------------------------------------------------------------------ 撤销
    def undo(self):
        """精确回滚上一次 ``stroke``。

        Returns
        -------
        bool : 成功回滚返回 ``True``；撤销栈为空时返回 ``False``。
        """
        marks = self._undo_marks
        if len(marks) <= 1:
            return False
        start = marks.pop()
        field = self._field
        keys = self._undo_keys
        vxs = self._undo_vx
        vys = self._undo_vy
        flags = self._undo_flag

        # 逆序恢复：每条 stroke 内格点唯一，逆序即可还原涂抹前状态。
        for i in range(len(keys) - 1, start - 1, -1):
            key = keys[i]
            if flags[i]:
                del field[key]
            else:
                field[key] = [vxs[i], vys[i]]

        del keys[start:]
        del vxs[start:]
        del vys[start:]
        del flags[start:]
        return True

    # -------------------------------------------------------------- 场查询
    def displacement(self, x, y):
        """返回格点 (x, y) 当前的 (dx, dy)，未被触碰过为 (0.0, 0.0)。"""
        if not (_is_real(x) and _is_real(y)
                and math.isfinite(x) and math.isfinite(y)):
            raise BrushError("格点坐标必须为有限实数")
        v = self._field.get(_encode_key(int(x), int(y)))
        if v is None:
            return (0.0, 0.0)
        return (v[0], v[1])

    # ------------------------------------------------------------------ 应用
    @staticmethod
    def _validate_image(image):
        if not isinstance(image, list) or not image:
            raise ValueError("image 必须为非空 list")
        width = None
        channels = None
        for row in image:
            if not isinstance(row, list) or not row:
                raise ValueError("image 的每一行必须为非空 list")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("image 各行长度必须一致")
            for px in row:
                if _is_real(px):
                    if not math.isfinite(px):
                        raise ValueError("像素值必须为有限实数")
                    if channels is None:
                        channels = 0
                    elif channels != 0:
                        raise ValueError("标量与通道像素不能混用")
                elif isinstance(px, (tuple, list)) and px:
                    if channels is None:
                        channels = len(px)
                    elif channels != len(px):
                        raise ValueError("各像素通道数必须一致")
                    for c in px:
                        if not _is_real(c) or not math.isfinite(c):
                            raise ValueError("通道值必须为有限实数")
                else:
                    raise ValueError("像素必须为有限实数或等长通道序列")
        return channels

    def apply(self, image):
        """把累积位移场施加到图像，双线性采样、边界钳制，返回新图像。

        支持灰度（像素为 float）与多通道（像素为等长 tuple/list）图像。
        不修改输入；位移场为空时逐值复制，结果与输入完全相等。
        """
        channels = self._validate_image(image)
        height = len(image)
        width = len(image[0])
        field = self._field

        # 空笔刷：不做任何浮点运算，逐值复制，误差严格为 0。
        if not field:
            return [list(row) for row in image]

        vector = channels != 0
        wm = width - 1
        hm = height - 1
        out = []

        for y in range(height):
            row = image[y]
            orow = []
            for x in range(width):
                v = field.get(_encode_key(x, y))
                if v is None:
                    px = row[x]
                    orow.append(tuple(px) if vector else px)
                    continue

                sx = x + v[0]
                sy = y + v[1]
                x0 = math.floor(sx)
                y0 = math.floor(sy)
                fx = sx - x0
                fy = sy - y0
                x1 = x0 + 1
                y1 = y0 + 1
                if x0 < 0:
                    x0 = 0
                elif x0 > wm:
                    x0 = wm
                if x1 < 0:
                    x1 = 0
                elif x1 > wm:
                    x1 = wm
                if y0 < 0:
                    y0 = 0
                elif y0 > hm:
                    y0 = hm
                if y1 < 0:
                    y1 = 0
                elif y1 > hm:
                    y1 = hm

                p00 = image[y0][x0]
                p01 = image[y0][x1]
                p10 = image[y1][x0]
                p11 = image[y1][x1]

                if vector:
                    orow.append(tuple(
                        p00[c] + (p01[c] - p00[c]) * fx
                        + (p10[c] + (p11[c] - p10[c]) * fx
                           - (p00[c] + (p01[c] - p00[c]) * fx)) * fy
                        for c in range(channels)
                    ))
                else:
                    top = p00 + (p01 - p00) * fx
                    bot = p10 + (p11 - p10) * fx
                    orow.append(top + (bot - top) * fy)
            out.append(orow)

        return out
