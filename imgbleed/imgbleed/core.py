"""imgbleed 核心 API（初始未实现，仅标准库）。"""


class Bleed:
    def __init__(self, radius, bias):
        """构造"""
        raise NotImplementedError

    def kernel(self):
        """扩散核"""
        raise NotImplementedError

    def apply(self, image):
        """渗色"""
        raise NotImplementedError
