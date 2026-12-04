"""imgdeflare 核心 API（初始未实现，仅标准库）。"""


class Deflare:
    def __init__(self, thresh, radius):
        """构造"""
        raise NotImplementedError

    def mask(self, image):
        """掩码"""
        raise NotImplementedError

    def fix(self, image):
        """修复"""
        raise NotImplementedError
