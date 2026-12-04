"""imgsmudge 核心 API（初始未实现，仅标准库）。"""


class Smudge:
    def __init__(self, radius, cap):
        """构造"""
        raise NotImplementedError

    def stroke(self, p, d):
        """涂抹"""
        raise NotImplementedError

    def apply(self, image):
        """应用"""
        raise NotImplementedError
