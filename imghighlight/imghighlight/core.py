"""imghighlight 核心 API（初始未实现，仅标准库）。"""


class Highlight:
    def __init__(self, thresh):
        """构造"""
        raise NotImplementedError

    def clipped(self, image):
        """饱和掩码"""
        raise NotImplementedError

    def rebuild(self, image):
        """重建"""
        raise NotImplementedError
