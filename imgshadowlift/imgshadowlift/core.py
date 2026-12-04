"""imgshadowlift 核心 API（初始未实现，仅标准库）。"""


class ShadowLift:
    def __init__(self, amount, noise_thresh):
        """构造"""
        raise NotImplementedError

    def lift(self, image):
        """提亮"""
        raise NotImplementedError

    def hue_delta(self, image):
        """色相偏移"""
        raise NotImplementedError
