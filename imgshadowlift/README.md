# imgshadowlift

## 题面（可直接粘贴）

阴影提亮（对数域提亮 + 噪声抑制 + 色相保持）。约束：必须在对数域对暗部提亮并做噪声抑制，色相必须保持（Δh ≤1 度，可测）；提亮曲线必须单调且端点不动（≤1e-9）；噪声抑制强度提高时暗部方差单调下降（可测）；提亮量为 0 时恒等（≤1e-12）；10 万像素不超过 800 ms；非法提亮量与非法噪声阈值可区分报错。 工作目录为仓库内的 imgshadowlift/。 验收：cd imgshadowlift && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgshadowlift && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
