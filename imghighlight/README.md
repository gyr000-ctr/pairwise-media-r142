# imghighlight

## 题面（可直接粘贴）

高光重建（饱和检测 + 通道相关性 + 重建）。约束：必须按饱和度检测裁剪通道并用其他通道的相关性重建，重建后通道值必须在 [0,1] 且相关性与解析式 ≤1e-6；未饱和像素逐像素不变（≤1e-12）；重建比例必须单调随饱和度阈值提高；全饱和必须给出可辨识的重建值（可测）；10 万像素不超过 800 ms；非法阈值与非法通道数可区分报错。 工作目录为仓库内的 imghighlight/。 验收：cd imghighlight && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghighlight && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
