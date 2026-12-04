# imgdeflare

## 题面（可直接粘贴）

去光晕（阈值掩码 + 导向填充 + 增益补偿）。约束：必须先按亮度阈值生成掩码并用导向填充修复，修复后掩码外像素逐像素不变（≤1e-12）；修复区的梯度必须与邻域一致（≤1e-6）；光晕减弱量必须可测且单调随阈值提高；全掩码时必须输出边界均值（可测）；10 万像素不超过 900 ms；非法阈值与非法填充半径可区分报错。 工作目录为仓库内的 imgdeflare/。 验收：cd imgdeflare && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgdeflare && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
