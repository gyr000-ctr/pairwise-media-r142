# imgsmudge

## 题面（可直接粘贴）

涂抹工具（笔刷位移场 + 累积 + 撤销栈）。约束：必须维护位移场并按笔刷路径累积涂抹，位移场累积必须与逐次施加一致（≤1e-9）；撤销必须精确回滚到上一状态（≤1e-9）；位移长度必须钳制到上限（可测）；空笔刷必须不改变图像（≤1e-12）；1 万像素 × 100 次涂抹不超过 900 ms；非法笔刷半径与非法位移可区分报错。 工作目录为仓库内的 imgsmudge/。 验收：cd imgsmudge && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgsmudge && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
