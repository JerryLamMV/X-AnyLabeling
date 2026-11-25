# 移除目标状态操作限制

## Context

解除 `target_presence` 对手动标注、单张 AI 和批量 AI 的限制，保留“有目标 / 无目标 / 未确认”的选择及 JSON 持久化。损坏 JSON 的安全检查保留，只有目标状态本身不再拦截操作。

## Global Constraints

- 不提交代码。
- 不处理未跟踪的 `environment.yml` 或 `.zcode/`。
- 原生执行，不为每项任务分派实现者。
- 先写失败测试，再修改实现。

## Task 1: 手动标注与单张 AI

先修改 `tests/test_labeling/test_target_presence.py` 和 `tests/test_labeling/test_view_state.py`，定义未确认、有目标和无目标均可创建标注、重复、粘贴及运行 AI，切换状态不取消交互；Auto Run 只依赖有效图片和 AI 面板可见。

随后修改 `label_widget.py`、`canvas.py` 和 `auto_labeling/auto_labeling.py`，删除目标状态权限传播及拦截。`can_create_annotations()` 只检查有效图片；重复仍要求选择，粘贴仍要求内容，Auto Run 仍要求图片和可见面板。

## Task 2: 批量自动标注

先修改 `tests/test_auto_labeling/test_batch_range.py`：未确认或缺少 JSON 的图片进入批量推理；已有但损坏的 JSON 仍提前报错并停止；新建 JSON 默认 `unconfirmed`，已有状态保留。

随后修改 `utils/batch.py`，将预检改为只校验已有 JSON 可解析且为对象。新建结果复用 `create_xlabel_template()`；已有 JSON 的三态不被覆盖。

## Task 3: 提示与翻译

更新 `canvas_adjustment.py` 和 `zh_CN.ts`，目标状态提示不再表示必须先确认。验证翻译编译器后运行 `scripts/compile_languages.py`，检查生成资源。

## Verification

使用可用的项目 Python，设置 `QT_QPA_PLATFORM=offscreen`，运行目标状态、批量范围、视图状态、标签读写、画布调整、绘制模式及 AI 交互测试，再运行相关目录回归。若环境缺失，报告未执行的验证，不声称通过。
