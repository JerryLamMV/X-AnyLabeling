# 图片目标存在三态标注 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 每张图片在 JSON 顶层持久化人工选择的 `target_presence` 三态状态；未确认时禁止手工绘制及自动标注，但不限制查看、编辑、保存、切图或关闭。

**Architecture:** 在 schema 集中定义和规范化字段，LabelFile 负责兼容读写，画布浮层面板提供独立三态单选行，LabelingWidget 同步状态并集中守卫绘制/AI 入口。批量自动标注先校验范围内全部图片；本功能不自动推断状态，也不改变质检字段。

**Tech Stack:** Python、PyQt6、JSON、pytest + offscreen QPA；测试使用 `.venv-cu13/Scripts/python.exe -m pytest`。

**Spec:** `docs/superpowers/specs/2026-11-07-target-presence-design.md`

## Global Constraints

- 字段名固定为 `target_presence`，仅允许 `"unconfirmed"`、`"confirmed"`、`"absent"`；缺失、非字符串或未知值均按 `unconfirmed`。
- `"confirmed"` 是“有目标”，`"absent"` 是“无目标／因遮挡无法标出”；不从 `shapes` 推断，也不自动改写人工结果。
- 新图、旧图及无 JSON 图片默认未确认。选择状态立即保存，普通保存保留状态，切图恢复状态。
- 只有未确认时禁用绘制与自动标注；无目标可以继续绘制。查看、缩放、切图、保存、关闭、已有标注编辑均不额外限制。
- 现有 `checked` 字段、文件列表质检图标、点云及视频分类语义保持不变。
- 所有新增 UI 文案使用 `self.tr()`；简体中文文案补充到 `anylabeling/resources/translations/zh_CN.ts`，并通过现有脚本编译 `.qm`。
- 每个任务测试失败须先修复本任务；未经用户明确要求不提交 git commit，任务内 Commit 步骤保留供获授权后使用。

## Review Focus

1. **旧文件、无 JSON、损坏或非法字段：** 不得被误当作人工确认，也不得导致图片打不开；Task 1 覆盖规范化，Task 3 覆盖加载。
2. **无目标空 shapes：** 人工选择 `absent` 后可保存空数组，之后仍可继续绘制；Task 2、3 覆盖往返和控件恢复。
3. **数字快捷键、快捷键切模式及直接信号调用：** 不能只禁用工具栏而绕过限制；Task 4 在动作层和 `toggle_draw_mode(edit=False)` 双重验证。
4. **已激活自动标注、自动网格、文本预测或标记回调：** 未确认时不能启动预测；Task 4 对 `run_prediction()` 与 `run_vl_prediction()` 使用 mock 验证零调用。
5. **批量范围内的非当前图、输出目录及缺失 JSON：** 不得绕过确认；Task 5 在弹批处理窗口前检查全部范围，损坏 JSON 报错而不是自动确认。
6. **状态选择保存失败：** 不显示虚假成功；Task 3 断言保留用户选择并显示错误，但不产生新的切图/关闭限制。

---

### Task 1: 定义三态 schema 及 JSON 读写兼容

**Files:**
- Modify: `anylabeling/views/labeling/schema.py`
- Modify: `anylabeling/views/labeling/label_file.py:122-146,148-196`
- Test: `tests/test_labeling/test_label_file_save.py`
- Test: `tests/test_labeling/test_label_file_load.py`

**Interfaces:**
- Produces: `TARGET_PRESENCE_FIELD = "target_presence"`；`TARGET_PRESENCE_UNCONFIRMED = "unconfirmed"`、`TARGET_PRESENCE_CONFIRMED = "confirmed"`、`TARGET_PRESENCE_ABSENT = "absent"`；`normalize_target_presence(value: object) -> str`（合法值原样返回，其余返回未确认）。
- `create_xlabel_template(..., target_presence: str = TARGET_PRESENCE_UNCONFIRMED)` 在顶层保存规范化后的值；现有位置参数不受影响。
- `LabelFile.load()` 将字段写入 `other_data`；`LabelFile.save()` 使用 `other_data` 中规范化后的值，不能被额外字段循环覆盖成非法值。

- [ ] **Step 1: 写失败的 schema 与保存测试**

在 `test_label_file_save.py` 增加参数化测试：三个合法值保存后原样存在；`None`、`True`、`"invalid"` 及缺省均保存为 `"unconfirmed"`。另一个测试断言 `other_data={"target_presence": "confirmed"}` 保存为 `confirmed`，不改变 `checked` 或 `shapes`。

```python
assert json.load(stream)["target_presence"] == expected
```

- [ ] **Step 2: 写失败的旧文件加载测试**

使用临时 PNG 和 JSON 参数化加载：字段缺失、非法值时 `loaded.other_data["target_presence"] == "unconfirmed"`；合法三态读回原值。不得为测试省略真实图片加载。

- [ ] **Step 3: 运行并确认新测试失败**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_label_file_save.py tests/test_labeling/test_label_file_load.py -q`
Expected: 新测试因缺少字段/常量失败，既有测试不应因实现而失败。

- [ ] **Step 4: 实现 schema 与 LabelFile 读写**

在 schema 定义常量和规范化函数；将 `target_presence` 加入基础字段，模板位于 `checked` 后、`shapes` 前。加载时通过规范化函数写入 `other_data`；保存时从 `other_data` 取规范化值，在额外字段循环中像 `checked` 一样跳过该键，避免覆盖。不要把 `imageData` 写回。

- [ ] **Step 5: 运行回归并提交（仅用户授权后）**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_label_file_save.py tests/test_labeling/test_label_file_load.py tests/test_labeling/test_image_tags.py -q`
Expected: PASS。

```bash
git add anylabeling/views/labeling/schema.py anylabeling/views/labeling/label_file.py tests/test_labeling/test_label_file_save.py tests/test_labeling/test_label_file_load.py
git commit -m "feat(labeling): persist manual target presence"
```

---

### Task 2: 在画布浮层面板添加三态选择控件

**Files:**
- Modify: `anylabeling/views/labeling/widgets/canvas_adjustment.py:143-152,329-354`
- Modify: `anylabeling/resources/translations/zh_CN.ts`
- Modify: `anylabeling/resources/translations/zh_CN.qm`（由现有脚本生成）
- Test: `tests/test_widgets/test_canvas_adjustment.py`

**Interfaces:**
- Consumes: Task 1 的三个状态常量。
- Produces: `target_presence_changed = QtCore.pyqtSignal(str)`、`target_presence_buttons: dict[str, QRadioButton]`、`set_target_presence(status: str) -> None`。后两者不触发选择信号。

- [ ] **Step 1: 写失败的控件测试**

断言初始选中 `unconfirmed`；点击 `confirmed` 发出一次 `"confirmed"`，再点击 `absent` 发出一次 `"absent"`；程序调用 `set_target_presence("confirmed")` 只同步单选按钮，不发信号。保留原有 `status_buttons` 和 `status_changed` 测试，确保质检控件没有复用/被替换。

- [ ] **Step 2: 运行测试并确认失败**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_widgets/test_canvas_adjustment.py -q`
Expected: 新测试因缺少控件接口失败。

- [ ] **Step 3: 添加单选行及翻译**

在现有“Status”行下方增加 `Target` 行，三个文案源字符串固定为 `Unconfirmed`、`Target present`、`No target`，对象名分别为 `target_unconfirmed`、`target_confirmed`、`target_absent`。每个按钮有 tooltip：`Select whether this image has a target before drawing or running auto-labeling.`；无目标 tooltip 另含 `Use this when a target cannot be annotated because of occlusion.`。使用一个 `QButtonGroup` 保证三态互斥，沿用现有样式，不改变质检单选组。

在 `zh_CN.ts` 对应 `CanvasAdjustmentWidget` context 添加：`Target`→`目标`，`Unconfirmed`→`未确认`，`Target present`→`有目标`，`No target`→`无目标`，以及两个 tooltip 中文说明。执行 `.venv-cu13/Scripts/python.exe scripts/compile_languages.py` 更新已跟踪的中文 `.qm`；若无编译工具，报告缺失，不手写二进制。

- [ ] **Step 4: 验证控件、翻译产物与既有回归**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_widgets/test_canvas_adjustment.py -q`
Expected: PASS；中文 `.ts` 和编译后的 `.qm` 均包含新增条目。

- [ ] **Step 5: 提交（仅用户授权后）**

```bash
git add anylabeling/views/labeling/widgets/canvas_adjustment.py anylabeling/resources/translations/zh_CN.ts anylabeling/resources/translations/zh_CN.qm tests/test_widgets/test_canvas_adjustment.py
git commit -m "feat(labeling): add target presence selector"
```

---

### Task 3: 主窗口状态持久化与无目标空标注

**Files:**
- Modify: `anylabeling/views/labeling/label_widget.py:123,3656-3680,4772-4781,6062-6096,6845-6955`
- Test: `tests/test_labeling/test_target_presence.py`

**Interfaces:**
- Consumes: Task 1 的字段常量/规范化函数，Task 2 的信号及 `set_target_presence()`。
- Produces: `_target_presence(self) -> str`（返回 `other_data` 的规范化值）；`set_target_presence(self, status: str) -> None`（保存用户选择并同步 UI）；`_sync_target_presence_state(self) -> None`（Task 4 扩展绘制/AI 状态）。
- `save_labels()` 必须将规范化状态合并进传给 `LabelFile.save()` 的 `other_data`，不能丢失现有 relations 数据。

- [ ] **Step 1: 创建 fixture 并写失败的持久化测试**

复用 `test_check_status.py` 的隔离 `window` fixture。覆盖：打开无 JSON 图片时未确认；点击 `absent` 立即保存空 `shapes` 和 `target_presence="absent"`；将 `filename` 清空并重新 `load_file()` 恢复 absent；改选 `confirmed` 并加一条已有 shape，保存后 `confirmed` 不变；旧 JSON 缺字段加载为未确认且未在打开时自动重写文件。

- [ ] **Step 2: 写失败路径测试**

mock `save_labels()` 返回 `False` 和 `error_message()`，调用 `set_target_presence("confirmed")`：确认内存和单选状态保留用户选择、调用一次错误提示、无静默回退成 `unconfirmed`。这不是额外的切图限制。

- [ ] **Step 3: 运行测试并确认失败**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_target_presence.py -q`
Expected: 因主窗口尚未同步字段失败。

- [ ] **Step 4: 实现加载、选择及保存**

初始化 `other_data` 时包含默认未确认；JSON 加载后规范化并显示。连接新信号到 `set_target_presence()`：先校验当前图片可用、规范化状态，再保存到 `get_label_file()`；成功才 `set_clean()`，失败沿用现有 `error_message("Error saving label data", ...)`。`reset_state()` 重置 UI 为未确认，所有程序更新不触发自动保存。普通保存显式传递状态。

- [ ] **Step 5: 验证回归并提交（仅用户授权后）**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_target_presence.py tests/test_labeling/test_check_status.py tests/test_labeling/test_relations.py tests/test_labeling/test_view_state.py -q`
Expected: PASS，尤其质检与 relations 保存不回归。

```bash
git add anylabeling/views/labeling/label_widget.py tests/test_labeling/test_target_presence.py
git commit -m "feat(labeling): restore target presence across images"
```

---

### Task 4: 未确认时统一关闭手工绘制及当前图自动标注

**Files:**
- Modify: `anylabeling/views/labeling/label_widget.py:4308-4387,5083-5096,6062-6096`
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py:1092-1151,1468-1477`
- Modify: `anylabeling/views/labeling/widgets/canvas.py:368-379,403-427,1659-1670`
- Test: `tests/test_labeling/test_target_presence.py`
- Test: `tests/test_labeling/test_label_widget_brush_mode.py`

**Interfaces:**
- Produces: 主窗口 `can_create_annotations() -> bool`（有图片且状态不是 unconfirmed）；`_target_presence_drawing_actions() -> tuple[QAction, ...]`（10 个绘制动作和 10 个数字快捷键）；`_sync_annotation_creation_state() -> None`。
- `Canvas.set_annotation_creation_enabled(enabled: bool) -> None`：False 时返回编辑模式、取消草稿/画笔/魔法棒，并拒绝创建鼠标事件；True 只解除门禁，不强制进入绘制。
- `AutoLabelingWidget.run_prediction()` 与 `run_vl_prediction()` 在未确认时直接返回；设置非 NONE 自动标注模式同样拒绝，NONE 始终可用于清理状态。

- [ ] **Step 1: 写手工入口失败测试**

打开新图，断言全部 10 个创建动作及 10 个数字快捷键 disabled，AI 面板 disabled。逐个调用 `toggle_draw_mode(edit=False, create_mode=...)`、`create_digit_mode()` 及画笔/魔法棒包装函数，断言 `canvas.editing()` 为 True、没有草稿、没有自动标注模式。切换为 absent 和 confirmed 时分别断言全部入口恢复；让 confirmed 图片进入 rectangle 创建状态，再切到另一张尚未人工选择的 confirmed 图片，新图也必须回到编辑状态，不能继承绘制状态。无目标下创建矩形应可进入 CREATE。

- [ ] **Step 2: 写自动预测失败测试**

保持 unconfirmed，mock `model_manager.predict_shapes_threading()` 和 `set_auto_labeling_marks()`，调用 `run_prediction()`、`run_vl_prediction()`、`on_segment_everything_clicked()` 和非 NONE 的 `set_auto_labeling_mode()`；断言预测/设置标记零调用，自动标注模式为 NONE。改选 confirmed 后设置最小可用输入，验证正常路径仍调用预测。不要实际加载 ONNX 模型。

- [ ] **Step 3: 运行失败测试**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_target_presence.py tests/test_labeling/test_label_widget_brush_mode.py -q`
Expected: 新测试因入口仍可触发而失败。

- [ ] **Step 4: 集中实现入口门禁**

主窗口集中保存所有创建动作和数字快捷键，并在 `load_file()` 成功加载后、状态选择后、reset 后调用同步。`toggle_draw_mode(edit=False)` 首先检查 `can_create_annotations()`，False 时退出创建、清除交互并直接返回；`set_clean()` 等旧方法不得把 disabled 动作重新启用。将未确认下的 AI 面板禁用，已确认时恢复并遵循现有显示状态，不触发模型加载。

Canvas 增加创建能力标记，绘制入口在检查手势前先拒绝创建事件，但保留编辑、平移和缩放；切回未确认时取消未完成的创建。AI widget 在模式设置、运行预测、文本预测入口检查主窗口的 `can_create_annotations()`，NONE 清理不被阻止；状态切换时取消未确认遗留的自动标注交互。

- [ ] **Step 5: 验证所有创建模式回归并提交（仅用户授权后）**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_target_presence.py tests/test_labeling/test_label_widget_brush_mode.py tests/test_canvas/test_drawing_mode_switch.py tests/test_auto_labeling/test_interaction_reset.py tests/test_widgets/test_canvas_adjustment.py -q`
Expected: PASS；确认未确认状态可通过返回编辑、切图等正常操作恢复，而非锁死窗口。

```bash
git add anylabeling/views/labeling/label_widget.py anylabeling/views/labeling/widgets/canvas.py anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py tests/test_labeling/test_target_presence.py
git commit -m "feat(labeling): gate annotation creation on target confirmation"
```

---

### Task 5: 批量自动标注的确认校验与最终验证

**Files:**
- Modify: `anylabeling/views/labeling/utils/batch.py:408-490,833-945`
- Modify: `anylabeling/resources/translations/zh_CN.ts` 及生成的 `zh_CN.qm`
- Test: `tests/test_labeling/test_target_presence.py`
- Test: `tests/test_auto_labeling/test_batch_range.py`

**Interfaces:**
- Consumes: Task 1 规范化函数、Task 4 的 `can_create_annotations()`。
- Produces: `find_unconfirmed_images(self, image_files: Sequence[str]) -> list[str]`（位于 batch utils，通过现有 mixin 调用），读取图片对应 output_dir JSON 的三态；无文件、缺字段或未知值均视为未确认。JSON 解析失败抛出 `ValueError`，由调用者提示错误并停止。

- [ ] **Step 1: 写批量门禁失败测试**

创建两张图片：当前图 confirmed，下一张无 JSON；mock `BatchRangeDialog` 返回包含两张图的接受结果，并 mock 批处理启动函数。`run_all_images()` 必须在启动函数之前显示“以下图片尚未确认目标状态，请先逐张选择有目标或无目标：…”并停止，不能启动模型或后台线程。再覆盖：范围内 invalid 字段、范围内 absent 可进入批处理启动、范围外未确认不阻止、output_dir 中字段优先于图片旁旧 JSON、损坏 JSON 报读取错误。测试不实际运行模型或后台线程。

- [ ] **Step 2: 运行并确认失败**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_target_presence.py tests/test_auto_labeling/test_batch_range.py -q`
Expected: 新测试因批量尚未校验字段失败。

- [ ] **Step 3: 实现批量校验与文案**

在 `run_all_images()` 的模型检查、`may_continue()` 及范围对话框之后，对实际选定的 `[from, to]` 图片切片应用质检过滤得到 `task_images`，再对 `task_images`（未启用过滤时为范围内的全部图片）调用 `find_unconfirmed_images()`。不得提前到弹窗之前校验范围外图片，也不使用 shapes 推断。将未确认文件名列入单个 `QMessageBox.warning`，不自动为它们生成 JSON；损坏 JSON 使用单独读取错误提示。增加中英文翻译并重新运行 `scripts/compile_languages.py`。批处理本身只处理已确认图片，不修改人工状态。

- [ ] **Step 4: 运行功能及完整相关回归**

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_target_presence.py tests/test_auto_labeling/test_batch_range.py tests/test_labeling/test_check_status.py tests/test_labeling/test_label_file_save.py tests/test_labeling/test_label_file_load.py tests/test_labeling/test_relations.py tests/test_labeling/test_view_state.py tests/test_widgets/test_canvas_adjustment.py -q`
Expected: PASS。

Run: `QT_QPA_PLATFORM=offscreen .venv-cu13/Scripts/python.exe -m pytest tests/test_labeling tests/test_widgets tests/test_canvas tests/test_auto_labeling/test_batch_range.py tests/test_auto_labeling/test_interaction_reset.py -q`
Expected: PASS；若出现失败，逐项报告输出，不声称完整验证通过。

- [ ] **Step 5: 人工 smoke test 并提交（仅用户授权后）**

启动应用，实际打开旧 JSON、新图片和 absent 空标注图片，切换三态、切换图片、触发手工绘制与自动标注，确认 UI 和 JSON 一致，并确认翻译显示中文。记录未执行的模型推理 smoke test 及原因，不伪称已测试模型。

```bash
git add anylabeling/views/labeling/utils/batch.py anylabeling/resources/translations/zh_CN.ts anylabeling/resources/translations/zh_CN.qm tests/test_labeling/test_target_presence.py
git commit -m "feat(labeling): require target confirmation for auto labeling"
```
