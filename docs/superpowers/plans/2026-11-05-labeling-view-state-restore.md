# 标注视图状态恢复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 启动时自动回到上次的工作现场：恢复标签过滤、自动打开上次目录并选中上次那张图、默认展开 AI 标注栏。

**Architecture:** 全部改动落在 `anylabeling/views/labeling/label_widget.py`（方案 A，无新模块）。过滤值通过 QSettings key `label_filter` 持久化，恢复靠一次性暂存字段 `self._restored_label_filter` 延迟到 `update_combo_box()` 执行；目录/图片恢复复用既有 `import_image_folder(load=False)` + `setCurrentRow` 流程；AI 栏展开只需删除一处 `hide()` 并同步按钮状态。

**Tech Stack:** PyQt6（QSettings / QComboBox / QSignalBlocker）、pytest + offscreen QPA。

**Spec:** `docs/superpowers/specs/2026-11-05-labeling-view-state-restore-design.md`

## Global Constraints

- 状态只写入既有 `QSettings("anylabeling", "anylabeling")`，新增 key 仅 `label_filter`，复用 `last_open_dir` / `filename`。
- 所有读取做防御：类型不对、值为空、路径不存在 → 当作"无状态"，绝不抛异常阻塞启动。
- 命令行 `--filename` 优先于 QSettings 恢复。
- 标签过滤非空才写入（`""` = 全部标签 = 默认态，不存）。
- AI 栏每次启动强制展开，不记忆用户关闭状态。
- 不改 GID 过滤、不改 `state_store.py`。
- 测试统一用 `QT_QPA_PLATFORM=offscreen`，fixture 模式抄 `tests/test_labeling/test_image_switch.py`（QSettings 重定向到 `tmp_path/settings.ini`）。

## Review Focus

规格未明说、但最可能咬到用户的五类输入（每条已在对应任务中加上钉死它的测试）：

1. **恢复的过滤值在当前目录所有图片里都不存在**——用户上次的目录换了数据集。期望：过滤仍保持该值、列表为空，不崩溃、不死循环补值（Task 2 的 `test_restored_filter_kept_when_missing_from_all_images`）。
2. **`label_filter` 存的是非字符串**（手改注册表成数字/列表）。期望：静默当"无状态"（Task 2 的 `test_restored_filter_ignores_non_string`）。
3. **`last_open_dir` 指向已删除目录**。期望：空白启动，无异常（Task 3 的 `test_missing_last_dir_starts_blank`）。
4. **`filename` 与 `last_open_dir` 不匹配**（文件在别的目录）。期望：不选中、停在第一张（Task 3 的 `test_saved_filename_not_in_dir_falls_to_first`）。
5. **恢复的过滤值生效后，用户手动把过滤改回"全部标签"再切图**。期望：停留"全部标签"，不被暂存值再次拉回去（Task 2 的 `test_filter_reset_by_user_not_overridden`）。

---

### Task 1: 测试基建——`test_view_state.py` 与 fixture

**Files:**
- Create: `tests/test_labeling/test_view_state.py`

**Interfaces:**
- Consumes: `tests/test_labeling/test_image_switch.py` 的 `generate_images` 函数签名 `generate_images(directory, counts, size) -> dict[int, list[str]]`（不 import，直接复制定义，两文件各自独立）。
- Produces: `window` fixture（yield `MainWindow`，QSettings 指向 `tmp_path/settings.ini`）、`generate_images` 辅助、`view` 快捷取用——后续任务都在此文件追加测试。

- [ ] **Step 1: 写 fixture 与第一个探针测试**

```python
import copy
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling import config as app_config
from anylabeling.views.labeling.settings.schema import load_template_config
from anylabeling.views.mainwindow import MainWindow


def generate_images(directory, counts, size):
    """Copy of test_image_switch.generate_images: N polygons labeled
    object_0..object_{N-1}, group_id alternating 0/1, PNG + JSON pair."""
    # 与 tests/test_labeling/test_image_switch.py 中同名函数逐行一致


@pytest.fixture
def window(tmp_path, monkeypatch):
    # 与 test_image_switch.py 的 window fixture 逐行一致：
    # app 实例、_work_directory、config.yaml、QSettings 重定向
    # tmp_path/settings.ini IniFormat、MainWindow、show、processEvents、
    # yield、dirty=False、close、deleteLater、sendPostedEvents


def test_fixture_boots_with_blank_canvas(window):
    view = window.labeling_widget.view
    assert view.filename is None
    assert view.file_list_widget.count() == 0
```

- [ ] **Step 2: 运行测试确认通过**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/test_view_state.py -v`
Expected: 1 passed（基建可用）

- [ ] **Step 3: Commit**

```bash
git add tests/test_labeling/test_view_state.py
git commit -m "test: add view-state test scaffolding"
```

---

### Task 2: 标签过滤跨图片保留 + 跨重启恢复

**Files:**
- Modify: `anylabeling/views/labeling/label_widget.py:2965-3002`（`__init__` 恢复块）
- Modify: `anylabeling/views/labeling/label_widget.py:5960-5985`（`update_combo_box`）
- Modify: `anylabeling/views/labeling/label_widget.py:7184-7189`（`closeEvent` 写入）
- Test: `tests/test_labeling/test_view_state.py`

**Interfaces:**
- Consumes: 无（首个功能任务）。
- Produces: 实例属性 `self._restored_label_filter: str | None`（Task 3、4 不依赖它，但回归测试会摸到）；QSettings key `"label_filter"`（str）。

- [ ] **Step 1: 写失败测试（5 个，一次写全）**

```python
def test_filter_survives_image_switch(window, tmp_path):
    # generate_images 两张图：counts=[1, 1]，object_0 / object_1
    # import_image_folder; load 第一张; set_label_filter_value("object_1")
    # load 第二张（load_file(paths[1][0])）
    assert view.label_filter_combobox.text_box.currentText() == "object_1"
    assert [s.label for s in view.canvas.shapes if s.visible] == []


def test_filter_survives_folder_switch(window, tmp_path):
    # 两个目录各一张不同标签的图; import dir A, 过滤 B 的标签
    # import dir B → 过滤仍生效（新图有该标签时全部可见）
    # 顺序: dir_a/object_0.png, dir_b/object_0.png —— 过滤值用 dir_b 独有标签
    # generate_images 只产 object_0..N, 故 dir_a=[0], dir_b=[1] 时标签集相同。
    # 改为手动写第二份 JSON, label="target"（复制 generate_images 的 JSON 结构,
    # 仅 label 字段不同）, 保证两目录标签集不同。


def test_filter_written_on_close(window, tmp_path):
    # set_label_filter_value("object_1"); window.labeling_widget.view.dirty=False
    # window.close(); 读 tmp_path/settings.ini 的 QSettings
    assert settings.value("label_filter", "") == "object_1"


def test_restored_filter_kept_when_missing_from_all_images(window, tmp_path):
    # 预写 settings.ini: label_filter="ghost"（不存在于任何图）
    # import_image_folder + load 第一张
    assert view.label_filter_combobox.text_box.currentText() == "ghost"
    # 切第二张（也无 ghost）→ 仍保持
    assert view.label_filter_combobox.text_box.currentText() == "ghost"
    # 无死循环：update_combo_box 只补一次（_restored_label_filter 已清空）


def test_filter_reset_by_user_not_overridden(window, tmp_path):
    # 过滤 "object_1" 后 set_label_filter_value("")（用户手动回全部）
    # 切图 → 仍是 ""，全部可见
```

注：`test_restored_filter_ignores_non_string` 与 `test_restored_filter_applied_after_restart` 见 Step 4。

- [ ] **Step 2: 运行测试确认失败**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/test_view_state.py -v`
Expected: 4 FAIL（`test_filter_survives_image_switch` 等——切图后 currentText 变回 `""`）、1 FAIL（close 后无 `label_filter` key）

- [ ] **Step 3: 实现——`label_widget.py` 三处改动**

1. `__init__`（`:2994` `self.last_open_dir = ...` 之后）加：
   ```python
   restored_filter = self.settings.value("label_filter", "")
   self._restored_label_filter = (
       str(restored_filter) if restored_filter else None
   )
   ```
   非字符串输入由 `str()` 归一——手改成数字会变成 `"3"`，匹配不到标签即保持显示原值、列表空，不抛异常；`test_restored_filter_ignores_non_string` 在 Step 4 钉住"不崩溃"这层语义。

2. `closeEvent`（`:7189` `setValue("last_open_dir", ...)` 之后）加：
   ```python
   label_filter = self.label_filter_combobox.text_box.currentText()
   if label_filter:
       self.settings.setValue("label_filter", label_filter)
   ```

3. `update_combo_box`（`:5960-5985`）改写为：
   ```python
   current_label = self.label_filter_combobox.text_box.currentText()
   # ...收集 unique_labels_list（原逻辑不动）...
   restored = getattr(self, "_restored_label_filter", None)
   if restored is not None:
       if restored not in unique_labels_list:
           unique_labels_list.append(restored)
       current_label = restored
       self._restored_label_filter = None
   unique_labels_list.append("")
   unique_labels_list.sort()
   # ...blocker 设置（原逻辑不动）...
   self.label_filter_combobox.update_items(unique_labels_list)
   if current_label in unique_labels_list:
       self.set_label_filter_value(current_label, block_signal=block_signal)
   else:
       self.set_label_filter_value("", block_signal=block_signal)
   ```
   关键：恢复分支在 `update_items` 之前清空 `_restored_label_filter`（一次性），之后走"不在列表就退回全部"的原语义——用户手动重置后不会被暂存值拉回。补进列表保证 `set_label_filter_value` 的 `findText` 能命中（否则静默回落 `""`）。

- [ ] **Step 4: 补两个重启级测试（预写 settings.ini 的启动路径）**

```python
@pytest.fixture
def make_window_with_settings(tmp_path, monkeypatch):
    # 返回工厂: make_window_with_settings({"label_filter": "object_1"})
    # 在构造 MainWindow 前先往 tmp_path/settings.ini 写入给定键值对
    # 复用 window fixture 的全部 monkeypatch, 每次调用建一个新 window 并清理


def test_restored_filter_applied_after_restart(make_window_with_settings, tmp_path):
    # 预写 label_filter="object_1"; 图集 [0,1] 两标签
    # import_image_folder + load 第一张(object_0 的图)
    assert view.label_filter_combobox.text_box.currentText() == "object_1"


def test_restored_filter_ignores_non_string(make_window_with_settings, tmp_path):
    # settings.setValue("label_filter", 3.5)（Qt 存为字符串, 手改注册表可成数字）
    # 构造不抛异常即通过; currentText() 要么 "3.5" 要么 ""
    assert view.label_filter_combobox.text_box.currentText() in ("3.5", "")
```

- [ ] **Step 5: 运行全部测试确认通过**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/test_view_state.py tests/test_labeling/test_image_switch.py -v`
Expected: 全部 PASS（含 `test_image_switch` 回归——其显式 `set_label_filter_value("")` 仍有效）

- [ ] **Step 6: Commit**

```bash
git add anylabeling/views/labeling/label_widget.py tests/test_labeling/test_view_state.py
git commit -m "feat(labeling): persist label filter across images and restarts"
```

---

### Task 3: 启动恢复上次目录与图片

**Files:**
- Modify: `anylabeling/views/labeling/label_widget.py:2992-3002`（`__init__` 恢复块）
- Test: `tests/test_labeling/test_view_state.py`

**Interfaces:**
- Consumes: `make_window_with_settings` fixture（Task 2 Step 4 产出）。
- Produces: 无对外接口——行为全部体现在 `__init__` 内联逻辑。

- [ ] **Step 1: 写失败测试（4 个）**

```python
def test_startup_restores_dir_and_file(make_window_with_settings, tmp_path):
    # 图集 [0,1]; 预写 last_open_dir=str(images), filename=paths[1][0]
    # 构造 window（不走 import_image_folder, 走启动恢复）
    assert view.filename == paths[1][0]
    assert view.file_list_widget.count() == 2


def test_saved_filename_not_in_dir_falls_to_first(make_window_with_settings, tmp_path):
    # 预写 last_open_dir=str(images), filename=str(tmp_path/"gone.png")
    # 构造后: file_list 有内容, filename != "gone.png"（停在第一张）, 无弹窗异常


def test_missing_last_dir_starts_blank(make_window_with_settings, tmp_path):
    # 预写 last_open_dir=str(tmp_path/"nope"), filename=""
    # 构造后: file_list_widget.count() == 0, filename is None


def test_cli_filename_takes_priority(window, tmp_path):
    # 既有 window fixture（filename=None）+ 已有图集
    # 直接构造第二个 MainWindow(config=..., filename=paths[0][0])
    # 该实例 view.filename == paths[0][0]，且不读取 settings 的 last_open_dir
    # （QSettings 同一 ini; 若误读恢复逻辑, filename 会被替换成 settings 值）
```

- [ ] **Step 2: 运行测试确认失败**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/test_view_state.py -v`
Expected: 前 3 个 FAIL（启动不加载任何东西——`file_list_widget.count() == 0` / `filename is None`）

- [ ] **Step 3: 实现——`__init__` 恢复块改写**

在 `:3001` 的 `if self.filename is not None:` 之前插入（`self.last_open_dir` 已于 `:2994` 赋值）：

```python
if (
    self.filename is None
    and self.last_open_dir
    and osp.isdir(self.last_open_dir)
):
    self.import_image_folder(self.last_open_dir, load=False)
    saved_filename = self.settings.value("filename", "")
    if saved_filename and str(saved_filename) in self.fn_to_index:
        self.filename = str(saved_filename)
        self.file_list_widget.setCurrentRow(
            self.fn_to_index[self.filename]
        )
    else:
        self.filename = self.file_list_widget.item(0).text()
        self.queue_event(
            functools.partial(self.load_file, self.filename)
        )
```

要点：
- `import_image_folder(load=False)` 内部 `open_next_image(load=load)`（`:7842`）在 `load=False` 时只把 `self.filename` 设为第一张、不加载——正好是"填列表"的既有语义，选中交给下面的 `setCurrentRow`。
- `setCurrentRow` 触发 `itemSelectionChanged → file_selection_changed → load_file`（`:427` 连接，`:5040` 处理），与用户点击完全同路。
- `saved_filename` 不在目录里 → 停第一张，用 `queue_event` 延后加载，不与初始化竞争。
- `--filename` 传入时 `self.filename is not None`，整块跳过，命令行优先。
- `may_continue()` 在 `__init__` 阶段 `dirty=False` 恒直通，无弹窗风险。
- 尾随调用 `self.update_file_menu()`：本行不必加——`:2997` 的 `update_file_menu()` 在恢复块**之前**已执行过，而菜单在 `menu.aboutToShow` 时动态重建（查 `update_file_menu` 的连接处确认；若为静态构建则把 `update_file_menu()` 挪到恢复块之后一次调用）。实现时以 grep `aboutToShow` 的结果二选一，并在 commit message 里注明选了哪种。

- [ ] **Step 4: 运行全部测试确认通过**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/test_view_state.py tests/test_labeling/test_image_switch.py -v`
Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
git add anylabeling/views/labeling/label_widget.py tests/test_labeling/test_view_state.py
git commit -m "feat(labeling): reopen last image directory and file on startup"
```

---

### Task 4: AI 标注栏默认展开

**Files:**
- Modify: `anylabeling/views/labeling/label_widget.py:2571`（删除 hide 行）
- Modify: `anylabeling/views/labeling/label_widget.py:1966` 之后（actions Struct 建成后）
- Test: `tests/test_labeling/test_view_state.py`

**Interfaces:**
- Consumes: 无。
- Produces: 无。

- [ ] **Step 1: 写失败测试**

```python
def test_ai_panel_visible_by_default(window):
    view = window.labeling_widget.view
    assert view.auto_labeling_widget.isVisible() is False  # 先跑一次确认现状失败方式


def test_ai_panel_shown_and_run_all_enabled(make_window_with_settings, tmp_path):
    # 实现后改为:
    assert view.auto_labeling_widget.isVisible() is True
    assert view.actions.run_all_images.isEnabled() is True
```

写法说明：Step 1 先写目标断言（`is True` + `isEnabled() is True`），跑一次确认 FAIL（当前 hide() 导致 `isVisible() is False`）。上例第一个函数是"现状探针"，最终保留的是第二个函数的目标断言。

- [ ] **Step 2: 运行测试确认失败**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/test_view_state.py -v`
Expected: FAIL（`isVisible() is False`；`run_all_images.isEnabled() is False`——action 定义 `enabled=False`）

- [ ] **Step 3: 实现——两处改动**

1. 删除 `:2571`：`self.auto_labeling_widget.hide()  # Hide by default`
2. 在 `self.actions = utils.Struct(...)` 块结束（约 `:1990`，找到该调用的右括号行）之后加：
   ```python
   # AI panel is shown by default; keep its dependent action in sync.
   self.actions.run_all_images.setEnabled(True)
   ```
   （`run_all_images` 的 `enabled=False` 初始值定义于 `:737`；`toggle_auto_labeling_widget():7847` 后续切换会自行同步。）

- [ ] **Step 4: 运行全部测试确认通过**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/ tests/test_labeling/test_view_state.py -v`
Expected: 全部 PASS（注意 `test_image_switch` 等不含对 AI 栏隐藏态的断言；若有其他测试断言其隐藏，按本规格修正该断言并在 commit message 注明）

- [ ] **Step 5: Commit**

```bash
git add anylabeling/views/labeling/label_widget.py tests/test_labeling/test_view_state.py
git commit -m "feat(labeling): show auto-labeling panel on startup"
```

---

### Task 5: 全量回归 + 手动冒烟

**Files:**
- 无新改动（只验证）

- [ ] **Step 1: 跑完整 labeling 测试集**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_labeling/ -v`
Expected: 全部 PASS

- [ ] **Step 2: 跑全仓库无关模块冒烟（auto_labeling state_store 等）**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_auto_labeling/test_state_store.py -v`
Expected: 全部 PASS（确认未误伤 `state_store.py` 路径）

- [ ] **Step 3: 手动冒烟（源码运行）**

```bash
# .venv-cu13 源码启动: 打开某目录→设过滤→关窗; 重启验证三项
D:/Project/2026/X-AnyLabeling/.venv-cu13/Scripts/xanylabeling.exe
```

人工核对清单：
1. 启动 → 自动进入上次目录、选中上次图片
2. 标签过滤保持上次值（含"该图无此标签时列表为空"）
3. AI 标注栏展开，Auto Run 按钮可用
4. `--filename` 传参启动 → 加载指定文件而非 settings 记录

- [ ] **Step 4: Commit（如有修正）**

```bash
git add -A
git commit -m "fix: address regressions from view-state restore"
```

---

## Self-Review

1. **Spec 覆盖**：三个组件各有 Task 2/3/4；防御性回落在 Task 2 Step 4 与 Task 3 Step 1 的 4 个测试里；命令行优先在 Task 3 Step 1；`run_all_images` 同步在 Task 4。规格"留给实现者的决定"三条全部落进任务步骤（排序位置→Task 2 Step 3 的代码块；`update_file_menu`→Task 3 Step 3 的二选一说明；新建测试文件→Task 1）。
2. **步骤扫描**：无 TBD；代码块只在签名+测试不足以决定行为处出现（`update_combo_box` 的恢复分支、`__init__` 恢复块——两者都是时序敏感的核心算法）。
3. **类型一致性**：`_restored_label_filter: str | None` 在 Task 2 定义、Task 2 Step 4 与 Task 3 测试通过 `make_window_with_settings` 间接消费；QSettings key `"label_filter"` 全文一致。
4. **Review Focus**：5 条各有一一对应的测试（见各条括号）。
5. **比例**：计划与规格约 2:1，代码块集中在两处时序敏感逻辑，无整段实现抄写。
