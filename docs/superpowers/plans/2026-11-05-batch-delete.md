# 批量删除图片与标注 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让用户通过弹窗选择帧范围，一次把范围内的图片与对应 json 移入 `_delete_` 目录。

**Architecture:** 纯文件操作逻辑放在 `utils/batch_delete.py`（无 Qt 依赖，可直接单测）；弹窗 `widgets/batch_delete_dialog.py` 只负责取范围、取内容选项、预览与二次确认，执行时调用工具模块；`LabelWidget` 负责挂入口、跑删除、重建文件列表并定位到幸存文件。

**Tech Stack:** Python 3.11+、PyQt6、pytest（`QT_QPA_PLATFORM=offscreen`）

**Spec:** `docs/superpowers/specs/2026-11-05-batch-delete-design.md`

## Global Constraints

- 范围编号以**当前文件列表**为准，1-based，闭区间；列表内容 = `self.image_list`
- 标注目录规则：`output_dir` 非空则用它，否则与图片同目录
- 图片与 json 都移入 `_delete_`，同名目标已存在时追加 `_1`、`_2`……
- 图片移动失败 → 该图的 json **不删**，路径记入 `outcome.failed`
- `keep_prev` 开启时整体拒绝执行
- 不修改 `ShapeModifyDialog`（`widgets/shape_dialog.py`）
- 不手工编辑 `anylabeling/resources/translations/*.ts`
- 测试命令统一：`.venv-cu13/Scripts/python.exe -m pytest <path> -q`

## Review Focus

- **搜索过滤生效时范围错位**：用户在搜索框过滤后，帧号必须对应过滤结果而不是整个目录；否则会删掉未显示的文件。
- **`output_dir` 指向别的目录**：json 必须从 `output_dir` 移走，不能去图片旁边找；否则标注残留。
- **同名文件撞车**：两个不同子目录的 `a.png` 都进入 `_delete_` 时，后一个不能覆盖前一个。
- **文件被占用 / 只读**：图片移动失败时标注必须保留，避免"图还在、标注没了"。
- **删除后文件重新出现**：`_delete_` 若位于扫描根目录内（图片在子目录时即如此），重新扫描会把已删文件列回来。

---

### Task 1: 文件操作核心

**Files:**
- Create: `anylabeling/views/labeling/utils/batch_delete.py`
- Test: `tests/test_labeling/test_batch_delete.py`

**Interfaces:**
- Produces:
  - `DeleteOutcome` dataclass：`deleted_images: int`、`deleted_labels: int`、`failed: list[str]`
  - `label_path_for(image_path: str, output_dir: str | None) -> str`
  - `unique_target_path(directory: str, filename: str) -> str`
  - `delete_range(image_files: list[str], start_index: int, end_index: int, delete_images: bool, output_dir: str | None = None) -> DeleteOutcome`

- [ ] **Step 1: 写失败测试**

`tests/test_labeling/test_batch_delete.py`：

```python
import os
import os.path as osp

from anylabeling.views.labeling.utils.batch_delete import (
    DeleteOutcome,
    delete_range,
    label_path_for,
    unique_target_path,
)


def make_image(directory, name, with_label=True):
    image = directory / name
    image.write_bytes(b"png")
    if with_label:
        image.with_suffix(".json").write_text("{}", encoding="utf-8")
    return str(image)


def test_label_path_for_prefers_output_dir(tmp_path):
    image = str(tmp_path / "a.png")
    assert label_path_for(image, None) == str(tmp_path / "a.json")
    assert label_path_for(image, str(tmp_path / "labels")) == str(
        tmp_path / "labels" / "a.json"
    )


def test_unique_target_path_appends_suffix_on_collision(tmp_path):
    (tmp_path / "a.png").write_bytes(b"1")
    assert unique_target_path(str(tmp_path), "b.png") == str(tmp_path / "b.png")
    assert unique_target_path(str(tmp_path), "a.png") == str(
        tmp_path / "a_1.png"
    )
    (tmp_path / "a_1.png").write_bytes(b"1")
    assert unique_target_path(str(tmp_path), "a.png") == str(
        tmp_path / "a_2.png"
    )


def test_delete_range_moves_images_and_labels(tmp_path):
    images = [make_image(tmp_path, f"img{i}.png") for i in range(4)]
    outcome = delete_range(images, 2, 3, delete_images=True)
    assert outcome.deleted_images == 2
    assert outcome.deleted_labels == 2
    assert outcome.failed == []
    assert osp.exists(images[0]) and osp.exists(images[3])
    assert not osp.exists(images[1]) and not osp.exists(images[2])
    trash = tmp_path.parent / "_delete_"
    assert (trash / "img1.png").exists()
    assert (trash / "img1.json").exists()


def test_delete_range_labels_only_keeps_images(tmp_path):
    images = [make_image(tmp_path, "a.png"), make_image(tmp_path, "b.png")]
    outcome = delete_range(images, 1, 2, delete_images=False)
    assert outcome.deleted_images == 0
    assert outcome.deleted_labels == 2
    assert all(osp.exists(path) for path in images)


def test_delete_range_skips_missing_label(tmp_path):
    images = [make_image(tmp_path, "a.png", with_label=False)]
    outcome = delete_range(images, 1, 1, delete_images=False)
    assert outcome.deleted_labels == 0
    assert outcome.failed == []


def test_delete_range_uses_output_dir(tmp_path):
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    image_dir.mkdir()
    label_dir.mkdir()
    image = str(image_dir / "a.png")
    (image_dir / "a.png").write_bytes(b"1")
    (label_dir / "a.json").write_text("{}", encoding="utf-8")
    outcome = delete_range([image], 1, 1, False, output_dir=str(label_dir))
    assert outcome.deleted_labels == 1
    assert not (label_dir / "a.json").exists()
    assert (tmp_path / "_delete_" / "a.json").exists()


def test_delete_range_keeps_label_when_image_move_fails(tmp_path, monkeypatch):
    images = [make_image(tmp_path, "a.png")]

    def boom(*args, **kwargs):
        raise OSError("locked")

    monkeypatch.setattr(
        "anylabeling.views.labeling.utils.batch_delete.shutil.move", boom
    )
    outcome = delete_range(images, 1, 1, delete_images=True)
    assert outcome.deleted_images == 0
    assert outcome.deleted_labels == 0
    assert outcome.failed == [images[0]]
    assert osp.exists(str(tmp_path / "a.json"))


def test_delete_range_clamps_out_of_bounds(tmp_path):
    images = [make_image(tmp_path, "a.png")]
    outcome = delete_range(images, 1, 9, delete_images=False)
    assert isinstance(outcome, DeleteOutcome)
    assert outcome.deleted_labels == 1
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py -q`
Expected: FAIL，`ModuleNotFoundError: No module named ...batch_delete`

- [ ] **Step 3: 实现 `anylabeling/views/labeling/utils/batch_delete.py`**

模块顶部 `import os`、`import os.path as osp`、`import shutil`、`from dataclasses import dataclass, field`，以及 `from anylabeling.views.labeling.logger import logger`。

- `label_path_for`：`basename = osp.splitext(osp.basename(image_path))[0] + ".json"`；`output_dir` 非空返回 `osp.join(output_dir, basename)`，否则 `osp.splitext(image_path)[0] + ".json"`。
- `unique_target_path`：目标不存在直接返回 `osp.join`；否则拆出 stem/扩展名，从 1 递增尝试 `f"{stem}_{n}{ext}"`，返回第一个不存在的路径。
- `trash_dir_for(image_files)`（内部函数）：`osp.normpath(osp.join(osp.dirname(image_files[0]), "..", "_delete_"))`。
- `delete_range`：
  - 将 `start_index`/`end_index` 夹到 `[1, len(image_files)]`，`start > end` 时直接返回空 `DeleteOutcome`
  - 先 `os.makedirs(trash_dir, exist_ok=True)`（仅当范围内至少有一个待移动文件）
  - 逐张处理：`delete_images` 时先移动图片到 `unique_target_path(trash_dir, name)`，`OSError`/`shutil.Error` → `outcome.failed.append(image_path)` 并 `continue`
  - 再处理标注：路径存在则移动到 `unique_target_path`，成功后 `deleted_labels += 1`；异常记 `logger.error` 并计入 `failed`
  - 结束时 `logger.info` 输出三项计数

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py -q`
Expected: 8 passed

- [ ] **Step 5: 提交**

```bash
git add anylabeling/views/labeling/utils/batch_delete.py tests/test_labeling/test_batch_delete.py
git commit -m "feat(labeling): add batch delete file operations"
```

---

### Task 2: 扫描时排除 `_delete_`

**Files:**
- Modify: `anylabeling/views/labeling/utils/qt.py:36-59`
- Test: `tests/test_labeling/test_batch_delete.py`

**Interfaces:**
- Consumes: 无
- Produces: `scan_all_images(folder_path)` 行为变更——名为 `_delete_` 的目录不再被递归

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_labeling/test_batch_delete.py`：

```python
def test_scan_all_images_skips_delete_dir(tmp_path):
    from anylabeling.views.labeling.utils.qt import scan_all_images

    (tmp_path / "a.png").write_bytes(b"1")
    trash = tmp_path / "_delete_"
    trash.mkdir()
    (trash / "b.png").write_bytes(b"1")
    found = [osp.basename(path) for path in scan_all_images(str(tmp_path))]
    assert found == ["a.png"]
```

- [ ] **Step 2: 运行确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py::test_scan_all_images_skips_delete_dir -q`
Expected: FAIL，断言得到 `['a.png', 'b.png']`

- [ ] **Step 3: 修改 `scan_all_images`**

把 `for root, _, files in os.walk(folder_path):` 改为接收 `dirnames` 并就地裁剪：

```python
for root, dirnames, files in os.walk(folder_path):
    dirnames[:] = [name for name in dirnames if name != "_delete_"]
```

- [ ] **Step 4: 运行确认通过**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py -q`
Expected: 9 passed

- [ ] **Step 5: 提交**

```bash
git add anylabeling/views/labeling/utils/qt.py tests/test_labeling/test_batch_delete.py
git commit -m "fix(labeling): exclude _delete_ from image folder scan"
```

---

### Task 3: 批量删除弹窗

**Files:**
- Create: `anylabeling/views/labeling/widgets/batch_delete_dialog.py`
- Modify: `anylabeling/views/labeling/widgets/__init__.py:16`
- Test: `tests/test_labeling/test_batch_delete.py`

**Interfaces:**
- Consumes: Task 1 的 `delete_range`、`label_path_for`、`DeleteOutcome`
- Produces:
  - `BatchDeleteDialog(image_files: list[str], output_dir: str | None = None, start_index: int = 1, parent=None)`
  - 属性 `outcome: DeleteOutcome | None`（未执行时为 `None`）
  - 方法 `selected_range() -> tuple[int, int]`、`delete_images_selected() -> bool`

- [ ] **Step 1: 写失败测试**

追加：

```python
def _make_dialog(tmp_path, count=5):
    from anylabeling.views.labeling.widgets.batch_delete_dialog import (
        BatchDeleteDialog,
    )

    files = [str(tmp_path / f"img{i}.png") for i in range(count)]
    for path in files:
        open(path, "wb").close()
    return BatchDeleteDialog(files, start_index=2), files


def test_dialog_defaults_to_single_frame(tmp_path):
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, _ = _make_dialog(tmp_path)
    assert dialog.selected_range() == (2, 2)
    assert dialog.delete_images_selected() is False
    dialog.deleteLater()
    app.processEvents()


def test_dialog_to_follows_from_minimum(tmp_path):
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, _ = _make_dialog(tmp_path)
    dialog.from_input.setValue(4)
    assert dialog.to_input.minimum() == 4
    assert dialog.to_input.value() == 4
    dialog.deleteLater()
    app.processEvents()


def test_dialog_summary_counts_range(tmp_path):
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, files = _make_dialog(tmp_path)
    for path in files:
        with open(osp.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
            f.write("{}")
    dialog.to_input.setValue(5)
    text = dialog.summary_label.text()
    assert "4" in text
    dialog.deleteLater()
    app.processEvents()


def test_dialog_accept_runs_deletion(tmp_path, monkeypatch):
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, files = _make_dialog(tmp_path)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes,
    )
    dialog.delete_images_radio.setChecked(True)
    dialog.accept()
    assert dialog.outcome is not None
    assert dialog.outcome.deleted_images == 1
    assert not osp.exists(files[1])
    dialog.deleteLater()
    app.processEvents()


def test_dialog_accept_cancelled_keeps_files(tmp_path, monkeypatch):
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, files = _make_dialog(tmp_path)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.No,
    )
    dialog.accept()
    assert dialog.outcome is None
    assert osp.exists(files[1])
    dialog.deleteLater()
    app.processEvents()
```

- [ ] **Step 2: 运行确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py -q -k dialog`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现弹窗**

`anylabeling/views/labeling/widgets/batch_delete_dialog.py`，结构参照 `utils/batch.py` 的 `BatchRangeDialog`：

- `__init__(self, image_files, output_dir=None, start_index=1, parent=None)`：`setWindowTitle(self.tr("Batch Delete"))`、`setMinimumWidth(480)`、`setStyleSheet(get_dialog_style())`
- 字段：`self.image_files`、`self.output_dir`、`self.outcome = None`
- 范围区：`from_input` 范围 `1..len(image_files)`，初值 `start_index`；`to_input` 范围 `start_index..len(image_files)`，初值 `start_index`；`from_input.valueChanged` 连接 `to_input.setMinimum`
- 单选区：`self.delete_labels_radio = QRadioButton(self.tr("Delete annotations only"))`（默认选中）、`self.delete_images_radio = QRadioButton(self.tr("Delete images and annotations"))`，同组互斥
- `self.summary_label`：范围变化与单选切换时调用 `_update_summary()`
- `_update_summary()`：取 `selected_range()`，图片数 = `end - start + 1`；标注数 = 范围内 `osp.exists(label_path_for(...))` 的个数，范围超过 `_SUMMARY_SCAN_LIMIT = 2000` 时跳过标注统计并只显示图片数；文案用 `self.tr("%s images, %s annotation files will be moved to _delete_")`
- 底部按钮：Cancel（`get_cancel_btn_style`）、Execute（`get_ok_btn_style`，`setDefault(True)`），Execute 连 `self.accept`
- `selected_range()` 返回 `(from_input.value(), to_input.value())`；`delete_images_selected()` 返回 `delete_images_radio.isChecked()`
- `accept()`：先算好范围与选项，弹 `QMessageBox.question` 二次确认（标题 `Confirm Batch Delete`，正文含操作名与 `start to end`，默认按钮 `No`）；用户选 Yes 才调用 `delete_range(...)` 写入 `self.outcome`，再 `super().accept()`；否则直接 `return`

在 `widgets/__init__.py` 增加 `from .batch_delete_dialog import BatchDeleteDialog`，并加进 `__all__`（若该文件维护了 `__all__`）。

- [ ] **Step 4: 运行确认通过**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py -q`
Expected: 14 passed

- [ ] **Step 5: 提交**

```bash
git add anylabeling/views/labeling/widgets/batch_delete_dialog.py anylabeling/views/labeling/widgets/__init__.py tests/test_labeling/test_batch_delete.py
git commit -m "feat(labeling): add batch delete dialog"
```

---

### Task 4: 接入 LabelWidget

**Files:**
- Modify: `anylabeling/views/labeling/label_widget.py:748-762`（action 定义）
- Modify: `anylabeling/views/labeling/label_widget.py:1979-1980`（`self.actions`）
- Modify: `anylabeling/views/labeling/label_widget.py:2271-2273`（File 菜单）
- Modify: `anylabeling/views/labeling/label_widget.py:3558-3562`（`toggle_actions`）
- Modify: `anylabeling/views/labeling/label_widget.py:4640-4652`（右键菜单）
- Modify: `anylabeling/views/labeling/label_widget.py`（`delete_image_file` 之后新增两个方法）
- Test: `tests/test_labeling/test_batch_delete.py`

**Interfaces:**
- Consumes: Task 3 的 `BatchDeleteDialog`
- Produces: `LabelWidget.batch_delete()`、`LabelWidget._refresh_after_batch_delete()`、`self.actions.batch_delete`

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_labeling/test_batch_delete.py`（`window` fixture 照抄 `tests/test_labeling/test_check_status.py` 顶部的同名 fixture，含 `QT_QPA_PLATFORM=offscreen`、QSettings 重定向与 `MainWindow` 构造）：

```python
def test_batch_delete_refresh_keeps_position(window, tmp_path, monkeypatch):
    from PyQt6 import QtWidgets

    from anylabeling.views.labeling import label_widget as label_widget_module
    from anylabeling.views.labeling.utils.batch_delete import DeleteOutcome

    widget = window.labeling_widget.view
    directory = tmp_path / "images"
    directory.mkdir()
    files = []
    for index in range(4):
        path = directory / f"img{index}.png"
        path.write_bytes(b"1")
        files.append(str(path))
    widget.import_image_folder(str(directory))
    widget.filename = files[2]
    widget.load_file(files[2])

    class FakeDialog:
        def __init__(self, image_files, output_dir, start_index, parent):
            self.outcome = DeleteOutcome(
                deleted_images=2, deleted_labels=2, failed=[]
            )

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(label_widget_module, "BatchDeleteDialog", FakeDialog)
    monkeypatch.setattr(
        label_widget_module, "Popup", lambda *a, **k: _NullPopup()
    )
    osp_remove = osp.join(directory, "..", "_delete_")
    (directory / "img2.png").unlink()
    (directory / "img3.png").unlink()
    widget.batch_delete()

    assert [osp.basename(path) for path in widget.image_list] == [
        "img0.png",
        "img1.png",
    ]
    assert osp.basename(widget.filename) == "img1.png"


class _NullPopup:
    def show_popup(self, *args, **kwargs):
        pass


def test_batch_delete_scope_follows_file_list_filter(window, tmp_path, monkeypatch):
    from PyQt6 import QtWidgets

    from anylabeling.views.labeling import label_widget as label_widget_module
    from anylabeling.views.labeling.utils.batch_delete import DeleteOutcome

    widget = window.labeling_widget.view
    directory = tmp_path / "images"
    directory.mkdir()
    for name in ("cat_0.png", "dog_0.png", "cat_1.png"):
        (directory / name).write_bytes(b"1")
    widget.import_image_folder(str(directory))
    widget.file_search.setText("cat_")
    widget.file_search_changed()

    captured = {}

    class FakeDialog:
        def __init__(self, image_files, output_dir, start_index, parent):
            captured["files"] = list(image_files)
            captured["start_index"] = start_index
            self.outcome = DeleteOutcome(failed=[])

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(label_widget_module, "BatchDeleteDialog", FakeDialog)
    monkeypatch.setattr(
        label_widget_module, "Popup", lambda *a, **k: _NullPopup()
    )
    widget.batch_delete()

    assert [osp.basename(path) for path in captured["files"]] == [
        "cat_0.png",
        "cat_1.png",
    ]
    assert widget.file_list_widget.count() == 2
```

FakeDialog 直接删掉两个文件来模拟已执行，`outcome` 只用于断言提示分支。`_NullPopup` 避免真的弹窗。

- [ ] **Step 2: 运行确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py::test_batch_delete_refresh_keeps_position -q`
Expected: FAIL，`AttributeError: 'LabelWidget' object has no attribute 'batch_delete'`

- [ ] **Step 3: 接入**

1. import：在 `from .widgets import (` 的导入块中加入 `BatchDeleteDialog`。
2. action 定义（`delete_image_file` 之后）：

```python
batch_delete = action(
    self.tr("Batch Delete..."),
    self.batch_delete,
    None,
    "trash",
    self.tr("Delete images and annotations in a frame range"),
    enabled=False,
)
```

3. `self.actions = utils.Struct(...)` 中 `delete_image_file=` 之后加 `batch_delete=batch_delete,`
4. File 菜单 `utils.add_actions`：`delete_image_file,` 后插入 `batch_delete,`
5. `toggle_actions`：现有 `shape_manager` 判断之后追加

```python
self.actions.batch_delete.setEnabled(
    value and self.file_list_widget.count() > 0
)
```

6. `pop_file_list_menu`：在 `exec` 之前加 `menu.addSeparator()`，并 `batch_delete_action = menu.addAction(utils.new_icon("trash", "svg"), self.tr("Batch Delete..."))`；`exec` 后加分支

```python
elif action == batch_delete_action:
    self.batch_delete()
```

7. 新增方法（放在 `delete_image_file` 之后）：

```python
def batch_delete(self):
    if not self.image_list:
        return
    if self._config.get("keep_prev", False):
        QtWidgets.QMessageBox.warning(...)
        return
    if not self.may_continue():
        return
    start_index = self.fn_to_index.get(str(self.filename), 0) + 1
    dialog = BatchDeleteDialog(
        self.image_list, self.output_dir, start_index, self
    )
    if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return
    outcome = dialog.outcome
    if outcome is None or (not outcome.deleted_images and not outcome.deleted_labels):
        return
    self.dirty = False
    self._refresh_after_batch_delete()
    Popup(
        self.tr("Deleted %s images and %s annotation files")
        % (outcome.deleted_images, outcome.deleted_labels),
        parent=self,
        icon=new_icon_path("copy-green", "svg"),
    ).show_popup(self, position="center")

def _refresh_after_batch_delete(self):
    current = self.filename
    row = self.file_list_widget.currentRow()
    dirpath = self.last_open_dir
    if not dirpath and current:
        dirpath = osp.dirname(current)
    self.reset_state()
    self.dirty = False
    if dirpath:
        self.import_image_folder(
            dirpath, pattern=self.file_search.text(), load=False
        )
    count = self.file_list_widget.count()
    if count == 0:
        return
    if current and str(current) in self.fn_to_index:
        target = current
    else:
        target = self.file_list_widget.item(
            min(max(row, 0), count - 1)
        ).text()
    self.filename = target
    if target:
        self.load_file(target)
```

`keep_prev` 拒绝文案沿用 `delete_image_file` 的写法：`self.tr("Please disable 'Keep Previous Annotation' before deleting image files.")`。

- [ ] **Step 4: 运行确认通过**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling/test_batch_delete.py -q`
Expected: 16 passed

- [ ] **Step 5: 提交**

```bash
git add anylabeling/views/labeling/label_widget.py tests/test_labeling/test_batch_delete.py
git commit -m "feat(labeling): wire batch delete into file menu and file list"
```

---

### Task 5: 快捷键可配置

**Files:**
- Modify: `anylabeling/configs/xanylabeling_config.yaml:154-156`
- Modify: `anylabeling/views/labeling/settings/schema.py:1437-1441`
- Modify: `anylabeling/views/labeling/settings/runtime_applier.py:72-73`
- Test: `tests/test_settings/test_schema.py`

**Interfaces:**
- Consumes: Task 4 的 `self.actions.batch_delete`
- Produces: 设置项 `shortcuts.batch_delete`

- [ ] **Step 1: 更新计数断言并新增失败测试**

`tests/test_settings/test_schema.py` 硬编码了两个字段数，新增快捷键会让它们先失败，必须同步：

- `test_field_count`（:27）：`140` → `141`
- `test_shortcut_and_non_shortcut_count`（:33）：`82` → `83`
- `test_fields_for_primary`（:113）：`82` → `83`

并在该类中追加：

```python
def test_batch_delete_shortcut_is_configurable(self):
    keys = {field.key for field in SETTING_FIELDS}
    self.assertIn("shortcuts.batch_delete", keys)
```

- [ ] **Step 2: 运行确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_settings/test_schema.py -q -k batch_delete`
Expected: FAIL，`shortcuts.batch_delete` 不在字段中

- [ ] **Step 3: 三处接线**

1. `xanylabeling_config.yaml` 的 `delete_image_file: Ctrl+Shift+Delete` 之后加一行 `batch_delete: null`
2. `settings/schema.py` 的 `_shortcut_category_map()["File"]` 中 `"delete_image_file",` 后加 `"batch_delete",`
3. `runtime_applier.py` 的 `build_shortcut_action_map` 中 `delete_image_file` 条目后加

```python
"shortcuts.batch_delete": self._widget.actions.batch_delete,
```

- [ ] **Step 4: 运行确认通过**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_settings -q`
Expected: 全部 passed

- [ ] **Step 5: 提交**

```bash
git add anylabeling/configs/xanylabeling_config.yaml anylabeling/views/labeling/settings/schema.py anylabeling/views/labeling/settings/runtime_applier.py tests/test_settings/test_schema.py
git commit -m "feat(settings): expose batch delete shortcut"
```

---

### Task 6: 回归与整体验证

**Files:**
- Test: 全量

- [ ] **Step 1: 跑 labeling 测试目录**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_labeling -q`
Expected: 全部 passed（若出现与本功能无关的既有失败，记录并跳过，不修改）

- [ ] **Step 2: 跑全量测试**

Run: `.venv-cu13/Scripts/python.exe -m pytest -q`
Expected: 无新增失败

- [ ] **Step 3: 手工冒烟**

启动 `python -m anylabeling`，打开一个含 10 张图的目录：

1. File → Batch Delete...，确认默认范围是当前帧、默认"仅删除标注"、摘要数字正确
2. 输入 2 到 4，切到"图片与标注"，执行，确认 3 张图与 3 个 json 进入上级 `_delete_`
3. 确认文件列表剩 7 项，当前图是原第 5 张（`img4.png`），视图未跳回第一张
4. 在搜索框输入过滤词后再执行一次，确认只删到过滤结果里的文件
5. 右键文件列表 → Batch Delete...，确认入口可用
6. 设置 → 快捷键，确认 `Batch Delete` 条目可绑定

- [ ] **Step 4: 提交（若有手工修复）**

```bash
git add -A
git commit -m "fix(labeling): address batch delete smoke test findings"
```
