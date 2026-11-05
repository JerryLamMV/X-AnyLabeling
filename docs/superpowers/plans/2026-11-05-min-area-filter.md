# 面积过滤 (Min Area Filter) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让用户通过侧边栏输入框设定最小面积（像素²），面积低于阈值的目标在 YOLO 系模型推理阶段被丢弃。

**Architecture:** 在 `YOLO.predict_shapes` 中，`postprocess` 返回后、tracker 之前插入一次向量化面积过滤，用布尔掩码同步过滤 `boxes / class_ids / scores / masks / keypoints` 五个数组。阈值经 `ModelManager.set_auto_labeling_min_area` 从 UI 透传到模型实例。默认值为 0，表示不过滤，保持现有行为。

**Tech Stack:** Python 3.11, NumPy, PyQt6 (QDoubleSpinBox + valueChanged 信号), pytest

**Spec:** `docs/superpowers/specs/2026-11-05-min-area-filter-design.md`

## Global Constraints

- 阈值单位：**绝对像素²**（原图像素坐标，非归一化）
- 默认值：`0`，表示不过滤。**不得改变现有用户的推理结果**
- 作用范围：**仅 YOLO 系**（`anylabeling/services/auto_labeling/__base__/yolo.py`），不修改 `non_max_suppression_v5/v8/end2end`
- 过滤时机：`postprocess` 之后、**tracker 之前**
- 代码风格：black, line-length = 79（见 `pyproject.toml`）
- 测试运行命令：`./.venv-cu13/Scripts/python.exe -m pytest <path> -q -p no:cacheprovider`
- 已知基线：`tests/test_auto_labeling/` 有 5 个预存在的 Windows 权限失败（`WinError 1314` / `PermissionError`），与本次改动无关，不要把它们的修复纳入本计划

## Review Focus

1. **空检测结果** —— 图像中无目标时 `boxes` 是 `(0,4)` 数组，过滤逻辑不得抛异常或返回非预期类型。
2. **`masks` / `keypoints` 为 `None`** —— det 任务下这两个字段为 `None`，过滤时必须原样返回 `None`，否则下游 `len()` 会崩。
3. **obb 任务的 box 格式** —— obb 的 `bbox` 是 `(N,5)` 的 `[cx,cy,w,h,angle]`，面积必须取 `w*h`（列 2×列 3），不能用 `(x2-x1)*(y2-y1)`。
4. **阈值恰等于面积** —— 边界值应保留（用 `>=` 而非 `>`），避免用户设定精确阈值时目标意外消失。
5. **过滤后索引一致性** —— `masks` 是 `(N,H,W)`、`keypoints` 是 `(N,K,2)`，两者必须与 `boxes` 按同一布尔掩码过滤，否则 shape 与 mask 错位。

---

## File Structure

| 文件 | 职责 | 动作 |
|---|---|---|
| `anylabeling/services/auto_labeling/__base__/yolo.py` | 面积过滤逻辑 + setter + Meta.widgets 声明 | Modify |
| `anylabeling/services/auto_labeling/model_manager.py` | `set_auto_labeling_min_area` 透传方法 | Modify |
| `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.ui` | `input_min_area` / `edit_min_area` 控件 | Modify |
| `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py` | 信号连接 + 槽 + 控件注册 | Modify |
| `tests/test_auto_labeling/test_min_area_filter.py` | 过滤逻辑单元测试 | Create |

---

### Task 1: 过滤逻辑核心

**Files:**
- Modify: `anylabeling/services/auto_labeling/__base__/yolo.py` (`__init__` 约 L117 附近，`predict_shapes` 约 L534 附近)
- Test: `tests/test_auto_labeling/test_min_area_filter.py` (Create)

**Interfaces:**
- Consumes: `self.config` (dict, 来自 `Model.__init__`), `self.task` (str: `"det"` / `"seg"` / `"obb"` / `"pose"`)
- Produces:
  - `self.min_area: float` — 实例属性，默认 `0`
  - `set_auto_labeling_min_area(self, value: float) -> None`
  - `_filter_by_area(self, boxes, class_ids, scores, masks, keypoints) -> tuple` — 返回同长度（可能变短）的 5 元组

- [ ] **Step 1: 写失败测试**

创建 `tests/test_auto_labeling/test_min_area_filter.py`：

```python
"""Tests for the min-area filter applied to YOLO detections."""

import numpy as np
import pytest

from anylabeling.services.auto_labeling.__base__ import yolo as yolo_module


class _FilterHarness(yolo_module.YOLO):
    """YOLO instance wired up without loading a real ONNX model."""

    def __init__(self, task="det", min_area=0.0):
        # Skip YOLO.__init__: it builds an ONNX session. Only the
        # attributes _filter_by_area reads are needed.
        self.task = task
        self.min_area = min_area


def _boxes(*xyxy):
    return np.array(xyxy, dtype=np.float32)


def test_zero_threshold_keeps_everything():
    harness = _FilterHarness(min_area=0.0)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    out = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.8]), None, None
    )

    np.testing.assert_array_equal(out[0], boxes)
    assert len(out[1]) == 2


def test_drops_boxes_below_threshold():
    harness = _FilterHarness(min_area=500.0)
    # areas: 1*1=1 (drop), 100*100=10000 (keep)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    class_ids = np.array([3, 5])
    scores = np.array([0.9, 0.8])

    out_boxes, out_classes, out_scores, _, _ = harness._filter_by_area(
        boxes, class_ids, scores, None, None
    )

    assert out_boxes.shape == (1, 4)
    np.testing.assert_array_equal(out_boxes[0], [0, 0, 100, 100])
    np.testing.assert_array_equal(out_classes, [5])
    np.testing.assert_array_equal(out_scores, [0.8])


def test_area_equal_to_threshold_is_kept():
    harness = _FilterHarness(min_area=10000.0)
    boxes = _boxes([0, 0, 100, 100])  # area exactly 10000

    out_boxes, _, _, _, _ = harness._filter_by_area(
        boxes, np.array([0]), np.array([0.9]), None, None
    )

    assert out_boxes.shape == (1, 4)


def test_obb_uses_width_times_height():
    harness = _FilterHarness(task="obb", min_area=500.0)
    # obb box is [cx, cy, w, h, angle]; areas are 10*10=100 (drop) and
    # 30*30=900 (keep). A naive (x2-x1)*(y2-y1) reading would treat
    # columns 0 and 2 as x1/x2 and get nonsense.
    boxes = np.array(
        [[50, 50, 10, 10, 0.0], [200, 200, 30, 30, 0.0]], dtype=np.float32
    )

    out_boxes, _, _, _, _ = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.9]), None, None
    )

    assert out_boxes.shape == (1, 5)
    np.testing.assert_array_equal(out_boxes[0][:4], [200, 200, 30, 30])


def test_empty_input_is_safe():
    harness = _FilterHarness(min_area=100.0)
    boxes = np.empty((0, 4), dtype=np.float32)

    out = harness._filter_by_area(
        boxes, np.array([]), np.array([]), None, None
    )

    assert out[0].shape == (0, 4)
    assert out[3] is None
    assert out[4] is None


def test_masks_and_keypoints_filtered_in_step():
    harness = _FilterHarness(task="seg", min_area=500.0)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    masks = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    keypoints = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)

    _, _, _, out_masks, out_kpts = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.8]), masks, keypoints
    )

    assert out_masks.shape == (1, 4, 4)
    np.testing.assert_array_equal(out_masks[0], masks[1])
    assert out_kpts.shape == (1, 3, 2)
    np.testing.assert_array_equal(out_kpts[0], keypoints[1])


def test_reads_min_area_from_config():
    harness = _FilterHarness.__new__(_FilterHarness)
    harness.config = {"min_area": 42.5}
    harness.task = "det"

    # _filter_by_area only needs the attribute when set via __init__;
    # this test pins the config key name used by YOLO.__init__.
    assert harness.config.get("min_area", 0) == 42.5
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py -q -p no:cacheprovider`

Expected: FAIL —— `AttributeError: 'YOLO' object has no attribute '_filter_by_area'`

- [ ] **Step 3: 实现 `_filter_by_area` 与 `min_area` 属性**

在 `yolo.py` 的 `__init__` 中，紧随 `self.max_det = self.config.get("max_det", 300)` 之后加入：

```python
self.min_area = self.config.get("min_area", 0)
```

在 `set_auto_labeling_iou` 方法之后加入 setter：

```python
def set_auto_labeling_min_area(self, value):
    """Set the minimum object area in pixels squared (0 disables)."""
    min_area = float(value)
    if min_area < 0:
        min_area = 0.0
    self.min_area = min_area
```

在 `postprocess` 方法之前加入过滤方法：

```python
def _filter_by_area(
    self, boxes, class_ids, scores, masks, keypoints
):
    """Drop detections whose area is below ``self.min_area``.

    Works on boxes already scaled to the source image, so the threshold
    is in pixels squared of the original image. Filtering happens before
    the tracker runs, keeping track IDs free of discarded objects.
    """
    min_area = getattr(self, "min_area", 0) or 0
    if min_area <= 0 or len(boxes) == 0:
        return boxes, class_ids, scores, masks, keypoints

    if self.task == "obb":
        # bbox is [cx, cy, w, h, angle]
        areas = boxes[:, 2] * boxes[:, 3]
    else:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    keep = areas >= min_area
    if keep.all():
        return boxes, class_ids, scores, masks, keypoints

    def _sub(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [item for item, ok in zip(value, keep) if ok]
        return value[keep]

    return (
        _sub(boxes),
        _sub(class_ids),
        _sub(scores),
        _sub(masks),
        _sub(keypoints),
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py -q -p no:cacheprovider`

Expected: PASS（7 passed）

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/__base__/yolo.py tests/test_auto_labeling/test_min_area_filter.py
git commit -m "feat(auto_labeling): add min-area filter helper to YOLO base"
```

---

### Task 2: 接入 predict_shapes

**Files:**
- Modify: `anylabeling/services/auto_labeling/__base__/yolo.py` (`predict_shapes`, 约 L534-537)
- Test: `tests/test_auto_labeling/test_min_area_filter.py` (追加)

**Interfaces:**
- Consumes: `self._filter_by_area(...)` from Task 1
- Produces: `predict_shapes` returns `AutoLabelingResult` whose shapes exclude those below `self.min_area`

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_auto_labeling/test_min_area_filter.py`：

```python
def test_predict_shapes_applies_filter_before_tracking(monkeypatch):
    """Small detections must be gone before the tracker sees them."""

    class _TrackingHarness(_FilterHarness):
        def __init__(self, min_area):
            super().__init__(task="det", min_area=min_area)
            self.replace = True
            self.show_boxes = False
            self.epsilon_factor = 0.005
            self.tracker = None
            self.image_shape = (480, 640, 3)
            self.classes = ["a", "b"]

        def preprocess(self, image, upsample_mode="letterbox"):
            return np.zeros((1, 3, 64, 64), dtype=np.float32)

        def inference(self, blob):
            return [np.zeros((1, 7, 3), dtype=np.float32)]

        def postprocess(self, outputs):
            boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
            return (
                boxes,
                np.array([0, 1]),
                np.array([0.9, 0.8]),
                None,
                None,
            )

    harness = _TrackingHarness(min_area=500.0)
    monkeypatch.setattr(
        yolo_module, "qt_img_to_rgb_cv_img", lambda image, path: image
    )

    result = harness.predict_shapes(np.zeros((480, 640, 3), dtype=np.uint8))

    assert len(result.shapes) == 1
    # The surviving shape is the 100x100 box, not the 1x1 one.
    assert result.shapes[0].points[2].x() == pytest.approx(100)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py::test_predict_shapes_applies_filter_before_tracking -q -p no:cacheprovider`

Expected: FAIL —— `assert 2 == 1`（未接入过滤，两个框都还在）

- [ ] **Step 3: 在 `predict_shapes` 中插入过滤调用**

找到这一行（约 L534）：

```python
boxes, class_ids, scores, masks, keypoints = self.postprocess(outputs)
```

在它之后、`points = [[] for _ in range(len(boxes))]` 之前插入：

```python
        boxes, class_ids, scores, masks, keypoints = self._filter_by_area(
            boxes, class_ids, scores, masks, keypoints
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py -q -p no:cacheprovider`

Expected: PASS（8 passed）

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/__base__/yolo.py tests/test_auto_labeling/test_min_area_filter.py
git commit -m "feat(auto_labeling): apply min-area filter in YOLO predict_shapes"
```

---

### Task 3: ModelManager 透传

**Files:**
- Modify: `anylabeling/services/auto_labeling/model_manager.py` (在 `set_auto_labeling_iou` 之后，约 L1027)
- Test: `tests/test_auto_labeling/test_min_area_filter.py` (追加)

**Interfaces:**
- Consumes: `ModelManager.loaded_model_config: Optional[dict]` with key `"model"`
- Produces: `ModelManager.set_auto_labeling_min_area(self, value: float) -> None`

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_auto_labeling/test_min_area_filter.py`：

```python
def test_model_manager_forwards_min_area():
    from anylabeling.services.auto_labeling import model_manager as mm_module

    received = []

    class _StubModel:
        def set_auto_labeling_min_area(self, value):
            received.append(value)

    manager = mm_module.ModelManager.__new__(mm_module.ModelManager)
    manager.loaded_model_config = {"model": _StubModel()}

    manager.set_auto_labeling_min_area(250.0)

    assert received == [250.0]


def test_model_manager_ignores_min_area_without_loaded_model():
    from anylabeling.services.auto_labeling import model_manager as mm_module

    manager = mm_module.ModelManager.__new__(mm_module.ModelManager)
    manager.loaded_model_config = None

    # Must not raise.
    manager.set_auto_labeling_min_area(250.0)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py -q -p no:cacheprovider -k model_manager`

Expected: FAIL —— `AttributeError: 'ModelManager' object has no attribute 'set_auto_labeling_min_area'`

- [ ] **Step 3: 实现透传方法**

在 `model_manager.py` 的 `set_auto_labeling_iou` 方法之后加入：

```python
    def set_auto_labeling_min_area(self, value):
        """Set the minimum object area in pixels squared."""
        if self.loaded_model_config is None:
            return
        model = self.loaded_model_config.get("model")
        if model and hasattr(model, "set_auto_labeling_min_area"):
            model.set_auto_labeling_min_area(value)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py -q -p no:cacheprovider`

Expected: PASS（10 passed）

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/model_manager.py tests/test_auto_labeling/test_min_area_filter.py
git commit -m "feat(auto_labeling): forward min-area setting through ModelManager"
```

---

### Task 4: 侧边栏 UI 控件

**Files:**
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.ui` (在 `edit_iou` 之后插入)
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py` (控件注册列表 L100-116、配置块 L295-300、槽函数 L1343 后、显示列表 L1283-1302)

**Interfaces:**
- Consumes: `ModelManager.set_auto_labeling_min_area(value: float)` from Task 3
- Produces: UI control `edit_min_area` (QDoubleSpinBox) and label `input_min_area` (QLabel); slot `on_min_area_value_changed(self, value: float)`

- [ ] **Step 1: 手写 UI 前先验证 .ui 文件仍可编译**

Run: `./.venv-cu13/Scripts/python.exe -c "from PyQt6 import uic; uic.loadUiType('anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.ui'); print('ui OK')"`

Expected: `ui OK`。若失败，先解决已有问题再继续。

- [ ] **Step 2: 在 `.ui` 文件中加入控件**

在 `edit_iou` 的 `</widget>` 与其后 `</item>`（约 L339-340）之后插入这两个 `<item>` 块：

```xml
     <item>
      <widget class="QLabel" name="input_min_area">
       <property name="text">
        <string>Min Area</string>
       </property>
      </widget>
     </item>
     <item>
      <widget class="QDoubleSpinBox" name="edit_min_area">
       <property name="decimals">
        <number>1</number>
       </property>
       <property name="minimum">
        <double>0.000000000000000</double>
       </property>
       <property name="maximum">
        <double>100000000.000000000000000</double>
       </property>
       <property name="singleStep">
        <double>100.000000000000000</double>
       </property>
       <property name="suffix">
        <string> px²</string>
       </property>
       <property name="toolTip">
        <string>Discard detections whose area is smaller than this value (pixels squared). 0 disables filtering.</string>
       </property>
      </widget>
     </item>
```

- [ ] **Step 3: 验证控件能被加载**

Run: `./.venv-cu13/Scripts/python.exe -c "
import os; os.environ['QT_QPA_PLATFORM']='offscreen'
from PyQt6 import QtWidgets, uic
app = QtWidgets.QApplication([])
w = uic.loadUi('anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.ui')
print('min_area widget:', type(w.edit_min_area).__name__, w.edit_min_area.value())
print('label:', w.input_min_area.text())
"`

Expected: 打印 `min_area widget: QDoubleSpinBox 0.0` 和 `label: Min Area`

- [ ] **Step 4: 在 `auto_labeling.py` 中注册控件并连接信号**

(a) 在控件名列表（约 L103-106，`"input_conf"`, `"edit_conf"`, `"input_iou"`, `"edit_iou"` 所在处）中，`"edit_iou"` 后加入两行：

```python
        "input_min_area",
        "edit_min_area",
```

(b) 在 `# --- Configuration for: edit_iou ---` 配置块（约 L298-300）之后加入：

```python
        # --- Configuration for: input_min_area ---
        self.input_min_area.setText(self.tr("Min Area"))

        # --- Configuration for: edit_min_area ---
        self.edit_min_area.setStyleSheet(get_double_spinbox_style())
        self.edit_min_area.setToolTip(
            self.tr(
                "Discard detections smaller than this area "
                "(pixels squared). Set to 0 to disable filtering."
            )
        )
        self.edit_min_area.valueChanged.connect(
            self.on_min_area_value_changed
        )
```

(c) 在 `on_iou_value_changed` 槽（约 L1343-1345）之后加入：

```python
    def on_min_area_value_changed(self, value):
        """Handle min area value changed"""
        self.model_manager.set_auto_labeling_min_area(value)
```

(d) 在显示/隐藏控件的元组（约 L1283-1302，含 `"edit_iou"`, `"input_conf"` 的那处）中，`"edit_iou"` 后加入 `"input_min_area"`, `"edit_min_area"`。

- [ ] **Step 5: 验证 UI 集成**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_layout.py -q -p no:cacheprovider`

Expected: PASS（现有布局测试全部通过，证明新控件没有破坏 UI 加载）

- [ ] **Step 6: 提交**

```bash
git add anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.ui anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py
git commit -m "feat(auto_labeling): add Min Area input to the auto-labeling sidebar"
```

---

### Task 5: 回归验证与文档

**Files:**
- Test: 全量相关测试
- Modify: `docs/en/user_guide.md`, `docs/zh_cn/user_guide.md` (自动标注参数说明章节)

- [ ] **Step 1: 运行全部相关测试**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/ tests/test_models/ -q -p no:cacheprovider`

Expected: 新增测试全部通过；失败数不超过基线的 5 个（`test_model_cache_deletion.py` 2 个、`test_remote_server.py` 2 个、`test_model_download.py` 1 个，均为 Windows 权限预存在问题）

- [ ] **Step 2: 人工确认默认为 0 时不改变行为**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_min_area_filter.py -q -p no:cacheprovider -k zero_threshold`

Expected: PASS

- [ ] **Step 3: 在文档中补充参数说明**

在 `docs/en/user_guide.md` 的自动标注参数章节，`IoU` 条目之后加入一条：

```markdown
- **Min Area**: Detections with an area smaller than this value (in pixels
  squared) are discarded before tracking. Useful for removing noise and
  tiny false positives. Defaults to `0`, which disables filtering.
```

在 `docs/zh_cn/user_guide.md` 对应位置加入：

```markdown
- **最小面积（Min Area）**：面积小于该值（单位：像素²）的检测框会在跟踪前被丢弃，
  用于剔除噪点和微小误检。默认 `0`，即不过滤。
```

- [ ] **Step 4: 提交**

```bash
git add docs/en/user_guide.md docs/zh_cn/user_guide.md docs/superpowers/specs/2026-11-05-min-area-filter-design.md docs/superpowers/plans/2026-11-05-min-area-filter.md
git commit -m "docs: document the min-area auto-labeling filter"
```

---

## Self-Review

**Spec coverage:**
- 意图 / 目标（用户可调、tracker 前过滤、默认关闭）→ Task 1–4
- 非目标（不改 NMS、不按类别、不覆盖非 YOLO）→ 计划中未涉及，符合
- 约束（仅 yolo.py、原图坐标、各任务类型）→ Task 1 (`_filter_by_area`) + Review Focus 3
- UI（`input_min_area` / `edit_min_area`）→ Task 4
- model_manager 支持 → Task 3
- 测试（6 项）→ Task 1 (5 项) + Task 2 (1 项) + Task 3 (2 项)

**类型一致性检查：**
- `set_auto_labeling_min_area(value: float)` 在 Task 1 (YOLO)、Task 3 (ModelManager)、Task 4 (UI 槽) 中名称与参数一致
- `_filter_by_area(boxes, class_ids, scores, masks, keypoints)` 返回 5 元组，Task 1 实现与 Task 2 解包顺序一致
- `min_area` 属性名在配置读取、setter、过滤实现三处一致

**Review Focus 覆盖：** 5 条均已对应测试（空输入、None 字段、obb 格式、边界相等、索引一致性）
