# 面积过滤功能设计

日期：2026-11-05
状态：待批准

## 意图

AI 标注时，模型常输出大量极小目标（噪点、误检的碎片）。人工逐个删除费时且容易遗漏。
提供面积过滤，让用户设定一个最小面积阈值，低于阈值的目标在推理阶段就被丢弃。

## 目标

- 用户能在侧边栏设置最小面积（单位：像素²），实时生效于下一次推理
- 过滤发生在 tracker 之前，被滤掉的目标不占用 track_id，视频跟踪 ID 保持连续
- 默认关闭（阈值为 0），不改变现有用户的行为

## 非目标

- 不修改 NMS 算法本身（`non_max_suppression_v5/v8/end2end`）
- 不支持按类别设置不同阈值
- 不支持相对面积比或宽高比过滤
- 不覆盖非 YOLO 系模型（SAM、GroundingDINO、PaddleOCR 等）

## 约束

- 只改 YOLO 系基类 `anylabeling/services/auto_labeling/__base__/yolo.py`
- UI 沿用现有 `Meta.widgets` + `.ui` 文件 + 信号连接的既有模式
- 面积计算使用**原图像素坐标**（postprocess 中 `scale_boxes` 之后），与用户看到的框一致
- 各任务类型（det / seg / obb / pose）都要正确处理

## 方案

### 位置：`predict_shapes` 中 postprocess 之后、tracker 之前

```python
boxes, class_ids, scores, masks, keypoints = self.postprocess(outputs)

# 新增：面积过滤（tracker 之前）
boxes, class_ids, scores, masks, keypoints = self._filter_by_area(
    boxes, class_ids, scores, masks, keypoints
)
```

### 面积计算

按任务类型区分：

| 任务 | box 格式 | 面积计算 |
|---|---|---|
| det / seg / pose | `[x1, y1, x2, y2]` | `(x2-x1) * (y2-y1)` |
| obb | `[cx, cy, w, h]` (xywh) | `w * h` |

判断依据 `self.task == "obb"`。

### 过滤实现

```python
def _filter_by_area(self, boxes, class_ids, scores, masks, keypoints):
    """Drop boxes smaller than self.min_area (pixels squared)."""
    if self.min_area <= 0 or len(boxes) == 0:
        return boxes, class_ids, scores, masks, keypoints

    if self.task == "obb":
        areas = boxes[:, 2] * boxes[:, 3]      # xywh
    else:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    keep = areas >= self.min_area
    if keep.all():
        return boxes, class_ids, scores, masks, keypoints

    def _sub(value):
        # 兼容 numpy 数组与「list of list」两类字段
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [v for v, k in zip(value, keep) if k]
        return value[keep]

    return (
        _sub(boxes), _sub(class_ids), _sub(scores),
        _sub(masks), _sub(keypoints),
    )
```

`masks` / `keypoints` 在 `predict_shapes` 里可能是 numpy 数组，也可能已被转为
`[[] for _ in range(len(boxes))]` 形式的列表，因此 `_sub` 需同时处理两种。

### 配置与状态

- `__init__` 中新增 `self.min_area = self.config.get("min_area", 0)`
- 新增 setter `set_auto_labeling_min_area(value)`，供 UI 调用
- `Meta.widgets` 增加 `"input_min_area"`, `"edit_min_area"`

### UI

`auto_labeling.ui` 新增一行：

```
QLabel  input_min_area   "Min Area"
QDoubleSpinBox  edit_min_area   range 0–999999, decimals 0, suffix " px²"
```

`auto_labeling.py` 中：
- 在 `WIDGET_NAMES` 之类的列表里注册两个控件
- `edit_min_area.valueChanged` 连接到新槽 `on_min_area_value_changed`
- 该槽调用 `model_manager.set_auto_labeling_min_area(value)`
- 在显示/隐藏逻辑（约 1283 行的元组）里加入新控件

### model_manager 支持

`model_manager.py` 新增：

```python
def set_auto_labeling_min_area(self, value):
    if self.loaded_model_config is None:
        return
    model = self.loaded_model_config.get("model")
    if model and hasattr(model, "set_auto_labeling_min_area"):
        model.set_auto_labeling_min_area(value)
```

用 `hasattr` 而非类型白名单，避免为每个 YOLO 变体维护集合。

## 测试

`tests/test_auto_labeling/test_min_area_filter.py`：

1. `min_area=0` 时不过滤（全部保留）
2. 阈值大于所有框面积时全部丢弃
3. 阈值介于两者之间时正确保留大框、丢弃小框
4. obb 任务用 `w*h` 计算
5. `masks` / `keypoints` 为 list 时同步过滤
6. 空 boxes 不报错

## 留给实现者的决定

- UI 控件是 `QDoubleSpinBox`（支持小数像素）还是 `QSpinBox`（整数）——建议 `QDoubleSpinBox`，与 conf/iou 保持一致
- `min_area` 是否写入模型 yaml 作为默认值——建议支持读取，但不预置到任何现有配置文件
