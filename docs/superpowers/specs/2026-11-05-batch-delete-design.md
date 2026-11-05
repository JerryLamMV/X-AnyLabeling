# 批量删除图片与标注设计

日期：2026-11-05
状态：待批准

## 意图

现有删除能力只有两种，都不能覆盖"清掉一段废帧"这个高频操作：

- 单张：`delete_image_file()` / `delete_file()` 只能删当前这张
- 批量：`Tool → 形状管理器` 里能按起止帧删，但入口藏在"形状"概念下，和增删形状并列，没有预览，删完还会跳回目录第一张

用户需要：**弹窗选择帧范围 → 一次删掉范围内的图片与对应 json**。

## 目标

- File 菜单与文件列表右键菜单各一个"批量删除"入口
- 弹窗内输入起止帧，实时显示将影响的图片数/标注数，以及首尾文件名
- 两种删除内容：仅标注；图片 + 标注
- 图片与 json 都移入 `../_delete_`，可找回，且同名文件不互相覆盖
- 删完停留在范围内第一个幸存文件，不跳回目录开头

## 非目标

- 不改 `ShapeModifyDialog` 现有的范围删除逻辑（保持原样，两者并存）
- 不做按标签/条件筛选删除
- 不做文件列表 Shift 多选删除
- 不更新 `.ts` 翻译源文件（沿用项目既有做法，随发布批次统一处理）

## 约束

- 范围以**当前文件列表**为准（含搜索框过滤后的结果），编号 1..N 与列表序号一致
- 标注目录遵循既有规则：设了 `output_dir` 用 `output_dir`，否则与图片同目录
- 与 `delete_file()` 一致：`keep_prev` 开启时拒绝执行并提示关闭
- 扫描顺序沿用 `utils.scan_all_images`（natsort），删除后重新扫描，列表顺序不被打乱

## 方案

新增独立弹窗 `BatchDeleteDialog`（`anylabeling/views/labeling/widgets/batch_delete_dialog.py`），由 `LabelWidget` 调起。

被放弃的方案是扩展 `ShapeModifyDialog`：它已有范围删除，但"形状管理器"这个名字与删除图片无关，且它的 `accept()` 是四选一的操作集合，再加删除入口会让误操作面继续扩大。独立弹窗能给出独立的确认文案和预览。

### 组件 1：弹窗 `BatchDeleteDialog`

结构参照 `utils/batch.py` 里的 `BatchRangeDialog`（起止 QSpinBox + 摘要 + 取消/执行），保持视觉一致。

- `from_input` / `to_input`：1..N，`from` 变化时联动 `to` 的下限
- 单选（`QRadioButton`，互斥）：
  - 仅删除标注
  - 删除图片与标注
- 实时摘要：`将删除 12 张图片、12 个标注文件` / `范围内共 20 张，其中 12 张有标注`
- 首尾文件名预览（`QLabel`，`elide` 过长路径）
- 二次确认：点"执行"后弹 `QMessageBox`，写明操作类型与范围，默认按钮为 No

### 组件 2：删除执行

在弹窗内完成文件操作，返回结果结构（`deleted_images`、`deleted_labels`、`failed`），由 `LabelWidget` 负责刷新列表。

移动策略：

```python
target_dir = osp.join(osp.dirname(image_path), "..", "_delete_")
```

- 目标文件已存在时追加序号：`name_1.png`、`name_2.png`……
- 图片移动失败（占用/权限）时记入 `failed`，并**跳过该图的 json**，避免出现"图还在、标注没了"
- 仅删标注模式不动图片

### 组件 3：`LabelWidget` 接入

- 新增 action `batch_delete`（File 菜单，排在 `delete_image_file` 之后，无默认快捷键）
- 文件列表右键菜单追加一项"批量删除…"
- 删除前调用 `may_continue()` 处理未保存修改
- 删除后：记录范围内第一个仍存在的文件路径 → `import_image_folder(last_open_dir, pattern=file_search.text(), load=False)` → 载入该路径；范围内全空则载入列表中与原位置最近的存活项
- 结果用 `Popup` 提示，格式与形状管理器一致（`Deleted %s image files`）

## 边界处理

| 情况 | 行为 |
|---|---|
| 未打开目录 / 列表为空 | action 置灰 |
| 范围内全无标注、选"仅删除标注" | 提示 0 个，不做任何改动 |
| 当前图在删除范围内且未保存 | 先走 `may_continue()`；取消则整体中止 |
| `output_dir` 指向别处 | json 从 `output_dir` 删除，图片从原目录移动 |
| `_delete_` 目录不存在 | 自动创建 |
| 个别文件删除失败 | 跳过并计数，结束后提示失败数量 |
