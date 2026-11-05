# 标注视图状态恢复设计

日期：2026-11-05
状态：待批准

## 意图

三个"启动后回到上次工作现场"的能力，当前都缺失或不完整：

1. **标签过滤不保留** —— 用户在图片 A 上把过滤设成某个类别，切到图片 B 就退回"全部标签"，重启更不用说。
2. **上次打开的文件夹不自动打开** —— `last_open_dir` 已经写进 QSettings（`label_widget.py:7188`），但启动路径只在有 `--filename` 命令行参数时才加载（`label_widget.py:3001`），双击启动时该值为 `None`，整段跳过。用户看到空白界面，得手动 `File → Open Last Dir`。
3. **AI 标注栏默认关闭** —— `label_widget.py:2571` 硬编码 `self.auto_labeling_widget.hide()`。

目标：启动（以及切图）后自动回到上次的工作状态，不改变用户已习惯的其他行为。

## 目标

- 标签过滤在切换图片、切换目录、重启软件后都保持
- 启动时自动打开上次的目录，并选中上次打开的那张图
- 启动时 AI 标注栏始终展开
- 状态缺失、损坏、指向不存在的路径时静默回落，不阻塞启动

## 非目标

- 不记忆 GID（分组）过滤 —— 本次只做标签过滤
- 不记忆 AI 标注栏的展开状态（用户明确要求：每次启动强制展开）
- 不改 `state_store.py`（那是自动标注面板的参数，与此无关）
- 不新增保存按钮，写入时机完全跟随既有事件

## 约束

- 状态存放于既有 QSettings（`QSettings("anylabeling", "anylabeling")`），与 `last_open_dir` / `recent_files` 同处，不新建文件
- 新增 key：`label_filter`
- 复用既有 key：`last_open_dir`、`filename`
- 所有读取都做防御：类型不对、值为空、路径不存在 → 当作"无状态"
- 命令行 `--filename` 优先级高于 QSettings 记录的路径

## 方案

选定方案 A：全部改动落在 `label_widget.py`，不新建模块。

理由：三个功能都是"几个 key 的存取 + 一处恢复时序"，抽模块的收益不足以抵消多一层间接；且 `last_open_dir` 已在 `label_widget.py` 内管理，再抽一层会出现两套并存的状态管理。

被放弃的方案 B（新增 `view_state.py` 封装三个 key 的读写）：适用于需要独立测试状态序列化逻辑的场合。本次三项都是直白的 `setValue` / `value`，没有需要封装的校验逻辑，故不采用。

### 组件 1：标签过滤持久化

**写入**：`closeEvent`，仅当过滤值非空时写入（`""` 表示"全部标签"，是默认态，不必存）。

```python
label_filter = self.label_filter_combobox.text_box.currentText()
self.settings.setValue("label_filter", label_filter)
```

**读取与恢复**：在 `__init__` 的恢复块（`:2992-2994` 附近）读取，存入 `self._restored_label_filter`。此时候选列表为空，不能直接设值，必须延后到有形状数据之后。

恢复点在 `update_combo_box`（`:5960`）内部，改动如下：

- 重建候选列表后，若存在待恢复的过滤值且它不在列表中，**把它补进列表**（保持原有排序风格，追加到 `""` 之前）
- 保留过滤值的条件从"在新列表里"放宽为"待恢复值非空"
- 首次恢复成功后清空 `self._restored_label_filter`，后续行为回到原来的"不在列表就退回全部"——避免过滤值在后续切图中被反复强制保留

**关键行为**（用户明确要求）：新图里没有该标签的形状时，过滤**保持住**，对象列表显示为空。不退回"全部标签"。

**副作用说明**：`_has_active_shape_filter()`（`:3660`）在过滤生效时禁用"切换形状可见性"按钮。过滤长期保留意味着该按钮在过滤期间持续禁用。这是既有语义（过滤与批量显隐互斥），本设计不改变。

### 组件 2：启动恢复上次文件夹与图片

在 `__init__` 中，`self.last_open_dir` 从 QSettings 读出的位置（`:2994`）之后：

```python
if self.filename is None and self.last_open_dir and osp.isdir(self.last_open_dir):
    self.import_image_folder(self.last_open_dir, load=False)
    saved_filename = self.settings.value("filename", "")
    if saved_filename and str(saved_filename) in self.fn_to_index:
        self.filename = str(saved_filename)
        self.file_list_widget.setCurrentRow(self.fn_to_index[self.filename])
```

要点：

- `load=False`：只填文件列表，不触发加载；随后用 `setCurrentRow` 走正常的 `file_selection_changed` → `load_file` 流程，与用户点击行为一致
- 上次的图已不在目录里（被删/改名）→ 停在第一张，等价于用户打开目录的默认行为
- 上次的目录已不存在 → 整个恢复块跳过，保持空白启动
- 有 `--filename` 命令行参数 → 完全跳过本块，命令行优先

### 组件 3：AI 标注栏默认展开

删除 `label_widget.py:2571` 的 `self.auto_labeling_widget.hide()`。

`toggle_auto_labeling_widget()`（`:7847`）里 `actions.run_all_images` 的 enabled 状态跟随切换，初始值在 `action(...)` 定义时是 `enabled=False`（`:737-744`）。默认展开后必须同步设为启用，否则"Auto Run"按钮灰掉。

处理方式：在 `self.actions = utils.Struct(...)`（`:1966`）之后，把 `self.actions.run_all_images.setEnabled(True)`。

不记忆展开状态：用户手动关掉后，下次启动仍展开（用户明确要求）。

## 测试

`tests/test_labeling/test_view_state.py`（新建），复用 `test_image_switch.py` 的 `window` fixture 模式：

1. 切图后过滤保留 —— 在含 `object_0`/`object_1` 的图上设 `object_1`，切到只含 `object_0` 的图，`currentText()` 仍为 `object_1`
2. 新图无该标签时过滤不回落 —— 上述场景下 `canvas.shapes` 全不可见
3. 过滤写入 QSettings —— 关闭窗口后 `settings.value("label_filter")` 等于设过的值
4. 重启恢复过滤 —— 新窗口实例读到 `label_filter` 后，加载图片时过滤生效
5. 启动恢复目录与图片 —— 预置 `last_open_dir` + `filename`，构造窗口后 `filename` 等于上次那张
6. 上次的图已删除 —— 预置的 `filename` 不在目录里，启动后停在第一张，不报错
7. 上次目录不存在 —— 启动后空白，不抛异常
8. 命令行 `--filename` 优先 —— 传入 filename 且 QSettings 有另一路径时，加载传入的
9. AI 栏默认展开 —— 构造窗口后 `auto_labeling_widget.isVisible()` 为真，`actions.run_all_images.isEnabled()` 为真

回归：既有 `tests/test_labeling/test_image_switch.py::test_...` 中 `set_label_filter_value("object_2")` → `set_label_filter_value("")` 的显式重置必须仍然有效。

## 留给实现者的决定

- `update_combo_box` 中"补回待恢复值"的具体插入位置：建议在 `unique_labels_list.sort()` 之后、`append("")` 之前插入并重新排序，保持下拉列表有序
- 组件 2 是否需要在恢复目录后调用 `update_file_menu()` 刷新"Open Last Dir"菜单项：建议调用，因为 `import_image_folder` 会更新 `last_open_dir`
- 测试文件是新建还是并入 `test_image_switch.py`：建议新建，因为被测行为独立于"切图"主题
