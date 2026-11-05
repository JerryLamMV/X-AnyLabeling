# 自动标注设置持久化设计

日期：2026-11-05
状态：待批准

## 意图

X-AnyLabeling 每次启动都丢失用户的自动标注配置：选中的模型、置信度、IoU、最小面积。
用户每次都要重新选模型、重新调参。目标是启动后自动回到上次的工作状态。

## 目标

- 启动时自动加载上次选中的模型
- 恢复上次的 conf / iou / min_area 到侧边栏输入框，并推送到模型实例
- 参数**全局一份**，不按模型区分
- 状态缺失或损坏时静默回落到默认值，不阻塞启动

## 非目标

- 不按模型分别记忆参数（用户已明确选择全局一份）
- 不改变 `models.json` 中 `selected` 字段的现有语义（UI 高亮用）
- 不持久化临时状态（文本框内容、输出模式、tracker 状态等）

## 约束

- 使用**独立状态文件**，不污染 `.xanylabelingrc` 或 `models.json`
- 位置：`get_work_directory()/xanylabeling_data/auto_labeling_state.json`
- 写入时机：用户改变参数时、选择模型时（不引入额外保存按钮）
- 读取失败（文件不存在、JSON 损坏、字段类型错误）一律视为"无状态"
- 模型名对应的模型已不存在时，跳过自动加载但仍恢复参数

## 方案

### 状态文件格式

```json
{
  "version": 1,
  "last_model": {
    "provider": "Custom",
    "name": "_custom_yolo11l_aircraft1102v4_1104_1536_e83"
  },
  "params": {
    "conf": 0.25,
    "iou": 0.45,
    "min_area": 0.0
  }
}
```

`version` 为未来格式迁移预留。字段缺失时用默认值补齐。

### 新增模块

`anylabeling/services/auto_labeling/state_store.py`：

- `load_state() -> dict`：读取并校验，任何异常返回空状态
- `save_state(state) -> None`：原子写入（先写临时文件再 `os.replace`）
- `update_params(**kwargs)`：只更新指定字段并保存
- `update_last_model(provider, name)`：记录选中模型

所有函数捕获异常并记录 warning，绝不向上抛。

### 接入点

| 位置 | 动作 |
|---|---|
| `AutoLabelingWidget.__init__` 末尾 | 读取状态，暂存为 `self._restored_state` |
| `on_conf_value_changed` / `on_iou_value_changed` / `on_min_area_value_changed` | 写回参数 |
| `on_model_selected` 成功加载后 | 记录模型名 |
| `on_new_model_loaded` | **改用状态中的参数**覆盖 yaml 默认值（仅当状态里有该字段） |

### 启动自动加载

在 `AutoLabelingWidget.__init__` 末尾（UI 建好、信号连接完毕后）：
1. 读取状态
2. 若有 `params`，设置输入框初值
3. 若有 `last_model` 且该模型仍存在于 `model_info`，触发 `new_model_selected.emit(...)` 加载

加载失败时按失败类型区分处理：

| 情况 | 行为 |
|---|---|
| 状态文件无 `last_model` | 静默，停留"未选择" |
| 模型名已从模型列表移除（配置文件被删） | **弹窗**：上次的模型已不可用，请重新选择 |
| 模型存在但加载抛异常（文件丢失/损坏/下载失败） | **弹窗**：加载上次的模型失败，并附错误摘要；界面停留"未选择" |
| 参数恢复失败 | 静默，用模型默认值 |

弹窗只在用户明确操作过（存在 `last_model`）时出现，且每次启动最多一次。

## 优先级规则

`on_new_model_loaded` 目前会用模型 yaml 的 `conf_threshold` / `iou_threshold` / `min_area` 重置输入框。
改为：**状态文件中有值则用状态值，否则用 yaml 值**。这样用户调过的参数不会被模型默认值覆盖。

## 测试

`tests/test_auto_labeling/test_state_store.py`：

1. 无文件时 `load_state()` 返回空状态
2. 损坏 JSON 返回空状态，不抛异常
3. 保存后能读回相同值
4. `update_params` 只改指定字段，其余保留
5. 文件包含非法类型（如 `conf: "abc"`）时该字段回落默认
6. 原子写入：写入过程中失败不留下半个文件

## 留给实现者的决定

- 是否在状态文件里存 `version`：建议存，便于未来迁移
- 弹窗文案：中英双语走 `self.tr()`，与项目现有 i18n 一致；措辞简洁，只说明"上次的模型不可用"和"已回到未选择状态"
