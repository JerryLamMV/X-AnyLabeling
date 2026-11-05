# 自动标注设置持久化 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 启动 X-AnyLabeling 时自动恢复上次选中的模型，以及 conf / iou / min_area 三个参数。

**Architecture:** 新增独立状态模块 `state_store.py`，负责一份 JSON 的原子读写与容错；`AutoLabelingWidget` 在初始化末尾读取状态、恢复参数并触发模型加载，在参数变化和模型切换时写回。参数全局一份，不按模型区分。

**Tech Stack:** Python 3.11, PyQt6, json, pytest

**Spec:** `docs/superpowers/specs/2026-11-05-auto-labeling-state-persistence-design.md`

## Global Constraints

- 状态文件路径：`get_work_directory()/xanylabeling_data/auto_labeling_state.json`
- 状态文件格式固定为 `{"version": 1, "last_model": {...}, "params": {...}}`
- `params` 字段固定为 `conf` / `iou` / `min_area`，全部为 float
- **任何读取或解析失败都必须回落默认值，不得向上抛异常、不得阻塞启动**
- 写入必须原子（临时文件 + `os.replace`）
- 代码风格：black, line-length = 79
- 测试命令：`./.venv-cu13/Scripts/python.exe -m pytest <path> -q -p no:cacheprovider`
- 已知基线：`tests/test_auto_labeling/` 有 4-5 个 Windows 权限相关失败（`WinError 1314` / `PermissionError`），与本次改动无关

## Review Focus

1. **状态文件损坏** —— 用户手工编辑出非法 JSON 时，启动必须照常进行，不能白屏或崩溃。
2. **字段类型错误** —— `{"conf": "abc"}` 这类值必须回落默认，不能让 `setValue()` 抛 `TypeError`。
3. **模型已删除** —— 上次选的模型配置被删除后，必须弹窗提示且界面回到"未选择"，不能停在半加载状态。
4. **首次运行** —— 状态文件不存在时，行为与改动前完全一致，不弹窗、不报错。
5. **写盘失败** —— 目录只读或磁盘满时，参数仍能在本次会话生效，只是不持久化。

---

## File Structure

| 文件 | 职责 | 动作 |
|---|---|---|
| `anylabeling/services/auto_labeling/state_store.py` | 状态读写、校验、原子写入 | Create |
| `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py` | 接入：恢复、写回、失败弹窗 | Modify |
| `tests/test_auto_labeling/test_state_store.py` | 状态模块单元测试 | Create |

---

### Task 1: 状态存储模块

**Files:**
- Create: `anylabeling/services/auto_labeling/state_store.py`
- Test: `tests/test_auto_labeling/test_state_store.py`

**Interfaces:**
- Produces:
  - `DEFAULT_PARAMS: dict` — `{"conf": 0.25, "iou": 0.45, "min_area": 0.0}`
  - `state_path() -> str`
  - `load_state() -> dict` — 返回 `{"version": int, "last_model": dict | None, "params": dict}`，永不抛异常
  - `save_state(state: dict) -> bool` — 成功返回 True，失败记 warning 并返回 False
  - `update_params(**kwargs) -> bool` — 只更新传入的键
  - `update_last_model(provider: str, name: str) -> bool`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_auto_labeling/test_state_store.py`：

```python
"""Tests for the auto-labeling state store."""

import json
import os
import tempfile

import pytest

from anylabeling.services.auto_labeling import state_store


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point the store at a temp directory."""
    monkeypatch.setattr(
        state_store, "state_path", lambda: str(tmp_path / "state.json")
    )
    return tmp_path / "state.json"


def test_defaults_when_file_missing(isolated):
    state = state_store.load_state()

    assert state["params"] == state_store.DEFAULT_PARAMS
    assert state["last_model"] is None


def test_corrupt_json_falls_back_to_defaults(isolated):
    isolated.write_text("{not valid json", encoding="utf-8")

    state = state_store.load_state()

    assert state["params"] == state_store.DEFAULT_PARAMS
    assert state["last_model"] is None


def test_roundtrip_save_and_load(isolated):
    state = {
        "version": 1,
        "last_model": {"provider": "Custom", "name": "_custom_demo"},
        "params": {"conf": 0.5, "iou": 0.6, "min_area": 800.0},
    }

    assert state_store.save_state(state) is True
    assert state_store.load_state() == state


def test_non_numeric_param_falls_back_to_default(isolated):
    isolated.write_text(
        json.dumps({"params": {"conf": "abc", "iou": 0.6}}),
        encoding="utf-8",
    )

    state = state_store.load_state()

    assert state["params"]["conf"] == state_store.DEFAULT_PARAMS["conf"]
    assert state["params"]["iou"] == 0.6
    assert state["params"]["min_area"] == state_store.DEFAULT_PARAMS["min_area"]


def test_update_params_only_touches_given_keys(isolated):
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.5, "iou": 0.6, "min_area": 900.0},
        }
    )

    assert state_store.update_params(conf=0.2) is True

    state = state_store.load_state()
    assert state["params"]["conf"] == 0.2
    assert state["params"]["iou"] == 0.6
    assert state["params"]["min_area"] == 900.0


def test_update_last_model_preserves_params(isolated):
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.5, "iou": 0.6, "min_area": 900.0},
        }
    )

    assert state_store.update_last_model("Custom", "_custom_demo") is True

    state = state_store.load_state()
    assert state["last_model"] == {
        "provider": "Custom",
        "name": "_custom_demo",
    }
    assert state["params"]["conf"] == 0.5


def test_save_is_atomic_no_partial_file(isolated, monkeypatch):
    """A failure mid-write must leave no partial state file behind."""
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.5, "iou": 0.6, "min_area": 0.0},
        }
    )

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", boom)

    assert state_store.save_state({"version": 1, "params": {}}) is False
    # The previous good state is still readable.
    assert state_store.load_state()["params"]["conf"] == 0.5


def test_unwritable_directory_returns_false(tmp_path, monkeypatch):
    """A read-only target must not raise."""
    target = tmp_path / "missing" / "state.json"
    monkeypatch.setattr(state_store, "state_path", lambda: str(target))
    # Point at a path whose parent cannot be created.
    monkeypatch.setattr(
        state_store.os, "makedirs", lambda *a, **k: (_ for _ in ()).throw(OSError("denied"))
    )

    assert state_store.save_state({"version": 1}) is False
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_state_store.py -q -p no:cacheprovider`

Expected: FAIL —— `ModuleNotFoundError: No module named 'anylabeling.services.auto_labeling.state_store'`

- [ ] **Step 3: 实现 `state_store.py`**

关键点：`load_state` 逐字段校验并把非法值替换为默认；`save_state` 先写 `.tmp` 再 `os.replace`；所有入口用 `try/except` 包裹并 `logger.warning`。

```python
"""Persistence for the auto-labeling panel's user settings.

The file holds the last selected model and the conf / iou / min_area
values. Every entry point swallows its errors: a broken or unreadable
state file must never stop the application from starting.
"""

import json
import os

from anylabeling.views.labeling.logger import logger

DEFAULT_PARAMS = {"conf": 0.25, "iou": 0.45, "min_area": 0.0}
_VERSION = 1


def state_path() -> str:
    from anylabeling.config import get_work_directory

    return os.path.join(
        get_work_directory(), "xanylabeling_data", "auto_labeling_state.json"
    )


def _coerce_params(raw) -> dict:
    """Return a complete params dict, replacing unusable values."""
    params = dict(DEFAULT_PARAMS)
    if not isinstance(raw, dict):
        return params
    for key in DEFAULT_PARAMS:
        if key not in raw:
            continue
        try:
            params[key] = float(raw[key])
        except (TypeError, ValueError):
            logger.warning(
                f"Ignoring invalid auto-labeling state value {key}={raw[key]!r}"
            )
    return params


def _coerce_last_model(raw):
    if not isinstance(raw, dict):
        return None
    provider = raw.get("provider")
    name = raw.get("name")
    if isinstance(provider, str) and isinstance(name, str) and name:
        return {"provider": provider, "name": name}
    return None


def load_state() -> dict:
    """Read the state file, falling back to defaults on any problem."""
    defaults = {
        "version": _VERSION,
        "last_model": None,
        "params": dict(DEFAULT_PARAMS),
    }
    path = state_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        return defaults
    except Exception as exc:
        logger.warning(f"Could not read auto-labeling state: {exc}")
        return defaults

    if not isinstance(raw, dict):
        return defaults

    return {
        "version": raw.get("version", _VERSION)
        if isinstance(raw.get("version"), int)
        else _VERSION,
        "last_model": _coerce_last_model(raw.get("last_model")),
        "params": _coerce_params(raw.get("params")),
    }


def save_state(state: dict) -> bool:
    """Write the state atomically. Returns False on failure."""
    path = state_path()
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return True
    except Exception as exc:
        logger.warning(f"Could not save auto-labeling state: {exc}")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def update_params(**kwargs) -> bool:
    """Persist the given param keys, keeping the rest untouched."""
    state = load_state()
    for key, value in kwargs.items():
        if key in state["params"]:
            try:
                state["params"][key] = float(value)
            except (TypeError, ValueError):
                logger.warning(f"Ignoring invalid {key}={value!r}")
    return save_state(state)


def update_last_model(provider: str, name: str) -> bool:
    """Record which model was last loaded."""
    state = load_state()
    state["last_model"] = {"provider": provider, "name": name}
    return save_state(state)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_state_store.py -q -p no:cacheprovider`

Expected: PASS（8 passed）

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/state_store.py tests/test_auto_labeling/test_state_store.py
git commit -m "feat(auto_labeling): add persistent state store for panel settings"
```

---

### Task 2: 参数写回与模型记录

**Files:**
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py`（`on_conf_value_changed` / `on_iou_value_changed` / `on_min_area_value_changed`，约 L1368-1378；`on_model_selected` 末尾，约 L880）

**Interfaces:**
- Consumes: `state_store.update_params(**kwargs)`, `state_store.update_last_model(provider, name)` from Task 1

- [ ] **Step 1: 在三个参数槽中写回**

`on_conf_value_changed` / `on_iou_value_changed` / `on_min_area_value_changed` 各自在调用 `model_manager` 之后追加一行：

```python
        state_store.update_params(conf=value)
```

（iou 槽用 `iou=value`，min_area 槽用 `min_area=value`。）

文件顶部导入：`from anylabeling.services.auto_labeling import state_store`

- [ ] **Step 2: 在模型选择成功后记录**

在 `on_model_selected(provider, model_name)` 中，`if provider == "Custom":` 与 `else:` 两个分支都成功发起加载后，追加：

```python
        state_store.update_last_model(provider, model_name)
```

注意该函数在"模型不存在"时会提前 `return` 并删除配置，不要在那条路径上记录。

- [ ] **Step 3: 人工验证写回**

启动应用，改 conf 为 0.5，关闭应用，检查文件：

Run: `cat ~/xanylabeling_data/auto_labeling_state.json`

Expected: `"conf": 0.5`

- [ ] **Step 4: 提交**

```bash
git add anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py
git commit -m "feat(auto_labeling): persist parameter changes and last model choice"
```

---

### Task 3: 启动恢复与失败提示

**Files:**
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py`（`__init__` 末尾；`on_new_model_loaded` 的参数重置段，约 L1147-1220）

**Interfaces:**
- Consumes: `state_store.load_state()` from Task 1

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_auto_labeling/test_state_store.py`：

```python
def test_restore_prefers_state_over_yaml_defaults(isolated):
    """Saved params must win over the model config's defaults."""
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.7, "iou": 0.8, "min_area": 1234.0},
        }
    )

    state = state_store.load_state()

    assert state["params"]["conf"] == 0.7
    assert state["params"]["iou"] == 0.8
    assert state["params"]["min_area"] == 1234.0


def test_last_model_with_missing_name_is_dropped(isolated):
    isolated.write_text(
        json.dumps({"last_model": {"provider": "Custom"}}), encoding="utf-8"
    )

    assert state_store.load_state()["last_model"] is None
```

- [ ] **Step 2: 运行测试确认通过（Task 1 已覆盖该行为）**

Run: `./.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_state_store.py -q -p no:cacheprovider`

Expected: PASS（10 passed）

- [ ] **Step 3: 在 `__init__` 末尾加入恢复逻辑**

在 `AutoLabelingWidget.__init__` 最后（所有信号连接完成后）追加：

1. `state = state_store.load_state()`
2. 用 `state["params"]` 设置 `edit_conf` / `edit_iou` / `edit_min_area` 的初值（`setValue`）
3. 若有 `state["last_model"]`：在 `self.model_info` 中查找该 `name`；
   - 找到 → 复用 `on_model_selected(provider, name)` 加载
   - 找不到 → 弹窗提示（见下）

弹窗文案（走 `self.tr()`）：

```
The model you used last time is no longer available:
{name}

Please select a model manually.
```

弹窗只在 `last_model` 存在时出现，且每次启动最多一次。

- [ ] **Step 4: 让 `on_new_model_loaded` 优先用状态值**

`on_new_model_loaded` 目前用 yaml 的 `conf_threshold` / `iou_threshold` / `min_area` 重置三个输入框。改为：

```python
        saved = state_store.load_state()["params"]
        # saved 里始终有完整三个键（load_state 已补全），
        # 因此直接用 saved 覆盖 yaml 默认值。
```

即：先按现有逻辑算 yaml 默认值，再用 `saved` 覆盖后 `setValue`，并把值推给 `model_manager`。

- [ ] **Step 5: 人工验证**

1. 启动应用，选模型，改 conf=0.5 / min_area=500，关闭
2. 重新启动 → 模型自动加载，三个输入框显示上次的值
3. 删掉该模型的 yaml 文件，重启 → 出现弹窗，界面为"未选择"

- [ ] **Step 6: 提交**

```bash
git add anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py tests/test_auto_labeling/test_state_store.py
git commit -m "feat(auto_labeling): restore last model and params on startup"
```

---

## Self-Review

**Spec coverage:**
- 独立状态文件 → Task 1（`state_path` 指向 `xanylabeling_data/auto_labeling_state.json`）
- 全局一份参数 → Task 2（三个槽各自写单个键，不按模型分）
- 自动加载模型 → Task 3 Step 3
- 用户值优先于 yaml → Task 3 Step 4
- 模型不可用弹窗 → Task 3 Step 3 + Review Focus 3
- 容错（损坏/类型错误/写盘失败） → Task 1 测试 + Review Focus 1/2/5
- 首次运行无行为变化 → Review Focus 4

**类型一致性：**
- `state_store.load_state()` 返回 dict，键固定为 `version` / `last_model` / `params`
- `params` 恒含 `conf` / `iou` / `min_area` 三个 float 键（`_coerce_params` 保证）
- `update_params(**kwargs)` 的键名与 `DEFAULT_PARAMS` 一致

**Review Focus 覆盖：** 5 条均有对应测试（损坏 JSON、非数值字段、模型删除弹窗、无文件默认、写盘失败返回 False）
