# LocateAnything Single-Image Text Grounding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让用户通过 Remote-Server → LocateAnything → Grounding 输入文本，对当前图片生成矩形标注，同时始终保留已有标注。

**Architecture:** 复用客户端 `RemoteServer`、后台预测线程和 `AutoLabelingResult`，不添加主环境模型依赖。手动启动的 X-AnyLabeling-Server 在独立 Python 环境加载本地权重，通过 `/v1/models` 和 `/v1/predict` 提供 Grounding 推理。

**Tech Stack:** Python 3, PyQt6, pytest/unittest, requests, X-AnyLabeling-Server/FastAPI, Transformers, CUDA/PyTorch。

**Spec:** `docs/superpowers/specs/2026-11-25-locate-anything-design.md`

## Global Constraints

- 首版仅支持单图 Grounding；不接 R2、复核、批量、Detection、Pointing 或 Text Detection。
- 权重路径为 `D:\yoloModel\LocateAnything-3B\`；专用 Python 为 `D:\venvs\locateanything\Scripts\python.exe`；不将本机路径硬编码进应用业务逻辑。
- 手动启动 X-AnyLabeling-Server，监听 `127.0.0.1:8000`；客户端沿用 `remote_server.yaml` 的 180 秒超时。
- 不向主环境安装 Transformers 或 LocateAnything 依赖，不自动下载权重或管理服务进程。
- 使用既有稳定 ID `locateanything` / `grounding`，不新增重复的客户端模型入口或另一套 HTTP 协议。
- 新标注使用完整输入提示作为标签；追加而非替换，空结果和任何失败均不得删除已有标注。
- 保留工作区现有未提交修改，逐项 add/commit；不得回退无关文件或覆盖用户更改。

## Review Focus

- **空提示、缺失图片或重复点击：** 不应发送请求；由 Task 1 的输入验证测试与现有预测线程状态测试覆盖。
- **连接失败、超时、HTTP 400/500：** 显示错误且 `replace=False`；由 Task 3 的异常响应测试覆盖。
- **无效 JSON、非法 Shape 或旧服务端省略 `replace`：** 不删除已有标注；由 Task 3 的协议防御测试覆盖。
- **LocateAnything 服务端声明可批量：** 首版仍拒绝批量；由 Task 2 的批量模式测试覆盖。
- **推理时切换图片：** 结果不得写进新图片；由 Task 3 的现有结果路径回归测试和 Task 5 的真实验收覆盖。
- **服务端缩放推理图片：** 返回坐标必须基于原图；由 Task 5 的非方形图真实验收覆盖，不能仅凭缩放坐标单元测试代替。

---

### Task 1: 固定 LocateAnything Grounding 的交互

**Files:**
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py:1747-1997`
- Create: `tests/test_auto_labeling/test_locateanything.py`

**Interfaces:**
- Consumes: `/v1/models` 的 `available_tasks`，其中 `id="grounding"` 且 `active_widgets` 包含 `edit_text`、`button_send`、`toggle_preserve_existing_annotations`。
- Produces: `AutoLabelingWidget.update_task_mode_ui(available_tasks)` 对 LocateAnything 只显示 Grounding；`run_vl_prediction()` 只发送非空提示。

- [ ] **Step 1: 写失败的 UI 测试**

在 `test_locateanything.py` 使用已有测试的轻量 harness/Mock 方式调用真实方法，不启动完整主窗口。可见性断言用实际 Qt 控件的 `isVisible()`/`isHidden()`（需要时用 `QWidget` harness），不要用虚构的 `.visible`/`.hidden` 属性：

```python
def test_grounding_is_fixed_and_annotations_are_preserved():
    # model_manager 当前模型为 locateanything
    # available_tasks 含 detection、grounding、pointing、text_detection
    AutoLabelingWidget.update_task_mode_ui(widget, available_tasks)
    assert widget.remote_task_select_combobox.isHidden()
    assert widget.model_manager.set_task.call_args.args == ("grounding",)
    assert widget.toggle_preserve_existing_annotations.isChecked()
    assert widget.toggle_preserve_existing_annotations.isHidden()
    assert not widget.edit_text.isHidden() and not widget.button_send.isHidden()
```

另写 `test_blank_grounding_prompt_does_not_predict`，分别用 `""`、`"  \n"` 调用 `run_vl_prediction()`，断言 `predict_shapes_threading` 未调用、`new_model_status.emit` 收到“请输入目标描述”的翻译文本；`test_grounding_prompt_is_forwarded_verbatim` 使用 `"  people wearing red shirts  "`，断言传递去首尾空白后的完整短语。

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_locateanything.py -v`

Expected: FAIL；当前实现显示全部任务，空白提示会进入预测。

- [ ] **Step 3: 实现最小 UI 行为**

在 `update_task_mode_ui()` 中通过 `model_manager.get_remote_server_current_model_id()` 识别 `locateanything`，将任务限制为 `grounding`，设置任务后隐藏任务组合框。对 LocateAnything 设置并同步 `toggle_preserve_existing_annotations=True`，然后隐藏该按钮；只让 Grounding 的 `active_widgets` 决定文本框和发送按钮可见性。其他远程模型保持原路径。

在 `run_vl_prediction()` 中先检查 `parent.filename`，再 `strip()` 提示；空提示仅发送状态消息，非空提示沿用现有 `predict_shapes_threading(image, filename, text_prompt=prompt)`。

- [ ] **Step 4: 运行 UI 与布局回归测试**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_locateanything.py tests/test_auto_labeling/test_layout.py tests/test_auto_labeling/test_state_store.py -v`

Expected: PASS。

- [ ] **Step 5: 提交本任务**

```bash
git add anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py tests/test_auto_labeling/test_locateanything.py
git commit -m "feat(auto_labeling): add LocateAnything grounding workflow"
```

### Task 2: 让 LocateAnything 请求与标注追加行为可验证

**Files:**
- Modify: `anylabeling/services/auto_labeling/remote_server.py:105-127,157-308`
- Modify: `tests/test_auto_labeling/test_remote_server.py`
- Test: `tests/test_auto_labeling/test_locateanything.py`

**Interfaces:**
- Consumes: Task 1 选择的模型 ID、任务 ID 和文本提示；现有 `RemoteServer.predict_shapes(image, image_path=None, text_prompt=None, run_tracker=False)`。
- Produces: `RemoteServer.get_batch_processing_mode() -> str | None`，LocateAnything 返回 `None`；LocateAnything 的 `predict_shapes()` 始终返回 `AutoLabelingResult(..., replace=False)`，Shape 标签为提示文本。

- [ ] **Step 1: 写失败的协议测试**

在 `test_remote_server.py` 为 LocateAnything 建立 `RemoteServer`，设置 `models_info={"locateanything": {"batch_processing_mode": "text_prompt", ...}}`，选择模型和 `grounding`。Mock `requests.post` 返回两个矩形，分别使用模型语义标签和 `<ref>` 标签。

```python
def test_grounding_uses_prompt_labels_and_appends_shapes():
    result = model.predict_shapes(image, image_path, text_prompt="red aircraft")
    params = post.call_args.kwargs["json"]["params"]
    assert params["text_prompt"] == "red aircraft"
    assert params["current_task"] == "grounding"
    assert result.replace is False
    assert [shape.label for shape in result.shapes] == ["red aircraft", "red aircraft"]
    assert all(shape.shape_type == "rectangle" for shape in result.shapes)


def test_locateanything_batch_is_not_exposed():
    assert model.get_batch_processing_mode() is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_remote_server.py -v`

Expected: FAIL；当前默认保留状态为替换，批量模式来自服务端。

- [ ] **Step 3: 实现 LocateAnything 的局部约束**

`get_batch_processing_mode()` 在 `current_model_id == "locateanything"` 时直接返回 `None`。在 `predict_shapes()` 中对 LocateAnything 强制保留模式，并在解析 Shape 时用原始 `text_prompt` 覆盖服务端标签。不要把该规则推广到其他远程模型。

- [ ] **Step 4: 运行远程协议回归测试**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_remote_server.py tests/test_auto_labeling/test_remote_artifacts.py -v`

Expected: PASS。

- [ ] **Step 5: 提交本任务**

```bash
git add anylabeling/services/auto_labeling/remote_server.py tests/test_auto_labeling/test_remote_server.py
git commit -m "feat(remote): preserve annotations for LocateAnything grounding"
```

### Task 3: 失败安全、响应校验与完成反馈

**Files:**
- Modify: `anylabeling/services/auto_labeling/remote_server.py:157-308`
- Modify: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py:1244-1246`
- Modify: `anylabeling/resources/translations/zh_CN.ts`
- Modify: `anylabeling/resources/translations/zh_CN.qm`（由 Qt 工具生成）
- Modify: `anylabeling/views/labeling/label_widget.py:8031-8152`（仅在回归测试证明现有追加/路径防护不足时修改）
- Modify: `tests/test_auto_labeling/test_remote_server.py`
- Create/Modify: `tests/test_auto_labeling/test_locateanything.py`

**Interfaces:**
- Consumes: `requests.post` 响应、现有 `on_message` 和 `new_model_status`。
- Produces: LocateAnything 的不可信/失败响应变为空追加结果，不产出部分 Shape；成功时报告新增数量或“未找到匹配目标”。

- [ ] **Step 1: 写参数化失败测试**

为 LocateAnything 分别模拟 `requests.ConnectionError`、`requests.Timeout`、HTTP 400、HTTP 500、非 JSON、缺少 `data.shapes`、Shape 缺 `points`、非有限坐标、非矩形 Shape，以及成功响应中省略 `replace`。断言：

```python
assert result.shapes == []
assert result.replace is False
# 对成功但省略 replace 的合法矩形响应，仍断言 replace is False
# 连接/HTTP 错误调用 on_message，且消息不含 base64 图片
```

另在 `test_locateanything.py` 调用真实 `new_shapes_from_auto_labeling()` 或复用项目现有 LabelingWidget harness：预置 `old_shape`，分别传入空追加结果和含一个框的追加结果，断言旧 Shape 始终存在；用不同 `image_path` 的结果断言新旧 Shape 均不变化。若已有等价测试，直接引用并不新增重复 harness。

增加 `test_prediction_controls_disable_and_reenable`：向真实或轻量 Qt harness 依次发出 `prediction_started` 和 `prediction_finished`，断言 `button_send`、`button_run` 和模型/任务选择控件先禁用后恢复，防止重复点击。

- [ ] **Step 2: 运行测试确认新增防护失败**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_remote_server.py tests/test_auto_labeling/test_locateanything.py -v`

Expected: 新增校验测试 FAIL；已有追加/路径防护测试若 PASS，则不改 `label_widget.py`。

- [ ] **Step 3: 实现协议防御与反馈**

在 LocateAnything 的响应解析中先校验完整 Shape 列表，再构造结果；仅接受四点矩形和有限数值，失败时记录日志、调用 `on_message` 并返回 `AutoLabelingResult([], replace=False)`。其他远程模型保留现有兼容行为。

在 LocateAnything 的预测完成路径显示 `Added N annotation(s).` / `No matching objects found.`；在 `AutoLabelingWidget` 增加相应 `tr()` 文案，并同步 `zh_CN.ts`、编译 `zh_CN.qm`（按仓库现有 Qt 翻译流程），不手工编辑二进制翻译。

- [ ] **Step 4: 运行错误与结果处理回归测试**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling/test_remote_server.py tests/test_auto_labeling/test_remote_artifacts.py tests/test_auto_labeling/test_locateanything.py tests/test_labeling/test_relations.py -v`

Expected: PASS。

- [ ] **Step 5: 提交本任务**

```bash
git add anylabeling/services/auto_labeling/remote_server.py anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py tests/test_auto_labeling/test_remote_server.py tests/test_auto_labeling/test_locateanything.py anylabeling/resources/translations/zh_CN.ts anylabeling/resources/translations/zh_CN.qm
# 仅当本任务确实修改 label_widget.py 时添加它
git commit -m "fix(remote): make LocateAnything failures preserve annotations"
```

### Task 4: 准备手动启动的官方 Server 环境

**Files:**
- Modify: `examples/vision_foundation/locateanything/README.md:35-139`
- External configuration only: `X-AnyLabeling-Server/configs/models.yaml` 和 `configs/auto_labeling/locateanything.yaml`（不提交到本仓库）

**Interfaces:**
- Consumes: 官方 Server 的 `locateanything` 模型和 `grounding` 任务。
- Produces: 可通过 `http://127.0.0.1:8000/v1/models` 访问的本地服务；官方 `LocateAnythingWorker` 的最小真实推理记录。

- [ ] **Step 1: 确认源码与环境边界**

获取用户确认 X-AnyLabeling-Server 本地源码目录；若机器上不存在，取得用户同意后将官方 `https://github.com/CVHub520/X-AnyLabeling-Server` 克隆到新的空目录（建议 `D:\Project\2026\X-AnyLabeling-Server`），不嵌入本仓库。用 `D:\venvs\locateanything\Scripts\python.exe -I ...` 检查 CUDA、Transformers 和权重配置；不得在主 `.venv-cu13` 安装服务依赖。

- [ ] **Step 2: 安装 Server 的 LocateAnything 依赖**

在获得用户对环境修改的确认后，从 Server 受信源码目录使用专用 Python 安装该项目文档的 `[locateanything]` extra（包含 FastAPI/Uvicorn），不要用 `[all]`。运行导入检查：

Run: `D:\venvs\locateanything\Scripts\python.exe -I -c "import torch, transformers, fastapi, uvicorn; print(torch.cuda.is_available())"`

Expected: 导入成功且 CUDA 状态与目标 GPU 环境一致；若 False，停止真实 GPU 验收并先修复专用环境。

- [ ] **Step 3: 配置本地权重并执行直接推理冒烟测试**

在 Server 配置中启用 `locateanything`，设置 `model_path: D:\yoloModel\LocateAnything-3B\`、`task: grounding`、`max_image_size: 1024`、`max_new_tokens: 512`、`generation_mode: hybrid`。用官方 worker/Server 适配器对一张已知测试图执行一次 `grounding`，不走 HTTP；记录命令、耗时、原始输出和解析框数。失败时修复专用环境，不用 mock 结果代替。

- [ ] **Step 4: 手动启动服务并验证元数据**

Run（工作目录为 Server 根目录）: `D:\venvs\locateanything\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`

另用 `requests.get("http://127.0.0.1:8000/v1/models", timeout=30)` 验证返回 `locateanything` 和 `grounding`。不得使用 `0.0.0.0` 作为本机首版默认。

- [ ] **Step 5: 更新使用文档并提交**

在现有 README 保留其他任务的服务端说明，但新增醒目的“本工作流首版”小节：只选 Grounding、追加标注、禁用批量、默认回环地址、本机路径示例和许可证提示。只提交本仓库文档：

```bash
git add examples/vision_foundation/locateanything/README.md
git commit -m "docs: document local LocateAnything grounding setup"
```

### Task 5: 端到端验收与回归

**Files:**
- Modify: `examples/vision_foundation/locateanything/README.md`（仅记录已实际执行的验收结果）
- Verify: Tasks 1-4 的所有改动

**Interfaces:**
- Consumes: 运行中的本地 Server、当前 X-AnyLabeling 客户端、测试图片。
- Produces: 单图文本定位验收结果，以及完整相关测试报告；失败项如实保留为未完成。

- [ ] **Step 1: 启动当前客户端并完成正常路径**

打开一张包含多个匹配目标的非方形图片，选择 Remote-Server → LocateAnything → Grounding，输入 `"red aircraft"`（或图片实际目标英文短语），点击 Send。确认任务框不显示、保留切换不显示、UI 等待期间不重复提交，所有有效框落在对应目标上，标签等于完整提示文本，原图坐标正确。

- [ ] **Step 2: 验证追加、空结果与失败恢复**

预置并保存一个人工框后运行定位，确认它仍存在；使用不包含目标的提示，确认显示无结果且旧框不变。停止 Server 后再次运行，确认连接错误明确且旧框不变；重启后再次运行成功。确认结果只进入原请求图片，切换图片后旧请求结果不会污染当前图片。

- [ ] **Step 3: 验证首版边界**

确认 Auto Run/批量入口对 LocateAnything 给出“不支持当前任务批量处理”且不发起请求。确认界面没有 Detection、Pointing、Text Detection 或 R2 复核入口，没有自动保存标签文件。

- [ ] **Step 4: 运行相关测试套件**

Run: `.venv-cu13/Scripts/python.exe -m pytest tests/test_auto_labeling tests/test_labeling/test_relations.py tests/test_labeling/test_target_presence.py -v`

Expected: PASS；若存在与本次无关的既有失败，保留原始输出并与改动前基线比较，不宣称全部通过。

- [ ] **Step 5: 记录验收并提交文档**

仅将实际完成的命令、模型/环境版本、测试图类型和结果写入 README 的验收小节；失败或跳过项明确标记。提交：

```bash
git add examples/vision_foundation/locateanything/README.md
git commit -m "docs: record LocateAnything grounding verification"
```
