# Aircraft Tiered Auto Labeling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 FixedWing / MultRotor 独立图片交付“R7 主提案、R4 副提案、RF-DETR 复核、LocateAnything 最终双提示复核”的校准与分级自动标注流程，在保护人工标注的前提下逐步减少人工工作。

**Architecture:** 在现有 `Model` 接口下新增 `aircraft_cascade` 伪模型，内部串行调用检测器和本地 LocateAnything 服务，统一提案、匹配、路由与审计。首批新域始终全人工确认；离线评测器从自动快照与最终 JSON 生成 FN/FP、修正和阈值报告，只有通过冻结 holdout 的域策略才允许后续自动接受。

**Tech Stack:** Python 3.11、PyQt6、NumPy、SciPy、Pillow、ONNX Runtime GPU 1.26、Ultralytics 8.4.120、RF-DETR、现有 RemoteServer / LocateAnything HTTP 协议、pytest。

**Spec:** `docs/superpowers/specs/2026-12-02-aircraft-tiered-auto-labeling-design.md`

## Global Constraints

- 执行开始时调用 `superpowers:using-git-worktrees` 基于 `dev` 创建全新分支与隔离 worktree（如 `.worktrees/aircraft-cascade`），不得复用或修改已检出 `feat/locateanything-grounding` 的 `.worktrees/locateanything`，也不修改或清理当前 `dev` 工作区已有的 `.gitignore`、`.zcode/plans`、`environment.yml`、`NUL` 等状态。由于 `docs/superpowers/` 下本计划与设计规格在 `dev` 中尚未提交，创建新 worktree 后须先从主工作区绝对路径复制这两份文档至新 worktree（或始终按绝对路径读取），并在新 worktree 的 `.gitignore` 中同时保留 `.worktrees/` 与 `.smoke/`。
- 项目要求 Python `>=3.11`；应用测试统一运行：`conda run -n x-anylabeling python -m pytest <paths> -v`。
- YOLO 导出使用已验证的 `test_detect` Conda 环境；RF-DETR 使用 `D:\Project\2026\TrainUserYOLO\.venv-rfdetr\Scripts\python.exe`；LocateAnything 使用 `D:\venvs\locateanything\Scripts\python.exe`。
- 类别固定为 `0 = FixedWing`、`1 = MultRotor`；提示词固定为 `fixed-wing aircraft`、`multirotor drone`，不得新增目标类别。
- 权重固定为用户指定的 R7、R4 与 RF-DETR 目录；RF-DETR 同时导出 EMA / regular 供首批校准，选定后由策略记录权重哈希。
- 所有模型生成物写入新的 `D:\Project\2026\TrainUserYOLO\xanylabeling\aircraft_cascade_v1\`；脚本必须拒绝非空输出目录，不覆盖源权重、数据集或已有导出。大二进制和本机运行报告不提交 git。
- 新域首批所有图片均由人工确认；自动接受永远不等于 `checked=True`，`target_presence` 只由人工修改。
- 所有自动结果 `replace=False`；已有 `checked=True`、含非本流水线人工标注或人工编辑过（哈希不匹配）的 JSON 必须在**推理前**跳过（单图画布同样拒绝改写且不得把 `checked=True` 重置为 `False`）。
- 真实 FP/FN 只能由人工真值计算；生产分歧只能命名为 `suspected_fp`、`possible_fn`、`la_only_possible_fn`。
- LocateAnything 空响应不能删除框或确认空图；双类别同时命中不能确认类别；任何请求失败都进入 `verification_unavailable`；任一底层检测器的读图或推理异常都必须显式报错进入 `review_error`，严禁被底层适配器吞成空列表 `[]`。
- LocateAnything 服务仅允许 `127.0.0.1`（客户端初始化时强校验 `hostname == "127.0.0.1"`），不向外部服务发送图片，不在日志或报告中保存 base64 图片。
- 当前用途已确认为非营利；用途变为商业时必须停止使用 LocateAnything 并重新处理许可。
- 首版先跑通再优化；必须保留逐图原子提交、内容哈希、断点续跑和分阶段耗时，不提前实现复杂并发或缓存系统。
- 不修改 `review_status=pending/missed/false_positive` 的既有枚举语义；新增流程状态放入 `pipeline` 和 `Shape.other_data`。
- 每个任务先写失败测试再实现；提交只包含本任务文件，运行生成的权重、图片、JSONL 和临时文件不提交。

## Review Focus

1. **小目标 / 裁剪边界：** 极小框、贴边框和 LA 全裁剪退化响应不得借中心点规则误判通过；大框裁剪放大不得超过服务端 `max_image_size=1024` 导致二次缩放；由 Task 4 和 Task 9 的 `test_tiny_border_proposal_requires_valid_geometry` 与裁剪上限测试固定。
2. **同源重复与密集目标：** 同一来源多个框不能形成虚假的多模型一致，三源归并固定按 `r7 → r4 → rfdetr` 锚点优先级做确定性一对一匹配，不得重复消费 GT；由 Task 4、Task 7、Task 8 匹配测试固定。
3. **混合图片：** 一张图部分对象通过、部分对象歧义时保留全部有效候选，但整图不得自动导出；由 Task 10 的 `test_mixed_image_requires_human_before_export` 固定。
4. **过期域策略：** 相机、场景、分辨率或任一权重哈希变化都必须使稳定策略失效并回到校准；由 Task 3 和 Task 10 的域 / 权重失效测试固定。
5. **人工编辑、推理前跳过与迟到结果：** 批量推理前与单图应用前均检查 `checked=True` 及 shapes 规范化哈希，不匹配时禁止推理与覆盖（且不把单图 `checked=True` 冲成 `False`），幂等重跑原子替换同源旧候选而不重复追加；异步返回图片路径不匹配时不得写入当前图片；由 Task 5 和 Task 6 对应测试固定。

---

### Task 1: 建立隔离环境并整合 LocateAnything 安全客户端

**Files:**
- Copy into new worktree: `docs/superpowers/specs/2026-12-02-aircraft-tiered-auto-labeling-design.md`, `docs/superpowers/plans/2026-12-02-aircraft-tiered-auto-labeling.md`
- Modify through merge: `.gitignore`
- Modify through merge: `anylabeling/services/auto_labeling/remote_server.py`
- Modify through merge: `anylabeling/services/auto_labeling/types.py`
- Modify through merge: `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py`
- Modify through merge: `anylabeling/resources/translations/zh_CN.ts` 及生成资源
- Existing tests: `tests/test_auto_labeling/test_locateanything*.py`, `test_remote_server.py`

**Interfaces:**
- Consumes: 当前 `dev`（`61959564`）及其超集分支 `feat/locateanything-grounding` 的 9 个提交。
- Produces: 隔离 worktree 分支（含设计规格与本计划文档）、同时忽略 `.worktrees/` 与 `.smoke/` 的 `.gitignore`，以及后续 Task 9 可复用的 `RemoteServer.predict_shapes(image, image_path=None, text_prompt=...)`、LocateAnything 强制 `replace=False`、失败结果 `.failed=True` 和严格 Shape 校验。

- [ ] **Step 1: 用 worktree 技能创建新分支隔离环境、同步设计计划文档并运行基线**

基于 `dev` 创建全新分支（如 `feat/aircraft-tiered-auto-labeling`）和独立 worktree（不动已存在的 `.worktrees/locateanything` 和 `dev` 工作区）。将 `D:/Project/2026/X-AnyLabeling/docs/superpowers/` 下本特性对应的 spec 与 plan 复制到新 worktree 对应路径，保证相对路径可读。

Run:

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_remote_server.py tests/test_auto_labeling/test_batch_range.py -v
```

Expected: PASS；若基线失败，记录并先区分既有失败与本任务回归，不修改无关代码。

- [ ] **Step 2: 非交互集成功能分支并补齐 `.gitignore`**

```bash
git merge --no-ff --no-commit feat/locateanything-grounding
```

合并后确认 `.gitignore` 同时包含 `.worktrees/` 与 `.smoke/`（防止嵌套 worktree 污染 `git status`）；保留 `dev` 已移除 `target_presence` 门禁的决定，不恢复旧拦截；若涉及翻译 `.ts` 与资源冲突，以源码为准按项目既有生成流程重建，不手工编辑生成文件。

- [ ] **Step 3: 运行 LocateAnything 与远程模型回归测试**

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_locateanything.py tests/test_auto_labeling/test_locateanything_failures.py tests/test_auto_labeling/test_locateanything_protocol.py tests/test_auto_labeling/test_locateanything_review.py tests/test_auto_labeling/test_remote_server.py -v
```

Expected: 全部 PASS；空提示、连接失败、超时、非法响应均不覆盖已有标注。

- [ ] **Step 4: 提交安全客户端整合与设计计划文档**

```bash
git add .gitignore docs/superpowers/specs/2026-12-02-aircraft-tiered-auto-labeling-design.md docs/superpowers/plans/2026-12-02-aircraft-tiered-auto-labeling.md anylabeling tests/test_auto_labeling examples/vision_foundation/locateanything
git commit -m "feat(auto_labeling): integrate safe LocateAnything grounding"
```

### Task 2: 导出指定权重并验证 ONNX 一致性

**Files:**
- Create: `tools/aircraft/export_yolo.py`
- Create: `tools/aircraft/export_rfdetr.py`
- Create: `tools/aircraft/check_onnx_parity.py`
- Test: `tests/test_auto_labeling/test_aircraft_export.py`
- Create locally, not in git: `D:\Project\2026\TrainUserYOLO\xanylabeling\aircraft_cascade_v1\*.onnx`, `asset_manifest.json`, 子模型 YAML

**Interfaces:**
- Consumes: 用户指定的 `.pt/.pth`，固定输入 R7=1280、R4=1920、RF-DETR=704、两类。
- Produces: `export_yolo(weights: Path, imgsz: int, output: Path) -> Path`、`export_rfdetr(checkpoint: Path, resolution: int, num_classes: int, output: Path) -> Path`、`write_asset_manifest(records: Sequence[AssetRecord], output: Path) -> None`；所有函数拒绝覆盖已有输出，并在 `AssetRecord` 记录 `onnx_input_dtype="float32"`、输出 logit 维度与经验证的 `class_id_map: dict[int, str]`。

- [ ] **Step 1: 写导出安全与 manifest 失败测试**

```python
def test_export_refuses_existing_output(tmp_path):
    output = tmp_path / "model.onnx"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export_yolo(Path("unused.pt"), 1280, output)
```

另覆盖：输出父目录不存在时创建、权重 SHA256 写入 manifest、R7/R4 输入尺寸写入、RF-DETR 导出显式传入 `trust_checkpoint=True`、`fp16=False`（兼容 `anylabeling` 的 `float32` 预处理）与 `shape=(704, 704)`；真实权重在单元测试中 mock。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_export.py -v`  
Expected: FAIL，导出模块尚不存在。

- [ ] **Step 3: 实现最小导出包装器**

`export_yolo.py` 调用已安装 Ultralytics `YOLO(weights).export(...)`，通过临时目录生成再原子移动到明确 `--output`（绝不覆盖源 `.pt` 同目录已有文件或非空目标文件）；`export_rfdetr.py` 调用 `RFDETRLarge(pretrain_weights=str(checkpoint), resolution=resolution, num_classes=num_classes, trust_checkpoint=True)`，导出时强制 `fp16=False, shape=(resolution, resolution), output_dir=tmp_dir` 再移动到 `--output`。Ultralytics / RF-DETR 均在导出函数内延迟导入，保证应用测试环境不需要安装训练依赖。`check_onnx_parity.py` 对同一图片分别运行原生 PyTorch 与 `float32` ONNX Runtime 路径，核查 RF-DETR 3 维 `class_embed` 输出索引（`0/1/2`）与 `FixedWing/MultRotor` 的精确对应关系及非目标背景索引，写入子模型 YAML 的 `class_id_map` 与 `asset_manifest.json`，不修改源数据。

- [ ] **Step 4: 运行单元测试并真实导出四个资产**

Run:

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_export.py -v
conda run -n test_detect python tools/aircraft/export_yolo.py --weights "D:/Project/2026/TrainUserYOLO/runs/yolo11s_aircraft1121fpfn_r7_1280_650ep/weights/best.pt" --imgsz 1280 --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/r7_1280.onnx"
conda run -n test_detect python tools/aircraft/export_yolo.py --weights "D:/Project/2026/TrainUserYOLO/runs/yolo11l_aircraft1105ext2_r4_1920_330ep/weights/best.pt" --imgsz 1920 --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/r4_1920.onnx"
"D:/Project/2026/TrainUserYOLO/.venv-rfdetr/Scripts/python.exe" tools/aircraft/export_rfdetr.py --checkpoint "D:/Project/2026/TrainUserYOLO/runs/rfdetr_l_aircraft1121fpfn_704_100ep_b8/checkpoint_best_ema.pth" --resolution 704 --num-classes 2 --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/rfdetr_ema_704.onnx"
"D:/Project/2026/TrainUserYOLO/.venv-rfdetr/Scripts/python.exe" tools/aircraft/export_rfdetr.py --checkpoint "D:/Project/2026/TrainUserYOLO/runs/rfdetr_l_aircraft1121fpfn_704_100ep_b8/checkpoint_best_regular.pth" --resolution 704 --num-classes 2 --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/rfdetr_regular_704.onnx"
```

Expected: 四个 ONNX 均通过 `onnx.checker` 且输入类型为 `tensor(float)`（float32），manifest 中源权重、ONNX 哈希、`class_id_map` 和环境版本齐全；已存在输出时停止而不是覆盖。

- [ ] **Step 5: 在固定历史样本上做 parity 验收**

从现有 val 只选择用于导出一致性的固定样本，不用这些结果调生产阈值。运行 `check_onnx_parity.py` 分别验证 R7、R4、EMA、regular；预期候选类别一致，稳定匹配框平均坐标差不超过 1 px。确认 RF-DETR 3 维 logit 输出中的有效类别索引与背景索引已准确写入子配置 `class_id_map`，不存在越界或 0/1 错位后再进入后续任务。

- [ ] **Step 6: 提交工具，不提交模型资产**

```bash
git add tools/aircraft tests/test_auto_labeling/test_aircraft_export.py
git commit -m "feat(aircraft): add reproducible detector export checks"
```

### Task 3: 域 Manifest、图片身份与追加式审计

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/__init__.py`
- Create: `anylabeling/services/auto_labeling/aircraft/domain.py`
- Create: `anylabeling/services/auto_labeling/aircraft/audit.py`
- Test: `tests/test_auto_labeling/test_aircraft_domain.py`
- Test: `tests/test_auto_labeling/test_aircraft_audit.py`

**Interfaces:**
- Produces:
  - `DomainManifest(camera_id: str, scene_id: str, batch_id: str)`
  - `ImageContext(image_path: Path, domain_id: str, batch_id: str, width: int, height: int, sha256: str)`
  - `load_domain_manifest(image_root: Path, configured_path: Path | None) -> DomainManifest | None`
  - `build_image_context(image_path: Path, manifest: DomainManifest | None) -> ImageContext`
  - `AuditWriter.create(run_root: Path, config: dict) -> AuditWriter`，以及 `append(event: str, record: dict) -> None`。
- `domain_id` 采用可读的 `{camera_id}:{scene_id}:{width}x{height}`；`batch_id` 不进入域键。
- `decisions.jsonl` 每条已应用图片的记录同时内嵌不可变的 `emitted_shapes`（含 `proposal_id`、选定坐标与 `label`）和 `source_shapes_hash` 作为人工编辑前的 `before` 快照，供 Task 7 离线评测对比；被推理前跳过的图片同样追加 `skipped_human_locked` 审计记录。

- [ ] **Step 1: 写域识别、哈希与审计失败测试**

```python
def test_domain_changes_with_resolution(tmp_path):
    assert build_context("cam-a", "roof", 1920, 1080).domain_id != \
        build_context("cam-a", "roof", 1280, 720).domain_id
```

覆盖：默认读取 `xanylabeling_domain.json`、外部 manifest、缺失/非法字段返回未知域、同图哈希稳定、图片变化哈希变化、`AuditWriter.create` 拒绝非空运行目录、JSONL 追加不重写历史、`decisions` 快照可完整还原 `emitted_shapes`、日志值含 `data:image` 时抛出 `ValueError`。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_domain.py tests/test_auto_labeling/test_aircraft_audit.py -v`  
Expected: FAIL，模块尚不存在。

- [ ] **Step 3: 实现 domain.py 与 audit.py**

使用 Pillow 只读图片尺寸，使用分块 SHA256 读取图片；manifest 用 `json.loads` 严格校验非空字符串。审计事件只允许 `proposals/verifications/decisions/corrections` 等固定文件名，写一行 flush 一行，不记录图片内容。

- [ ] **Step 4: 运行测试确认通过**

Expected: 全部 PASS，包括未知域与审计目录非空保护。

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft tests/test_auto_labeling/test_aircraft_domain.py tests/test_auto_labeling/test_aircraft_audit.py
git commit -m "feat(aircraft): add domain identity and audit events"
```

### Task 4: 统一 Proposal 与一对一跨模型匹配

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/proposals.py`
- Test: `tests/test_auto_labeling/test_aircraft_proposals.py`

**Interfaces:**
- Produces:
  - `Proposal(proposal_id: str, source: str, label: str, score: float | None, xyxy: tuple[float, float, float, float], weight_hash: str, input_size: int)`
  - `Proposal.from_xyxy(proposal_id: str, source: str, label: str, score: float | None, xyxy: tuple[float, ...], weight_hash: str, input_size: int) -> Proposal`，集中执行有限数值、正向框和边界校验。
  - `MatchingConfig(iou_thresholds: dict[str, float], centre_pads: dict[str, float])`
  - `ProposalCluster(cluster_id: str, proposals: tuple[Proposal, ...], relation: str)`
  - `size_bucket(xyxy: tuple[float, ...]) -> str`，基于短边 `s = min(x2 - x1, y2 - y1)`，采用与既有脚本一致的半开区间：`s < 15` → `"<15"`、`15 <= s < 30` → `"15-30"`、`30 <= s < 60` → `"30-60"`、`s >= 60` → `">60"`。
  - `match_sources(proposals: Sequence[Proposal], config: MatchingConfig, source_priority: Sequence[str] = ("r7", "r4", "rfdetr")) -> list[ProposalCluster]`。

- [ ] **Step 1: 写匹配与非法几何失败测试**

覆盖：同框异类被匹配为 `class_conflict`、位置偏差为 `localization_conflict`、单源为 `r7_only/r4_only/rfdetr_only`、每来源每簇最多一个 Proposal、密集目标一对一分配、三源按 `r7 → r4 → rfdetr` 锚点优先级归并顺序确定性（输入打乱不影响结果）、`15.0 / 30.0 / 60.0` 精确分桶边界、NaN/反向框被拒绝。

```python
def test_tiny_border_proposal_requires_valid_geometry():
    assert size_bucket((0.0, 0.0, 10.0, 8.0)) == "<15"
    assert size_bucket((0.0, 0.0, 20.0, 15.0)) == "15-30"
    with pytest.raises(ValueError):
        Proposal.from_xyxy("p", "r7", "FixedWing", .9,
                           (float("nan"), 0, 10, 10), "hash", 1280)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_proposals.py -v`  
Expected: FAIL。

- [ ] **Step 3: 实现匹配**

使用现有 SciPy `linear_sum_assignment` 按 `source_priority`（固定 `r7 → r4 → rfdetr`）依次做二部图一对一位置匹配，每次以簇内最高优先级来源框作为几何锚点；代价矩阵同时包含校准后的 IoU 与中心条件。先生成类别无关簇，再计算 `agree/class_conflict/localization_conflict/<source>_only`；不平均不同模型的 confidence。

- [ ] **Step 4: 运行测试确认通过**

Expected: 所有匹配、三源顺序确定性、尺寸边界和非法输入测试 PASS。

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft/proposals.py tests/test_auto_labeling/test_aircraft_proposals.py
git commit -m "feat(aircraft): match independent detector proposals"
```

### Task 5: 决策契约与双 YOLO `aircraft_cascade` 伪模型

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/contracts.py`
- Create: `anylabeling/services/auto_labeling/aircraft/detectors.py`
- Create: `anylabeling/services/auto_labeling/aircraft/model.py`
- Create: `examples/aircraft/aircraft_cascade.yaml`
- Modify: `anylabeling/services/auto_labeling/model_manager.py` 的 `_get_model_class`
- Modify: `anylabeling/services/auto_labeling/__init__.py` 的 `_CUSTOM_MODELS`
- Modify: `anylabeling/services/auto_labeling/types.py` 的 `AutoLabelingResult`
- Test: `tests/test_auto_labeling/test_aircraft_model.py`
- Test: `tests/test_auto_labeling/test_model_manager_loading.py`

**Interfaces:**
- Consumes: Task 2 子模型 ONNX/YAML、Task 3 `ImageContext/AuditWriter`、Task 4 `Proposal/match_sources`。
- Produces:
  - `ObjectDecision(proposal_id: str, acceptance_tier: str, reason: str, auto_exportable: bool)`、`ImageDecision(image_route: str, review_required: bool, auto_exportable: bool, objects: tuple[ObjectDecision, ...])`（前置定义稳定的决策与 `pipeline` 元数据 schema，供 Task 6/8/9/10 统一消费，避免后续推翻重写）。
  - `DetectorExecutionError(RuntimeError)`、`DetectorPort.predict(image: QImage, filename: str) -> list[Proposal]` 与 `unload() -> None`。
  - `AircraftCascade(Model).predict_shapes(image, filename=None) -> AutoLabelingResult`，以及轻量只读钩子 `get_batch_run_summary(image_files: Sequence[str]) -> str`、`should_skip_existing_label(label_data: dict) -> bool`。
  - `AutoLabelingResult(..., image_metadata: dict | None = None)`，新参数放末尾，保持旧调用兼容。
- 首阶段处于校准路径：返回 R7/R4 候选，`replace=False`、`image_path=filename`；有候选时 `image_route="review_required"`，无候选时 `image_route="review_no_detection"`，异常时 `image_route="review_error"` 且 `result.failed=True`；此时尚不能自动接受。

- [ ] **Step 1: 写伪模型与异常显式暴露失败测试**

使用 fake Detector，不需要 GPU。断言 R7 先运行、R4 后运行；默认 `replace=False`；Shape 为四顶点 rectangle；原始分数保留在 `source_scores`；旧 `AutoLabelingResult` 位置参数行为不变。

```python
def test_stale_async_result_is_tagged_with_source_path(cascade, qimage):
    result = cascade.predict_shapes(qimage, "old.png")
    assert result.image_path == "old.png"
    assert result.replace is False
```

另覆盖：缺 filename、图片路径不可读或底层图像解码失败均抛出 `DetectorExecutionError` 并转为 `image_route="review_error"`（严禁被 `YOLO.predict_shapes` 的 `except: return []` 静默吞成无检出）；取消事件在模型间停止新推理；任一检测器失败不生成部分可信结果；重复源 ID 配置被拒绝。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_model.py -v`  
Expected: FAIL，模型类型未注册。

- [ ] **Step 3: 实现决策契约、Detector 适配器与伪模型**

在 `DetectorPort` 调用 `YOLO11` 前显式验证 `image` / `filename` 可读性与推理会话状态，捕获异常统一包装为 `DetectorExecutionError`，防止底层静默返回 `[]`。`AircraftCascade` 串行懒加载 R7/R4，匹配后生成 `ObjectDecision/ImageDecision` 与 Shape，将 `emitted_shapes` 快照写入 `decisions.jsonl`；`Meta.widgets=["button_run"]`，不提供会改成覆盖模式的 preserve 控件。`examples/aircraft/aircraft_cascade.yaml` 使用占位路径模板，本机真实路径由外部配置指定，仓库不提交本机 JSONL。

- [ ] **Step 4: 注册模型并运行单元 / 管理器回归**

Run:

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_model.py tests/test_auto_labeling/test_model_manager_loading.py -v
```

Expected: PASS，只有选择 `aircraft_cascade` 时才导入其实现。

- [ ] **Step 5: 真实双 YOLO 冒烟**

在 5 张固定历史图片上加载真实 R7/R4 ONNX，确认 GPU 串行、无 OOM、类别只有 FixedWing/MultRotor、`replace=False`，并把耗时写入运行报告。该冒烟只验证执行，不调整阈值。

- [ ] **Step 6: 提交**

```bash
git add anylabeling/services/auto_labeling examples/aircraft tests/test_auto_labeling/test_aircraft_model.py tests/test_auto_labeling/test_model_manager_loading.py
git commit -m "feat(aircraft): add dual YOLO calibration pipeline"
```

### Task 6: 安全持久化、推理前跳过与复核队列

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/persistence.py`
- Modify: `anylabeling/views/labeling/utils/batch.py`（含 `BatchRangeDialog` 只读摘要渲染、`BatchProcessingThread.run` 推理前预检跳过、`save_auto_labeling_result` 原子合并）
- Modify: `anylabeling/views/labeling/label_widget.py` 的 `new_shapes_from_auto_labeling` 单图应用与 `other_data["pipeline"]` 同步路径
- Modify: `anylabeling/views/labeling/utils/file_search.py`
- Test: `tests/test_auto_labeling/test_aircraft_persistence.py`
- Modify: `tests/test_utils/test_file_search.py`（直接扩展既有搜索测试，不在 `tests/test_auto_labeling/` 新建同名模块）

**Interfaces:**
- Produces:
  - `canonical_shapes_hash(shapes: Sequence[dict]) -> str`：固定提取每个 shape 的 `(label, shape_type, round_points_3dp, group_id, difficult, description, review_status, other_data.get("proposal_id"))` 后按稳定排序 `json.dumps(..., sort_keys=True)` 计算 SHA256，既免疫 `LabelFile` 常规浮点序列化噪声，又保证人工改框、改类、增删或修改 `review_status` 均触发哈希失效。
  - `pipeline_rerun_allowed(label_data: dict) -> bool`
  - `merge_pipeline_result(label_data: dict, result: AutoLabelingResult) -> dict`
  - 图片顶层 `pipeline={image_route, review_required, domain_id, pipeline_run_id, source_shapes_hash}`。
  - 文件搜索 `pipeline::review_required|auto_accept|review_no_detection|review_error`。
  - Auto Run 范围确认页通过 `model.get_batch_run_summary(selected_images)` 可选钩子展示只读摘要（manifest 路径、`domain_id` 或多分辨率回退提示、“校准 / 稳定”模式），不把 `aircraft_cascade` 业务解析硬编码进 `batch.py`；未知域只显示校准，无 UI 切换绕过入口。

- [ ] **Step 1: 写推理前跳过、单图保护、哈希和原子保存失败测试**

```python
def test_human_edit_blocks_pipeline_rerun(label_data, result):
    before = merge_pipeline_result(label_data, result)
    before["shapes"][0]["points"][0][0] += 3
    assert pipeline_rerun_allowed(before) is False
```

覆盖：`checked=True` 永不重写且单图点 Run 不会把 `checked=True` 冲回 `False`、人工把某框 `review_status` 改为 `false_positive` 后阻止重跑、非 pipeline 人工 JSON 在批量 `predict_shapes` **调用前**即跳过并记录 `skipped_human_locked`、单图幂等重跑替换同源旧 pipeline shapes 而非翻倍 `extend`、单图应用同步写入 `self.other_data["pipeline"]`、自动保存保持 `checked=False` 和原 `target_presence`、保存异常不留下半份 JSON、无检出与 `result.failed=True` 不虚构 Shape、迟到 `image_path` 不匹配时不应用结果、Auto Run 摘要在缺失 manifest 或多分辨率混批时显示校准模式。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_persistence.py tests/test_utils/test_file_search.py -v`  
Expected: 新测试 FAIL。

- [ ] **Step 3: 实现统一合并与预检 helper 并接入单图 / 批量**

单图与批量共用 `pipeline_rerun_allowed` 与 `merge_pipeline_result`，不得各自维护两套哈希规则。`BatchProcessingThread.run` 对声明了 `should_skip_existing_label` 的模型在推理前预读标签文件，禁止重跑时跳过推理并记审计；允许写入时复用 `LabelFile` 的临时文件 + `os.replace` 语义，其他既有模型行为保持不变。单图 `new_shapes_from_auto_labeling` 识别含 `image_metadata["pipeline"]` 的结果时执行同套预检与幂等替换，并更新 `self.other_data["pipeline"]`。文件搜索按顶层 `pipeline.image_route/review_required` 过滤，现有 `review::pending` 不变。

- [ ] **Step 4: 运行持久化及相关回归**

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_persistence.py tests/test_utils/test_file_search.py tests/test_auto_labeling/test_batch_range.py tests/test_auto_labeling/test_interaction_reset.py -v
```

Expected: PASS；人工 shapes、描述、tags、`checked=True` 和 `target_presence` 均不丢。

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft/persistence.py anylabeling/views/labeling tests/test_auto_labeling/test_aircraft_persistence.py tests/test_utils/test_file_search.py
git commit -m "feat(aircraft): preserve human edits and route reviews"
```

### Task 7: 离线修正 Diff、FN/FP 评测与首批划分

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/evaluation.py`
- Create: `tools/aircraft/evaluate_run.py`
- Test: `tests/test_auto_labeling/test_aircraft_evaluation.py`

**Interfaces:**
- Consumes: `run_dir/decisions.jsonl` 中的不可变 `emitted_shapes` 自动快照、`run_dir/proposals.jsonl` 各模型原始提案、最终 `checked=True` 原生 JSON、Task 4 Proposal。
- Produces:
  - `diff_annotations(before: dict, after: dict) -> list[Correction]`
  - `match_ground_truth(predictions: Sequence[Proposal], truth: Sequence[Proposal], iou_threshold: float) -> DetectionMetrics`
  - `split_first_batch(records: Sequence[HumanRecord], holdout_fraction: float = 0.25, seed: int = 20261202) -> SplitManifest`
  - `evaluate_run(run_dir: Path, label_root: Path, output: Path) -> EvaluationReport`
- 输出 `corrections.jsonl`、`metrics.json`、冻结的 `split_manifest.json`；人工耗时从外部 A/B 计时 CSV 读取，不增加编辑器监控钩子。

- [ ] **Step 1: 写修正与真实 FN/FP 失败测试**

覆盖：从 `decisions.jsonl` 的 `emitted_shapes` 还原 `before` 并与人工编辑后的 `label_root/*.json`（`after`）对比，准确识别新增=human add / 对原输出 FN、删除=human delete / 对原输出 FP、改框、改类、确认空图；同时用 `proposals.jsonl` 分别评测 R7/R4/RF-DETR 单模型真实 FN/FP；`proposal_id` 优先匹配，缺失时才用一对一 IoU；无预测时 precision 为 `None` 而非误导性的 1；GT 不能被两个预测重复消费。

```python
def test_mixed_class_and_localization_errors_are_counted_once():
    metrics = match_ground_truth([pred_a, pred_b], [gt_a, gt_b], .5)
    assert metrics.tp + metrics.fp == 2
    assert metrics.tp + metrics.fn == 2
```

另覆盖：按域、分辨率、类别和四个尺寸桶输出；IoU 0.5/0.75 分开；calibration/holdout 图片哈希零交集；空图与稀有类分层不足时明确标记，不静默随机凑数。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_evaluation.py -v`  
Expected: FAIL。

- [ ] **Step 3: 实现离线 diff 与评测器**

`evaluate_run` 按 `(image_sha256, pipeline_run_id)` 关联 `decisions.jsonl` 中的 `emitted_shapes` 快照与最终 `checked=True` JSON 生成修正日志（保留前后框、类别、来源和 run ID），并对各模型原始提案做一对一 GT 匹配计算指标。`split_first_batch` 只处理人工已确认记录，写出后拒绝覆盖；`evaluate_run` 不修改原始 TrainUserYOLO。

- [ ] **Step 4: 运行测试并生成首份历史基线报告**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_evaluation.py -v`  
Expected: PASS。随后对 Task 5 的固定历史冒烟结果生成基线，仅用于验证报告字段和 FN/FP 计算，不用于宣称新域质量。

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft/evaluation.py tools/aircraft/evaluate_run.py tests/test_auto_labeling/test_aircraft_evaluation.py
git commit -m "feat(aircraft): measure corrections and detection errors"
```

### Task 8: RF-DETR 按需复核与候选并集

**Files:**
- Modify: `anylabeling/services/auto_labeling/aircraft/detectors.py`
- Modify: `anylabeling/services/auto_labeling/aircraft/model.py`
- Create: `anylabeling/services/auto_labeling/aircraft/triggers.py`
- Modify: `examples/aircraft/aircraft_cascade.yaml`
- Test: `tests/test_auto_labeling/test_aircraft_rfdetr.py`

**Interfaces:**
- Produces:
  - `TriggerPolicy(calibration: bool, review_small_objects: bool, review_low_margin: bool, audit_rate: float = 0.05, audit_seed: int = 20261202)`
  - `is_audit_selected(policy_id: str, seed: int, image_sha256: str, rate: float) -> bool`：基于 `sha256(f"{policy_id}:{seed}:{image_sha256}")` 的确定性哈希分桶，保证断点续跑与单图重跑的审计命中结果严格幂等，并与 Task 10 共用。
  - `should_run_rfdetr(clusters: Sequence[ProposalCluster], policy: TriggerPolicy | None, audit_selected: bool) -> bool` 与 `merge_detector_evidence(...)`；Task 10 的 `DomainPolicy` 内嵌同一 `TriggerPolicy`。
- 校准模式所有图片运行 RF-DETR；稳定模式仅在 YOLO 冲突、单源、无 YOLO 候选、小目标 / 低余量规则或确定性审计命中时运行。

- [ ] **Step 1: 写触发、3 维类别头映射、补检与失败测试**

参数化覆盖 `agree/class_conflict/localization_conflict/r7_only/r4_only/no_yolo_candidate`；校准模式必须全运行，稳定一致且未抽审时不运行。RF 检出的新框进入并集并标为其他模型的 `possible_fn`，不能多数票删除 YOLO 单源候选。

```python
def test_rfdetr_failure_prevents_auto_accept(cascade, qimage, rfdetr_failure):
    result = cascade.predict_shapes(qimage, "frame.png")
    assert result.image_metadata["pipeline"]["image_route"] == "review_error"
```

另覆盖：RF 3 维 logit 输出按子配置 `class_id_map` 精确映射 `FixedWing/MultRotor` 并安全过滤未映射的背景索引（严禁 `IndexError/KeyError`）、图片不可读或仅传入内存 `QImage` 时显式校验/回退而非被 `RFDETR.predict_shapes` 的 `except: return []` 吞成无检出、`is_audit_selected` 与遍历顺序无关、EMA/regular 权重哈希被报告且切换权重后不会沿用旧报告。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_rfdetr.py -v`  
Expected: FAIL。

- [ ] **Step 3: 实现触发器与 RF-DETR 适配**

封装 RF-DETR ONNX 推理（支持有效 `image_path` 及内存 `QImage` 转 PIL Image，读图或 ORT 失败一律抛 `DetectorExecutionError`），使用 Task 2 验证过的 `class_id_map` 过滤背景索引并映射两类标签，不做全局 DETR NMS；通过 Task 4 的 `r7 → r4 → rfdetr` 确定性一对一匹配合并三个来源。子模型仍串行懒加载，失败时保留原始审计并转 `review_error`。

- [ ] **Step 4: 运行测试与真实三模型冒烟**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_rfdetr.py tests/test_auto_labeling/test_aircraft_model.py -v`  
Expected: PASS。真实冒烟分别跑 EMA / regular，记录每图 RF 时间、显存峰值、候选数和类别，不选择“多数票正确”。

- [ ] **Step 5: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft examples/aircraft tests/test_auto_labeling/test_aircraft_rfdetr.py
git commit -m "feat(aircraft): add targeted RF-DETR review"
```

### Task 9: LocateAnything 裁剪双提示与 FN/FP 复核

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/locate_verifier.py`
- Modify: `anylabeling/services/auto_labeling/aircraft/model.py`
- Modify: `anylabeling/services/auto_labeling/remote_server.py` 仅提取可复用调用所需的最小接口
- Test: `tests/test_auto_labeling/test_aircraft_locate_verifier.py`
- Existing tests: `tests/test_auto_labeling/test_locateanything*.py`

**Interfaces:**
- Produces:
  - `CropConfig(factor=2.5, min_side=128, upscale=4.0, max_upscaled_side=1024, degenerate_fraction=0.90)`：小框按 `4x` 放大提升子像素坐标精度，大框放大后长边钳制在 `1024` 以匹配服务端 `max_image_size=1024`，避免无效放大触发服务端二次缩放与高耗时 prefill。
  - `PromptEvidence(prompt: str, response_status: str, passed: bool, best_iou: float | None, centre_ok: bool, boxes: tuple)`，其中 `response_status` 区分 `ok/empty/invalid/failed`。
  - `LocateVerdict(status: str, expected_evidence: PromptEvidence, alternate_evidence: PromptEvidence, refined_xyxy: tuple | None)`
  - `LocateVerifier.verify(image: QImage, proposal: Proposal) -> LocateVerdict`
  - `LocateVerifier.full_image_candidates(image: QImage, image_sha256: str) -> list[Proposal]`
- `LocateVerifier` 持有私有独立 `RemoteServer` 实例（不共享全局 UI 可变状态）：初始化时强校验 `urllib.parse.urlparse(server_url).hostname == "127.0.0.1"`（非 `127.0.0.1` 立即抛 `ValueError`），显式调用 `set_model_id("locateanything")` 与 `set_task("grounding")` 以激活 `_is_locateanything()`、四点矩形有限值校验和 `replace=False`，默认 `timeout=180` 秒覆盖首次冷启动；调用 `predict_shapes(crop_qimage, image_path=None, text_prompt=prompt)`，不得发送原图路径让服务端读盘，不新建第二套 HTTP 协议。

- [ ] **Step 1: 写完整双提示判定矩阵与客户端安全约束失败测试**

参数化断言：预期类通过 + 另一类不通过=`supported`；相反=`la_class_conflict`；双通过=`la_class_ambiguous`；双不通过=`suspected_fp/la_localization_conflict`；任一请求 `.failed=True`=`verification_unavailable`。双提示返回相同框必须判歧义。

```python
def test_tiny_border_proposal_requires_valid_geometry(verifier, border_qimage):
    verdict = verifier.verify(border_qimage, tiny_border_proposal)
    assert verdict.status != "supported"
    assert all(math.isfinite(v) for v in verdict.refined_xyxy or (0, 0, 0, 0))
```

另覆盖：非 `127.0.0.1` 的 `server_url`（含 `localhost` 或外部域名 / 环境变量注入）初始化即抛 `ValueError`、内部客户端已激活 `model="locateanything"` 与 `current_task="grounding"`、2.5x 扩边被图片边界钳制、小框 4x 放大与大框 `max_upscaled_side=1024` 钳制后坐标均正确映射回原图、覆盖 90% 裁剪的退化框被过滤、空响应不删框、失败请求不会自动重复提交、人工重试沿用同一 `proposal_id`、报告不含 base64、LA-only 框 `acceptance_tier=review_rescue` 且 `source=la_full`。

- [ ] **Step 2: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_locate_verifier.py -v`  
Expected: FAIL。

- [ ] **Step 3: 实现裁剪、双提示与全图补召回**

每个候选按 FixedWing / MultRotor 顺序各调用一次；启动或首次连接时记录服务端模型配置摘要到运行 `manifest.json`。几何通过条件从策略读取；首版无策略时永远只能进入校准 / 人工复核。三个检测器均无候选时才执行两次全图查询，LA-only 结果不进入自动接受。

- [ ] **Step 4: 运行 verifier 与原 LocateAnything 回归**

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_locate_verifier.py tests/test_auto_labeling/test_locateanything.py tests/test_auto_labeling/test_locateanything_failures.py tests/test_auto_labeling/test_locateanything_protocol.py -v
```

Expected: PASS；连接失败与真实空响应仍严格区分。

- [ ] **Step 5: 本机真实 LA 小规模验收**

仅绑定 `127.0.0.1` 启动既有服务，对至少 10 个人工框和 10 个无目标 / 误报候选执行双提示；记录每类非对称率、双命中率、空响应率、单查询耗时和显存峰值。另用 `evaluate_run.py` 比较 `r7` 与 `la_refined` 框，未改善 IoU 的分层保持 `box_source=r7`，历史尺寸补偿系数不得直接启用。

- [ ] **Step 6: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft anylabeling/services/auto_labeling/remote_server.py tests/test_auto_labeling/test_aircraft_locate_verifier.py
git commit -m "feat(aircraft): verify classes and boxes with LocateAnything"
```

### Task 10: 域策略、受控自动接受与训练导出

**Files:**
- Create: `anylabeling/services/auto_labeling/aircraft/policy.py`
- Create: `anylabeling/services/auto_labeling/aircraft/router.py`
- Create: `tools/aircraft/calibrate_policy.py`
- Create: `tools/aircraft/export_training.py`
- Modify: `anylabeling/services/auto_labeling/aircraft/model.py`
- Test: `tests/test_auto_labeling/test_aircraft_policy.py`
- Test: `tests/test_auto_labeling/test_aircraft_router.py`
- Test: `tests/test_auto_labeling/test_aircraft_training_export.py`

**Interfaces:**
- Consumes: Task 5 `ObjectDecision/ImageDecision`（`contracts.py`）、Task 7 `EvaluationReport`、Task 8 `TriggerPolicy/is_audit_selected`。
- Produces:
  - `DomainPolicy`：域键、全部权重哈希、Task 8 `TriggerPolicy`、提案阈值、匹配阈值、LA 几何门禁、box_source、最小精度 `0.98`、每层最小支持数 `min_support=50`、样本量、holdout 指标、`released`。
  - `fit_policy(calibration: EvaluationReport, min_precision: float = 0.98) -> CandidatePolicy`
  - `freeze_policy(candidate: CandidatePolicy, holdout: EvaluationReport) -> DomainPolicy`
  - `load_released_policy(context: ImageContext, weight_hashes: dict[str, str]) -> DomainPolicy | None`
  - `route_image(decisions: Sequence[ObjectDecision], policy: DomainPolicy | None, calibration: bool, audit_selected: bool = False) -> ImageDecision`
  - `export_training(run_dir: Path, label_root: Path, output: Path) -> ExportManifest`：拒绝非空 `output` 目录，默认只写出原图路径清单（`train_images.txt`）、标准 YOLO 归一化标签文件（`labels/*.txt`，严格 `0 = FixedWing`、`1 = MultRotor`）与修正溯源清单 `corrections_export.jsonl`，不复制大体积原图文件。

- [ ] **Step 1: 写放行阻断与混合图片失败测试**

```python
def test_mixed_image_requires_human_before_export(mixed_decisions, released_policy):
    decision = route_image(mixed_decisions, released_policy, calibration=False)
    assert decision.image_route == "review_required"
    assert decision.auto_exportable is False
```

逐项覆盖：未知域、缺 manifest、分辨率变化、相机 / 场景变化、任一权重哈希变化、holdout 精度 <0.98、样本不足、LA 失败、LA 双命中、无检出、LA-only 和单检测器 rescue 均不能自动导出。R7/R4 一致 + LA 非对称支持 + 已冻结策略才可 `auto_accept`；首版 `review_rescue` 不自动放行。

- [ ] **Step 2: 写确定性抽检与训练导出失败测试**

自动接受图片复用 Task 8 的 `is_audit_selected` 做默认 5% 确定性哈希抽检，重跑或乱序续跑不会改变或抹除审计记录。训练导出拒绝非空输出目录，只接受 `checked=True` 或已放行策略下 `image_route=auto_accept` 的图片（不复制原图二进制，生成标准 `0/1` YOLO `.txt` 与清单）；混合、失败、无检出未确认图片一律排除。修正集包含人工新增 FN、删除 FP、改框和改类，并导出原始图片哈希与来源。

- [ ] **Step 3: 运行测试确认失败**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_policy.py tests/test_auto_labeling/test_aircraft_router.py tests/test_auto_labeling/test_aircraft_training_export.py -v`  
Expected: FAIL。

- [ ] **Step 4: 实现策略拟合、冻结与路由**

阈值搜索在 calibration 上满足对象 precision ≥98% 后最大化覆盖率，同时输出 95% Wilson 区间、IoU 0.75 和样本量；每个域 / 类别 / 尺寸分层默认至少需要 50 个可评估对象，不足时不分层放行。holdout 只用于冻结验收，失败后不得反复用同一 holdout 调参。策略默认存储在 `Path(get_work_directory()) / "aircraft_policies"`，允许流水线配置显式改到外部目录；文件名使用域键哈希，内容绑定全部权重哈希。

整图规则遵循设计：对象可分别 `auto_accept/review_*`，但任一待复核对象使整图 `review_required`；只有通过全部对象与无未解决候选的整图可自动导出。自动接受仍保持 `checked=False`。

- [ ] **Step 5: 运行测试与全流程 fake E2E**

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_policy.py tests/test_auto_labeling/test_aircraft_router.py tests/test_auto_labeling/test_aircraft_training_export.py tests/test_auto_labeling/test_aircraft_model.py tests/test_auto_labeling/test_aircraft_persistence.py -v
```

Expected: PASS；再用 fake detectors + fake LA 跑“校准→人工修正→fit→holdout→稳定运行→导出”完整流程，验证未发布策略不会意外自动接受。

- [ ] **Step 6: 提交**

```bash
git add anylabeling/services/auto_labeling/aircraft tools/aircraft/calibrate_policy.py tools/aircraft/export_training.py tests/test_auto_labeling/test_aircraft_policy.py tests/test_auto_labeling/test_aircraft_router.py tests/test_auto_labeling/test_aircraft_training_export.py
git commit -m "feat(aircraft): gate auto acceptance on domain validation"
```

### Task 11: 真实首批验收、节时报告与使用文档

**Files:**
- Create: `examples/aircraft/README.md`
- Create: `tools/aircraft/summarize_timing.py`
- Test: `tests/test_auto_labeling/test_aircraft_timing.py`
- Create locally, not in git: 首批运行报告、冻结策略、A/B 计时 CSV、`release_report.json`

**Interfaces:**
- Consumes: 用户届时提供的 `NEW_BATCH_DIR`，其中是已去重独立图片及 `xanylabeling_domain.json`。
- Produces: `summarize_timing(records: Sequence[TimingRecord]) -> TimingReport` 和包含模型质量、自动覆盖率、复核率、LA 双提示行为、模型耗时、人工节时与已知限制的 `release_report.json`。
- 若执行时尚无 `NEW_BATCH_DIR`，只完成 fake E2E 和文档，明确报告“真实首批验收未执行”，不得用历史 val 冒充。

- [ ] **Step 1: 写节时统计失败测试**

计时 CSV 固定字段：`mode,batch_id,image_count,operator_elapsed_seconds,interruption_seconds`。模式为 `manual/r7_only/cascade`；有效人工秒 / 图扣除记录的中断时间，零图片或负时长报错，报告同时保留修改次数与完成图片数。

- [ ] **Step 2: 运行测试并实现统计器**

Run: `conda run -n x-anylabeling python -m pytest tests/test_auto_labeling/test_aircraft_timing.py -v`  
Expected: 先 FAIL，实现后 PASS。

- [ ] **Step 3: 执行真实首批校准**

在 `NEW_BATCH_DIR` 配置新域 manifest，完整运行 R7、R4、RF-DETR EMA/regular 和 LA 双提示；所有图片人工快速确认，设置 `target_presence` 与 `checked=True`。运行 `evaluate_run.py` 生成真实 FN/FP、修正日志和 25% 冻结 holdout，任何质量结论都按域、类别、分辨率和尺寸桶分层。

- [ ] **Step 4: 冻结策略并验收稳定模式**

用 calibration 拟合，holdout 只做一次冻结验收。达到精度与样本量要求才生成 `released=True`；LA 双命中严重、单源救回不足或无检出不可靠的路径继续人工，不为了覆盖率降低阈值。

- [ ] **Step 5: 做同源 A/B 与性能测量**

对可比批次分别记录纯人工、R7 单模型、完整级联的有效人工时间、增删改次数和最终质量；同时记录 R7/R4/RF/LA 每阶段墙钟时间与显存。先交付测量结果，不在本任务顺手引入复杂缓存或并发优化。

- [ ] **Step 6: 编写操作文档并运行总回归**

文档包含：模型导出、自定义模型加载（含 `MAX_NUM_CUSTOM_MODELS = 5` 槽位说明）、manifest 示例、`127.0.0.1` 服务启动、首批校准、复核搜索、冻结策略、训练导出、失败恢复、非营利许可与“新域必须重新校准”。

Run:

```bash
conda run -n x-anylabeling python -m pytest tests/test_auto_labeling tests/test_utils/test_file_search.py -v
```

Expected: 全部 PASS；若存在仓库既有失败，附基线对照和准确失败列表，不宣称全绿。真实验收未完成或 holdout 未通过时，`release_report.json` 明确写 `released=false` 及原因。

- [ ] **Step 7: 提交文档与统计器**

```bash
git add examples/aircraft tools/aircraft/summarize_timing.py tests/test_auto_labeling/test_aircraft_timing.py
git commit -m "docs(aircraft): document calibrated auto labeling workflow"
```

## Completion Criteria

- 双 YOLO 预标注可以独立使用，所有新域首批图片均能进入人工快速确认。
- R7、R4、RF-DETR 的真实 FN/FP 和 LA 双提示类别 / 存在性结果可复现，不混淆生产疑似错误与人工真值错误。
- 所有自动路径保持人工标注、`checked` 和 `target_presence` 的安全语义，重跑不会覆盖人工编辑。
- 只有通过冻结 holdout 的域与分层可以自动接受；混合图片、LA 歧义、无检出和失败路径不会进入自动训练导出。
- 具备人工修正集、训练导出、运行审计、真实耗时和 A/B 节时报告；没有真实首批数据或未通过质量门槛时明确保持未发布状态。
