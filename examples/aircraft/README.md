# Aircraft Tiered Auto-Labeling Workflow (`aircraft_cascade`)

面向 `FixedWing` / `MultRotor` 独立图片的分级自动标注与新域校准流程：

**R7 主提案（1280）→ R4 副提案（1920）→ 按需 RF-DETR 复核（704）→ 本地 LocateAnything 双提示复核 → 人工确认 / 受控自动接受 → 离线评测与训练导出。**

---

## 1. 安全红线与许可声明

- **类别固定：** `0 = FixedWing`、`1 = MultRotor`；LocateAnything 提示词固定为 `fixed-wing aircraft` 与 `multirotor drone`。
- **新域必须重新校准：** 相机、场景、分辨率或任一模型权重哈希变化都会使既有域策略失效并自动回退校准模式。
- **永不覆盖人工标注：** 所有自动输出强制 `replace=False`；`checked=True`、非本流水线标注或人工改过（shapes 哈希不匹配）的 JSON 会在批量推理前跳过，单图模式也不会将 `checked=True` 重置为 `False`。
- **自动接受 ≠ 人工审核：** `image_route=auto_accept` 仍保持 `checked=False`，且永不自动修改 `target_presence`。
- **非营利许可：** `LocateAnything-3B` 仅限学术与非营利研发使用；若用途变为商业场景，必须立即停止使用 LocateAnything 并重新评估授权或更换复核模型。
- **仅限本机环回：** `LocateVerifier` 强校验 `server_url` 主机名为 `127.0.0.1`，不向外部发送图片，审计日志禁止写入 `data:image` base64 内容。

---

## 2. 模型导出与一致性验收

所有导出脚本均拒绝覆盖已有输出且不改动源权重目录：

```bash
# 1) YOLO R7 (1280) & R4 (1920) — 使用 test_detect 环境
conda run -n test_detect python tools/aircraft/export_yolo.py \
  --weights "D:/Project/2026/TrainUserYOLO/runs/yolo11s_aircraft1121fpfn_r7_1280_650ep/weights/best.pt" \
  --imgsz 1280 \
  --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/r7_1280.onnx"

conda run -n test_detect python tools/aircraft/export_yolo.py \
  --weights "D:/Project/2026/TrainUserYOLO/runs/yolo11l_aircraft1105ext2_r4_1920_330ep/weights/best.pt" \
  --imgsz 1920 \
  --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/r4_1920.onnx"

# 2) RF-DETR EMA & regular (704, float32) — 使用 .venv-rfdetr 环境
"D:/Project/2026/TrainUserYOLO/.venv-rfdetr/Scripts/python.exe" tools/aircraft/export_rfdetr.py \
  --checkpoint "D:/Project/2026/TrainUserYOLO/runs/rfdetr_l_aircraft1121fpfn_704_100ep_b8/checkpoint_best_ema.pth" \
  --resolution 704 --num-classes 2 \
  --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/rfdetr_ema_704.onnx"

"D:/Project/2026/TrainUserYOLO/.venv-rfdetr/Scripts/python.exe" tools/aircraft/export_rfdetr.py \
  --checkpoint "D:/Project/2026/TrainUserYOLO/runs/rfdetr_l_aircraft1121fpfn_704_100ep_b8/checkpoint_best_regular.pth" \
  --resolution 704 --num-classes 2 \
  --output "D:/Project/2026/TrainUserYOLO/xanylabeling/aircraft_cascade_v1/rfdetr_regular_704.onnx"
```

使用 `tools/aircraft/check_onnx_parity.py` 在固定历史样本上验证原生与 ONNX 输出一致（平均坐标差 < 1 px，并确认 RF-DETR 3 维 logit 头中的 `0=FixedWing, 1=MultRotor, 2=背景` 映射）。

---

## 3. 启动本地 LocateAnything 服务（仅 `127.0.0.1`）

在 `X-AnyLabeling-Server` 目录下确认 `configs/models.yaml` 启用 `locateanything`，且 `configs/auto_labeling/locateanything.yaml` 指向本地 `D:/yoloModel/LocateAnything-3B`（生产校准建议将服务端 `temperature` 设为 `0.0` 以保持确定性输出，`max_image_size: 1024`）：

```bash
D:\venvs\locateanything\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## 4. 域 Manifest 与自定义模型加载

在每个新图片批次根目录放置 `xanylabeling_domain.json`（或在配置中通过 `domain_manifest_path` 指定只读目录外的路径）：

```json
{
  "camera_id": "cam_north_01",
  "scene_id": "airfield_day",
  "batch_id": "20261202_batch01"
}
```

- `domain_id` 自动按 `{camera_id}:{scene_id}:{width}x{height}` 生成（`batch_id` 不进入域键）。
- 在 X-AnyLabeling 中通过 **Load Custom Model** 加载基于 [aircraft_cascade.yaml](aircraft_cascade.yaml) 填写本机路径的 YAML。
- **槽位提醒：** X-AnyLabeling 界面自定义模型列表上限为 `MAX_NUM_CUSTOM_MODELS = 5`；如超过 5 个自定义配置，请先在模型列表中移除不再使用的旧自定义项。

---

## 5. 新域首批校准、复核与策略冻结

1. **运行校准：** 保持 `trigger_policy.calibration: true` 并指向全新空的 `audit_run_dir`。Auto Run 对话框顶部会以只读方式显示 Manifest 路径、`domain_id` 与当前模式（无 UI 按钮可绕过校准）。
2. **人工复核队列搜索：** 在文件列表搜索框中使用：
   - `pipeline::review_required` — 所有需要人工复核的图片（含混合、无检出、异常）
   - `pipeline::review_no_detection` — 全部检测器与 LA 均无检出
   - `pipeline::review_error` — 模型或读图失败
   - `pipeline::auto_accept` — 稳定模式下整图自动接受
   - 既有 `review::pending|missed|false_positive` 与 `checked::passed|unchecked` 语义保持不变。
3. **离线评测与冻结切分（人工确认 `checked=True` 后）：**

```bash
conda run -n x-anylabeling python tools/aircraft/evaluate_run.py \
  --run-dir "D:/path/to/local_runs/run_001" \
  --label-root "D:/path/to/NEW_BATCH_DIR" \
  --output "D:/path/to/local_runs/eval_001" \
  --write-split
```

4. **拟合与单次 Holdout 冻结：**

```bash
conda run -n x-anylabeling python tools/aircraft/calibrate_policy.py \
  --run-dir "D:/path/to/local_runs/run_001" \
  --label-root "D:/path/to/NEW_BATCH_DIR" \
  --split-manifest "D:/path/to/local_runs/eval_001/split_manifest.json" \
  --domain-id "cam_north_01:airfield_day:1920x1080" \
  --work-out "D:/path/to/local_runs/calib_001"
```

- 仅当某个 `(类别, 尺寸桶)` 在校准集满足对象 `precision >= 0.98` 且支持数 `>= 50`，并在独立 `domain_holdout` 单次验收通过时，策略才会标记 `released=true` 并保存至 `<work_directory>/aircraft_policies/<domain_hash>.json`。
- 若 holdout 未通过，禁止反复用同一 holdout 调参；相关分层继续人工复核。

---

## 6. 训练导出与 A/B 节时统计

1. **导出训练清单与修正集：** 只导出 `checked=True` 或已放行 `image_route=auto_accept` 的图片（混合/失败/未确认无检出自动排除），不复制原图：

```bash
conda run -n x-anylabeling python tools/aircraft/export_training.py \
  --run-dir "D:/path/to/local_runs/run_002" \
  --label-root "D:/path/to/BATCH_DIR" \
  --output "D:/path/to/local_exports/export_001"
```

2. **统计 A/B 节时 CSV**（字段 `mode,batch_id,image_count,operator_elapsed_seconds,interruption_seconds[,edits_count]`）：

```bash
conda run -n x-anylabeling python tools/aircraft/summarize_timing.py \
  --csv "D:/path/to/ab_timing.csv" \
  --output "D:/path/to/timing_report.json"
```

---

## 7. 失败恢复与断点续跑

- 批量运行按逐图原子写入（临时文件 + `os.replace`），中断后直接重新启动 Auto Run 即可：已审核或已人工编辑的图片会被推理前自动跳过；未人工编辑的自动结果可幂等重跑。
- 本地 LocateAnything 服务不可用或超时时，对应候选会标记 `verification_unavailable` 并转人工复核，不会覆盖或删除已有框；服务恢复后新建 `audit_run_dir` 继续即可。
