"""Unit tests for reproducible aircraft detector ONNX export and manifest helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.aircraft.check_onnx_parity import (
    DetectionBox,
    ParitySummary,
    compute_parity_summary,
)
from tools.aircraft.export_rfdetr import export_rfdetr
from tools.aircraft.export_yolo import (
    AssetRecord,
    export_yolo,
    sha256_file,
    write_asset_manifest,
)


def test_export_yolo_refuses_existing_output(tmp_path):
    output = tmp_path / "model.onnx"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export_yolo(Path("unused.pt"), 1280, output)


def test_export_rfdetr_refuses_existing_output(tmp_path):
    output = tmp_path / "rfdetr.onnx"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export_rfdetr(Path("unused.pth"), 704, 2, output)


def test_export_yolo_creates_parent_and_avoids_touching_source_dir(tmp_path):
    src_dir = tmp_path / "runs" / "weights"
    src_dir.mkdir(parents=True)
    weights = src_dir / "best.pt"
    weights.write_bytes(b"fake-yolo-weights")
    output = tmp_path / "nested" / "out" / "r7_1280.onnx"

    calls = []

    def fake_exporter(staged_weights: Path, imgsz: int, opset: int) -> Path:
        calls.append((staged_weights, imgsz, opset))
        assert staged_weights.parent != src_dir
        exported = staged_weights.with_suffix(".onnx")
        exported.write_bytes(b"fake-onnx-r7")
        return exported

    result = export_yolo(weights, 1280, output, exporter=fake_exporter)

    assert result == output
    assert output.read_bytes() == b"fake-onnx-r7"
    assert calls[0][1] == 1280
    assert not (src_dir / "best.onnx").exists()


def test_export_rfdetr_passes_trust_checkpoint_and_fp16_false(tmp_path):
    checkpoint = tmp_path / "checkpoint_best_ema.pth"
    checkpoint.write_bytes(b"fake-rfdetr-checkpoint")
    output = tmp_path / "out" / "rfdetr_ema_704.onnx"

    captured = {}

    def fake_exporter(
        ckpt: Path,
        resolution: int,
        num_classes: int,
        staging_dir: Path,
        opset: int,
        *,
        trust_checkpoint: bool,
        fp16: bool,
    ) -> Path:
        captured.update(
            {
                "checkpoint": ckpt,
                "resolution": resolution,
                "num_classes": num_classes,
                "opset": opset,
                "trust_checkpoint": trust_checkpoint,
                "fp16": fp16,
            }
        )
        exported = staging_dir / "inference_model.onnx"
        exported.write_bytes(b"fake-onnx-rfdetr")
        return exported

    result = export_rfdetr(checkpoint, 704, 2, output, exporter=fake_exporter)

    assert result == output
    assert output.read_bytes() == b"fake-onnx-rfdetr"
    assert captured["checkpoint"] == checkpoint
    assert captured["resolution"] == 704
    assert captured["num_classes"] == 2
    assert captured["trust_checkpoint"] is True
    assert captured["fp16"] is False


def test_write_asset_manifest_records_hashes_dtype_and_refuses_overwrite(tmp_path):
    src = tmp_path / "best.pt"
    src.write_bytes(b"source-bytes")
    onnx_file = tmp_path / "r7_1280.onnx"
    onnx_file.write_bytes(b"onnx-bytes")
    manifest_path = tmp_path / "asset_manifest.json"

    record = AssetRecord(
        name="r7_1280",
        role="primary_proposal",
        framework="yolo11",
        source_weights=str(src),
        source_sha256=sha256_file(src),
        onnx_path=str(onnx_file),
        onnx_sha256=sha256_file(onnx_file),
        input_size=1280,
        num_classes=2,
        onnx_input_dtype="float32",
        output_logit_dim=2,
        class_id_map={0: "FixedWing", 1: "MultRotor"},
        tool_versions={"ultralytics": "8.4.120"},
        opset=17,
    )

    write_asset_manifest([record], manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert len(payload["assets"]) == 1
    entry = payload["assets"][0]
    assert entry["source_sha256"] == sha256_file(src)
    assert entry["onnx_sha256"] == sha256_file(onnx_file)
    assert entry["input_size"] == 1280
    assert entry["num_classes"] == 2
    assert entry["onnx_input_dtype"] == "float32"
    assert entry["class_id_map"] == {"0": "FixedWing", "1": "MultRotor"}

    with pytest.raises(FileExistsError):
        write_asset_manifest([record], manifest_path)


def test_compute_parity_summary_measures_box_and_class_agreement():
    native = [
        DetectionBox(label="FixedWing", score=0.92, xyxy=(10.0, 20.0, 50.0, 60.0)),
        DetectionBox(label="MultRotor", score=0.81, xyxy=(100.0, 120.0, 140.0, 160.0)),
    ]
    onnx_boxes = [
        DetectionBox(label="FixedWing", score=0.919, xyxy=(10.2, 19.9, 50.1, 60.2)),
        DetectionBox(label="MultRotor", score=0.811, xyxy=(100.1, 120.0, 139.9, 160.1)),
    ]

    summary: ParitySummary = compute_parity_summary(native, onnx_boxes, iou_threshold=0.5)

    assert summary.matched_count == 2
    assert summary.class_mismatches == 0
    assert summary.unmatched_native == 0
    assert summary.unmatched_onnx == 0
    assert summary.mean_coord_diff_px < 1.0
    assert summary.max_score_diff < 0.01
