"""Unit tests for offline annotation diff, true FN/FP metrics, and stratified split."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anylabeling.services.auto_labeling.aircraft.audit import AuditWriter
from anylabeling.services.auto_labeling.aircraft.evaluation import (
    Correction,
    DetectionMetrics,
    HumanRecord,
    diff_annotations,
    evaluate_run,
    match_ground_truth,
    split_first_batch,
)
from anylabeling.services.auto_labeling.aircraft.proposals import Proposal


def _shape(
    label: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    proposal_id: str | None = None,
    sources: list[dict] | None = None,
) -> dict:
    d = {
        "label": label,
        "shape_type": "rectangle",
        "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
    }
    if proposal_id is not None:
        d["proposal_id"] = proposal_id
    if sources is not None:
        d["proposal_sources"] = sources
    return d


def test_diff_annotations_detects_add_delete_adjust_reclass_and_empty():
    before = {
        "image_path": "a.png",
        "image_sha256": "sha_a",
        "pipeline_run_id": "run_1",
        "shapes": [
            _shape("FixedWing", 10, 10, 50, 50, proposal_id="p_keep"),
            _shape("FixedWing", 100, 100, 140, 140, proposal_id="p_del"),
            _shape("MultRotor", 200, 200, 240, 240, proposal_id="p_reclass"),
            _shape("FixedWing", 300, 300, 340, 340, proposal_id="p_move"),
        ],
    }
    after = {
        "checked": True,
        "shapes": [
            _shape("FixedWing", 10, 10, 50, 50, proposal_id="p_keep"),
            _shape("FixedWing", 200, 200, 240, 240, proposal_id="p_reclass"),
            _shape("FixedWing", 306, 300, 346, 340, proposal_id="p_move"),
            _shape("MultRotor", 500, 500, 520, 520),  # human add (FN)
        ],
    }

    corrections = diff_annotations(before, after)
    kinds = {c.kind for c in corrections}
    assert kinds == {"human_delete", "class_change", "box_adjust", "human_add"}
    by_kind = {c.kind: c for c in corrections}
    assert by_kind["human_delete"].proposal_id == "p_del"
    assert by_kind["class_change"].before_label == "MultRotor"
    assert by_kind["class_change"].after_label == "FixedWing"
    assert by_kind["box_adjust"].proposal_id == "p_move"
    assert by_kind["human_add"].after_label == "MultRotor"

    # Empty image confirmed absent
    empty_before = {
        "image_path": "empty.png",
        "image_sha256": "sha_e",
        "pipeline_run_id": "run_1",
        "shapes": [],
    }
    empty_after = {"checked": True, "target_presence": "absent", "shapes": []}
    empty_corr = diff_annotations(empty_before, empty_after)
    assert len(empty_corr) == 1
    assert empty_corr[0].kind == "confirm_empty"


def test_mixed_class_and_localization_errors_are_counted_once():
    pred_a = Proposal.from_xyxy("pa", "r7", "FixedWing", 0.9, (10, 10, 50, 50), "h", 1280)
    pred_b = Proposal.from_xyxy("pb", "r7", "MultRotor", 0.8, (12, 12, 52, 52), "h", 1280)
    gt_a = Proposal.from_xyxy("ga", "gt", "FixedWing", None, (10, 10, 50, 50), "gt", 0)
    gt_b = Proposal.from_xyxy("gb", "gt", "FixedWing", None, (100, 100, 140, 140), "gt", 0)

    metrics = match_ground_truth([pred_a, pred_b], [gt_a, gt_b], 0.5)
    assert metrics.tp == 1
    assert metrics.fp == 1
    assert metrics.fn == 1
    assert metrics.tp + metrics.fp == 2
    assert metrics.tp + metrics.fn == 2


def test_no_predictions_yields_none_precision_and_gt_never_double_consumed():
    gt = Proposal.from_xyxy("g1", "gt", "FixedWing", None, (10, 10, 50, 50), "gt", 0)
    empty_metrics = match_ground_truth([], [gt], 0.5)
    assert empty_metrics.precision is None
    assert empty_metrics.recall == 0.0
    assert empty_metrics.fn == 1

    # Two identical predictions for one GT: only 1 TP and 1 FP!
    p1 = Proposal.from_xyxy("p1", "r7", "FixedWing", 0.9, (10, 10, 50, 50), "h", 1280)
    p2 = Proposal.from_xyxy("p2", "r7", "FixedWing", 0.85, (10, 10, 50, 50), "h", 1280)
    dup_metrics = match_ground_truth([p1, p2], [gt], 0.5)
    assert dup_metrics.tp == 1
    assert dup_metrics.fp == 1
    assert dup_metrics.fn == 0


def test_split_first_batch_has_zero_overlap_and_flags_sparse_strata():
    records = [
        HumanRecord(
            image_path=f"img_{i}.png",
            image_sha256=f"sha_{i:04d}",
            domain_id="cam1:sky:1920x1080",
            width=1920,
            height=1080,
            checked=True,
            target_presence="present",
            labels=("FixedWing",),
            size_buckets=("30-60",),
        )
        for i in range(12)
    ]
    # Add 1 rare empty image and 1 unchecked image (must be excluded)
    records.append(
        HumanRecord(
            image_path="empty.png",
            image_sha256="sha_empty",
            domain_id="cam1:sky:1920x1080",
            width=1920,
            height=1080,
            checked=True,
            target_presence="absent",
            labels=(),
            size_buckets=(),
        )
    )
    records.append(
        HumanRecord(
            image_path="unchecked.png",
            image_sha256="sha_unchecked",
            domain_id="cam1:sky:1920x1080",
            width=1920,
            height=1080,
            checked=False,
            target_presence=None,
            labels=("FixedWing",),
            size_buckets=("30-60",),
        )
    )

    split = split_first_batch(records, holdout_fraction=0.25, seed=20261202)
    cal = set(split.calibration_hashes)
    hold = set(split.holdout_hashes)
    assert cal.isdisjoint(hold)
    assert "sha_unchecked" not in cal and "sha_unchecked" not in hold
    assert len(cal | hold) == 13
    assert len(split.strata_warnings) >= 1  # sparse empty stratum flagged


def test_evaluate_run_consumes_decisions_snapshots_and_separates_iou_and_buckets(tmp_path):
    run_dir = tmp_path / "run_001"
    label_root = tmp_path / "labels"
    label_root.mkdir()
    out_dir = tmp_path / "eval_out"

    writer = AuditWriter.create(run_dir, {"pipeline_run_id": "run_001"})
    emitted = [_shape("FixedWing", 10, 10, 22, 22, proposal_id="r7_0000")]
    writer.append(
        "proposals",
        {
            "pipeline_run_id": "run_001",
            "image_path": str(label_root / "frame1.png"),
            "image_sha256": "sha_frame1",
            "domain_id": "cam1:sky:1920x1080",
            "source": "r7",
            "weight_hash": "h7",
            "input_size": 1280,
            "proposals": [
                Proposal.from_xyxy(
                    "r7_0000", "r7", "FixedWing", 0.9, (10, 10, 22, 22), "h7", 1280
                ).to_dict()
            ],
        },
    )
    writer.append(
        "decisions",
        {
            "pipeline_run_id": "run_001",
            "image_path": str(label_root / "frame1.png"),
            "image_sha256": "sha_frame1",
            "domain_id": "cam1:sky:1920x1080",
            "width": 1920,
            "height": 1080,
            "image_route": "review_required",
            "review_required": True,
            "emitted_shapes": emitted,
        },
    )

    # Human confirmed label: kept small FixedWing and added a larger MultRotor
    (label_root / "frame1.json").write_text(
        json.dumps(
            {
                "checked": True,
                "target_presence": "present",
                "imageWidth": 1920,
                "imageHeight": 1080,
                "shapes": [
                    _shape("FixedWing", 10, 10, 22, 22, proposal_id="r7_0000"),
                    _shape("MultRotor", 200, 200, 280, 280),
                ],
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_run(run_dir, label_root, out_dir, write_split=True)
    assert (out_dir / "corrections.jsonl").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "split_manifest.json").is_file()
    assert report.evaluated_images == 1
    assert "iou_0.50" in report.by_source["r7"]
    assert "iou_0.75" in report.by_source["r7"]
    assert "<15" in report.by_size_bucket["r7"]["iou_0.50"]
    assert ">60" in report.by_size_bucket["r7"]["iou_0.50"]
    assert "FixedWing" in report.by_class["r7"]["iou_0.50"]
    assert "MultRotor" in report.by_class["r7"]["iou_0.50"]

    with pytest.raises(FileExistsError):
        evaluate_run(run_dir, label_root, out_dir, write_split=True)
