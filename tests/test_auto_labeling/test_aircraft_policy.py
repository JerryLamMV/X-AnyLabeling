"""Unit tests for domain policy fitting, holdout freezing, and invalidation."""

from __future__ import annotations

from pathlib import Path

import pytest

from anylabeling.services.auto_labeling.aircraft.domain import ImageContext
from anylabeling.services.auto_labeling.aircraft.evaluation import (
    CandidateEvalRecord,
    EvaluationReport,
)
from anylabeling.services.auto_labeling.aircraft.policy import (
    DomainPolicy,
    fit_policy,
    freeze_policy,
    load_released_policy,
    save_policy,
)


def _make_report(
    records: list[CandidateEvalRecord], domain_id: str = "cam1:sky:1920x1080"
) -> EvaluationReport:
    return EvaluationReport(
        evaluated_images=len(records),
        domain_ids=(domain_id,),
        by_source={},
        by_class={},
        by_size_bucket={},
        by_domain={},
        by_resolution={},
        correction_counts={},
        candidate_records=tuple(records),
    )


def _rec(
    idx: int,
    *,
    domain_id: str = "cam1:sky:1920x1080",
    label: str = "FixedWing",
    bucket: str = "30-60",
    r7: float = 0.9,
    r4: float = 0.85,
    relation: str = "agree",
    la: str = "supported",
    tp: bool = True,
) -> CandidateEvalRecord:
    return CandidateEvalRecord(
        image_sha256=f"sha_{idx:04d}",
        domain_id=domain_id,
        label=label,
        size_bucket=bucket,
        detector_relation=relation,
        la_verdict=la,
        source_scores={"r7": r7, "r4": r4},
        is_tp_50=tp,
        is_tp_75=tp,
        matched_iou=0.85 if tp else 0.1,
    )


def test_fit_and_freeze_policy_requires_support_and_98pct_holdout_precision(tmp_path):
    weights = {"r7": "h7", "r4": "h4", "rfdetr": "hrf"}
    # 60 high-score TP + 5 low-score FP -> calibration can pick threshold with >=0.98 precision & support>=50
    cal_recs = [_rec(i, r7=0.90, r4=0.85, tp=True) for i in range(60)] + [
        _rec(100 + i, r7=0.25, r4=0.25, tp=False) for i in range(5)
    ]
    # Holdout: 50/50 TP -> passes >= 0.98
    hold_ok = [_rec(200 + i, r7=0.90, r4=0.85, tp=True) for i in range(50)]
    # Holdout failing precision (< 0.98: 45/50 = 0.90)
    hold_bad = [_rec(300 + i, r7=0.90, r4=0.85, tp=(i < 45)) for i in range(50)]

    cand = fit_policy(
        _make_report(cal_recs),
        domain_id="cam1:sky:1920x1080",
        weight_hashes=weights,
        min_precision=0.98,
        min_support=50,
    )
    assert cand.strata["FixedWing:30-60"].enabled is True
    assert cand.strata["FixedWing:30-60"].min_r7_score > 0.25

    released = freeze_policy(cand, _make_report(hold_ok))
    assert released.released is True
    assert released.strata["FixedWing:30-60"].enabled is True

    rejected = freeze_policy(cand, _make_report(hold_bad))
    assert rejected.released is False
    assert rejected.strata["FixedWing:30-60"].enabled is False

    # Insufficient support (< 50) never enables stratum
    sparse_cand = fit_policy(
        _make_report(cal_recs[:20]),
        domain_id="cam1:sky:1920x1080",
        weight_hashes=weights,
        min_precision=0.98,
        min_support=50,
    )
    assert sparse_cand.strata["FixedWing:30-60"].enabled is False
    sparse_frozen = freeze_policy(sparse_cand, _make_report(hold_ok))
    assert sparse_frozen.released is False


def test_load_released_policy_invalidates_on_domain_resolution_or_weight_change(tmp_path):
    weights = {"r7": "h7", "r4": "h4", "rfdetr": "hrf"}
    cal = [_rec(i, tp=True) for i in range(55)]
    hold = [_rec(200 + i, tp=True) for i in range(25)]
    policy = freeze_policy(
        fit_policy(_make_report(cal), domain_id="cam1:sky:1920x1080", weight_hashes=weights),
        _make_report(hold),
    )
    assert policy.released is True
    save_policy(policy, policy_dir=tmp_path)

    valid_ctx = ImageContext(Path("a.png"), "cam1:sky:1920x1080", "b1", 1920, 1080, "sha1", True)
    assert load_released_policy(valid_ctx, weights, policy_dir=tmp_path) is not None

    # Unknown domain / missing manifest -> None
    unknown_ctx = ImageContext(Path("a.png"), "unknown:unknown:1920x1080", "unknown", 1920, 1080, "sha1", False)
    assert load_released_policy(unknown_ctx, weights, policy_dir=tmp_path) is None

    # Resolution change -> None
    res_ctx = ImageContext(Path("a.png"), "cam1:sky:1280x720", "b1", 1280, 720, "sha1", True)
    assert load_released_policy(res_ctx, weights, policy_dir=tmp_path) is None

    # Camera / scene change -> None
    cam_ctx = ImageContext(Path("a.png"), "cam2:sky:1920x1080", "b1", 1920, 1080, "sha1", True)
    assert load_released_policy(cam_ctx, weights, policy_dir=tmp_path) is None

    # Any weight hash change -> None
    assert load_released_policy(valid_ctx, {"r7": "h7_new", "r4": "h4", "rfdetr": "hrf"}, policy_dir=tmp_path) is None
    assert load_released_policy(valid_ctx, {"r7": "h7", "r4": "h4", "rfdetr": "hrf_regular"}, policy_dir=tmp_path) is None
