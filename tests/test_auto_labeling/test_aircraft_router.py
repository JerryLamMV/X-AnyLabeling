"""Unit tests for object-level and image-level routing gates."""

from __future__ import annotations

import pytest

from anylabeling.services.auto_labeling.aircraft.contracts import ObjectDecision
from anylabeling.services.auto_labeling.aircraft.locate_verifier import (
    LocateGeometryGate,
    LocateVerdict,
    PromptEvidence,
)
from anylabeling.services.auto_labeling.aircraft.policy import DomainPolicy, StratumRule
from anylabeling.services.auto_labeling.aircraft.proposals import (
    MatchingConfig,
    Proposal,
    ProposalCluster,
)
from anylabeling.services.auto_labeling.aircraft.router import (
    evaluate_object_decision,
    route_image,
)
from anylabeling.services.auto_labeling.aircraft.triggers import TriggerPolicy


def _released_policy() -> DomainPolicy:
    return DomainPolicy(
        policy_id="pol_test_v1",
        domain_id="cam1:sky:1920x1080",
        weight_hashes={"r7": "h7", "r4": "h4", "rfdetr": "hrf"},
        trigger_policy=TriggerPolicy(calibration=False),
        matching_config=MatchingConfig(),
        geometry_gate=LocateGeometryGate(),
        min_precision=0.98,
        min_support=50,
        strata={
            "FixedWing:30-60": StratumRule(
                label="FixedWing",
                size_bucket="30-60",
                min_r7_score=0.70,
                min_r4_score=0.65,
                box_source="r7",
                support=60,
                precision_50=0.99,
                wilson_95=(0.91, 1.0),
                precision_75=0.95,
                coverage=0.80,
                enabled=True,
            )
        },
        calibration_samples=60,
        holdout_samples=25,
        holdout_metrics={"FixedWing:30-60": {"precision_50": 1.0, "support": 25}},
        released=True,
        release_reason="passed_holdout",
    )


def _verdict(status: str) -> LocateVerdict:
    ev = PromptEvidence("fixed-wing aircraft", "ok", status == "supported", 0.8, True, ())
    alt = PromptEvidence("multirotor drone", "empty", status == "la_class_ambiguous", None, False, ())
    return LocateVerdict(status=status, expected_evidence=ev, alternate_evidence=alt, refined_xyxy=None)


def test_mixed_image_requires_human_before_export():
    policy = _released_policy()
    mixed_decisions = [
        ObjectDecision("p1", "auto_accept", "policy_verified", auto_exportable=True),
        ObjectDecision("p2", "review_consensus", "la_class_ambiguous", auto_exportable=False),
    ]
    decision = route_image(mixed_decisions, policy, calibration=False)
    assert decision.image_route == "review_required"
    assert decision.review_required is True
    assert decision.auto_exportable is False


def test_auto_accept_requires_r7_r4_agree_la_supported_and_released_policy():
    policy = _released_policy()
    p7 = Proposal.from_xyxy("r7_0", "r7", "FixedWing", 0.90, (100, 100, 140, 140), "h7", 1280)
    p4 = Proposal.from_xyxy("r4_0", "r4", "FixedWing", 0.85, (101, 100, 141, 140), "h4", 1920)
    agree_cluster = ProposalCluster("c0", (p7, p4), "agree")

    # Happy path in stable mode with released policy + LA supported
    ok = evaluate_object_decision(agree_cluster, _verdict("supported"), policy, calibration=False)
    assert ok.acceptance_tier == "auto_accept"
    assert ok.auto_exportable is True
    img_ok = route_image([ok], policy, calibration=False, audit_selected=True)
    assert img_ok.image_route == "auto_accept"
    assert img_ok.auto_exportable is True
    assert img_ok.audit_selected is True

    # Calibration mode blocks auto_accept
    cal = evaluate_object_decision(agree_cluster, _verdict("supported"), policy, calibration=True)
    assert cal.acceptance_tier != "auto_accept"
    assert cal.auto_exportable is False

    # LA double-hit / failure / conflict / suspected_fp all block auto_accept
    for bad_status in (
        "la_class_ambiguous",
        "la_class_conflict",
        "verification_unavailable",
        "suspected_fp",
        "la_localization_conflict",
    ):
        bad = evaluate_object_decision(agree_cluster, _verdict(bad_status), policy, calibration=False)
        assert bad.acceptance_tier != "auto_accept"
        assert bad.auto_exportable is False

    # Single-detector rescue never auto-accepts in v1
    rescue_cluster = ProposalCluster("c1", (p7,), "r7_only")
    rescue = evaluate_object_decision(rescue_cluster, _verdict("supported"), policy, calibration=False)
    assert rescue.acceptance_tier == "review_rescue"
    assert rescue.auto_exportable is False

    # No-detection never auto-exports
    no_det = route_image([], policy, calibration=False)
    assert no_det.image_route == "review_no_detection"
    assert no_det.auto_exportable is False
