"""Object-level and image-level routing gates for calibrated auto-acceptance."""

from __future__ import annotations

from typing import Sequence

from .contracts import ImageDecision, ObjectDecision
from .locate_verifier import LocateVerdict
from .policy import DomainPolicy, stratum_key
from .proposals import ProposalCluster


def evaluate_object_decision(
    cluster: ProposalCluster,
    verdict: LocateVerdict | None,
    policy: DomainPolicy | None,
    *,
    calibration: bool,
) -> ObjectDecision:
    """Compute object-level acceptance tier and auto_exportable flag."""
    anchor = cluster.anchor
    sources = {p.source: p for p in cluster.proposals}
    is_single_source = len(cluster.proposals) == 1

    if is_single_source:
        return ObjectDecision(
            proposal_id=anchor.proposal_id,
            acceptance_tier="review_rescue",
            reason=f"single_source:{cluster.relation}",
            auto_exportable=False,
        )

    if calibration or policy is None or not policy.released:
        la_suffix = f":la_{verdict.status}" if verdict is not None else ""
        return ObjectDecision(
            proposal_id=anchor.proposal_id,
            acceptance_tier="review_consensus",
            reason=f"calibration_or_unreleased:{cluster.relation}{la_suffix}",
            auto_exportable=False,
        )

    if cluster.relation != "agree" or "r7" not in sources or "r4" not in sources:
        return ObjectDecision(
            proposal_id=anchor.proposal_id,
            acceptance_tier="review_consensus",
            reason=f"detector_disagreement:{cluster.relation}",
            auto_exportable=False,
        )

    if verdict is None or verdict.status != "supported":
        status = verdict.status if verdict is not None else "la_not_run"
        return ObjectDecision(
            proposal_id=anchor.proposal_id,
            acceptance_tier="review_consensus",
            reason=f"la_not_supported:{status}",
            auto_exportable=False,
        )

    sk = stratum_key(anchor.label, anchor.size_bucket)
    rule = policy.strata.get(sk)
    if rule is None or not rule.enabled:
        return ObjectDecision(
            proposal_id=anchor.proposal_id,
            acceptance_tier="review_consensus",
            reason=f"stratum_not_released:{sk}",
            auto_exportable=False,
        )

    r7_score = sources["r7"].score
    r4_score = sources["r4"].score
    if (
        r7_score is None
        or r4_score is None
        or r7_score < rule.min_r7_score
        or r4_score < rule.min_r4_score
    ):
        return ObjectDecision(
            proposal_id=anchor.proposal_id,
            acceptance_tier="review_consensus",
            reason=f"below_calibrated_threshold:{sk}",
            auto_exportable=False,
        )

    return ObjectDecision(
        proposal_id=anchor.proposal_id,
        acceptance_tier="auto_accept",
        reason=f"policy_verified:{policy.policy_id}:{sk}",
        auto_exportable=True,
    )


def route_image(
    decisions: Sequence[ObjectDecision],
    policy: DomainPolicy | None,
    calibration: bool,
    *,
    audit_selected: bool = False,
    had_error: bool = False,
) -> ImageDecision:
    """Aggregate object decisions into an image-level route.

    Mixed images (any review_* object alongside auto_accept objects), no-detection
    images, calibration runs, unreleased policies, and errors never auto-export.
    """
    dec_tuple = tuple(decisions)
    if had_error:
        return ImageDecision(
            image_route="review_error",
            review_required=True,
            auto_exportable=False,
            objects=dec_tuple,
            audit_selected=audit_selected,
            reason="pipeline_error",
        )
    if not dec_tuple:
        return ImageDecision(
            image_route="review_no_detection",
            review_required=True,
            auto_exportable=False,
            objects=(),
            audit_selected=audit_selected,
            reason="no_detection_requires_human",
        )
    if calibration or policy is None or not policy.released:
        return ImageDecision(
            image_route="review_required",
            review_required=True,
            auto_exportable=False,
            objects=dec_tuple,
            audit_selected=audit_selected,
            reason="calibration_or_no_released_policy",
        )
    if any(
        d.acceptance_tier != "auto_accept" or not d.auto_exportable
        for d in dec_tuple
    ):
        return ImageDecision(
            image_route="review_required",
            review_required=True,
            auto_exportable=False,
            objects=dec_tuple,
            audit_selected=audit_selected,
            reason="mixed_image_contains_review_object",
        )
    return ImageDecision(
        image_route="auto_accept",
        review_required=False,
        auto_exportable=True,
        objects=dec_tuple,
        audit_selected=audit_selected,
        reason=f"all_objects_auto_accepted:{policy.policy_id}",
    )
