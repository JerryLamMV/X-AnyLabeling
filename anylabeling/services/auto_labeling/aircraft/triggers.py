"""RF-DETR review triggering, deterministic audit bucketing, and 3-detector union merging."""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Sequence

from .proposals import MatchingConfig, Proposal, ProposalCluster, match_sources


@dataclasses.dataclass(frozen=True)
class TriggerPolicy:
    """Controls when RF-DETR secondary detector review executes."""

    calibration: bool = True
    review_small_objects: bool = True
    review_low_margin: bool = True
    small_buckets: tuple[str, ...] = ("<15", "15-30")
    low_margin_score: float = 0.50
    audit_rate: float = 0.05
    audit_seed: int = 20261202

    def to_dict(self) -> dict:
        return {
            "calibration": self.calibration,
            "review_small_objects": self.review_small_objects,
            "review_low_margin": self.review_low_margin,
            "small_buckets": list(self.small_buckets),
            "low_margin_score": self.low_margin_score,
            "audit_rate": self.audit_rate,
            "audit_seed": self.audit_seed,
        }


def is_audit_selected(
    policy_id: str, seed: int, image_sha256: str, rate: float
) -> bool:
    """Deterministic, order-independent SHA256 audit selection shared by Task 8 and Task 10."""
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    token = f"{policy_id}:{int(seed)}:{image_sha256}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    fraction = int.from_bytes(digest, "big") / float(1 << 256)
    return fraction < float(rate)


def should_run_rfdetr(
    clusters: Sequence[ProposalCluster],
    policy: TriggerPolicy | None,
    audit_selected: bool,
) -> bool:
    """Decide whether RF-DETR review must run on the current image."""
    if policy is None or policy.calibration:
        return True
    if audit_selected:
        return True
    if not clusters:
        return True
    for cluster in clusters:
        if cluster.relation != "agree":
            return True
        if policy.review_small_objects and cluster.anchor.size_bucket in policy.small_buckets:
            return True
        if policy.review_low_margin:
            for prop in cluster.proposals:
                if prop.score is not None and prop.score < policy.low_margin_score:
                    return True
    return False


def merge_detector_evidence(
    yolo_proposals: Sequence[Proposal],
    rfdetr_proposals: Sequence[Proposal],
    matching_config: MatchingConfig,
) -> tuple[list[ProposalCluster], dict[str, list[str]]]:
    """Merge YOLO + RF-DETR into a deduplicated union without dropping single-source candidates.

    Returns ``(clusters, divergence_flags_by_cluster_id)`` using production-only
    vocabulary (``possible_fn``, ``suspected_fp``), never claiming ground-truth FP/FN.
    """
    combined = [*yolo_proposals, *rfdetr_proposals]
    clusters = match_sources(
        combined, matching_config, source_priority=("r7", "r4", "rfdetr")
    )
    flags: dict[str, list[str]] = {}
    for cluster in clusters:
        c_flags: list[str] = []
        sources = set(cluster.sources)
        if len(sources) == 1:
            c_flags.append("possible_fn")
            c_flags.append("suspected_fp")
        elif cluster.relation in ("class_conflict", "localization_conflict"):
            c_flags.append(cluster.relation)
        flags[cluster.cluster_id] = c_flags
    return clusters, flags
