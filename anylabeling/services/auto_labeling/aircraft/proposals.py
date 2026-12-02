"""Unified detector proposals, size bucketing, and deterministic one-to-one matching."""

from __future__ import annotations

import dataclasses
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import AIRCRAFT_CLASSES

SIZE_BUCKETS: tuple[str, str, str, str] = ("<15", "15-30", "30-60", ">60")
DEFAULT_SOURCE_PRIORITY: tuple[str, str, str] = ("r7", "r4", "rfdetr")
_FORBIDDEN_COST = 1e6


def size_bucket(xyxy: Sequence[float]) -> str:
    """Bucket a box by its short side using half-open intervals matching eval_la_crop."""
    if len(xyxy) != 4:
        raise ValueError(f"Expected 4 coordinates, got {len(xyxy)}")
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("Box coordinates must be finite")
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Box must have positive width and height: {xyxy!r}")
    side = min(w, h)
    if side < 15.0:
        return "<15"
    if side < 30.0:
        return "15-30"
    if side < 60.0:
        return "30-60"
    return ">60"


def box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two valid xyxy boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def center_distance(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax = 0.5 * (a[0] + a[2])
    ay = 0.5 * (a[1] + a[3])
    bx = 0.5 * (b[0] + b[2])
    by = 0.5 * (b[1] + b[3])
    return math.hypot(ax - bx, ay - by)


def relative_size_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    wa, ha = a[2] - a[0], a[3] - a[1]
    wb, hb = b[2] - b[0], b[3] - b[1]
    rw = max(wa / wb, wb / wa)
    rh = max(ha / hb, hb / ha)
    return max(rw, rh)


@dataclasses.dataclass(frozen=True)
class Proposal:
    """Canonical detection proposal from a single independent source."""

    proposal_id: str
    source: str
    label: str
    score: float | None
    xyxy: tuple[float, float, float, float]
    weight_hash: str
    input_size: int

    @property
    def size_bucket(self) -> str:
        return size_bucket(self.xyxy)

    def to_dict(self) -> dict:
        return {
            "proposal_id": self.proposal_id,
            "source": self.source,
            "label": self.label,
            "score": self.score,
            "xyxy": list(self.xyxy),
            "weight_hash": self.weight_hash,
            "input_size": self.input_size,
            "size_bucket": self.size_bucket,
        }

    @classmethod
    def from_xyxy(
        cls,
        proposal_id: str,
        source: str,
        label: str,
        score: float | None,
        xyxy: Sequence[float],
        weight_hash: str,
        input_size: int,
        *,
        image_size: tuple[int, int] | None = None,
    ) -> "Proposal":
        if not isinstance(proposal_id, str) or not proposal_id.strip():
            raise ValueError("proposal_id must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        if label not in AIRCRAFT_CLASSES:
            raise ValueError(
                f"Unsupported aircraft class {label!r}; expected one of {AIRCRAFT_CLASSES}"
            )
        if score is not None:
            score = float(score)
            if not math.isfinite(score):
                raise ValueError(f"Proposal score must be finite, got {score!r}")
        if len(xyxy) != 4:
            raise ValueError(f"Expected 4 xyxy coordinates, got {len(xyxy)}")
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"Non-finite box coordinates: {xyxy!r}")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Inverted or degenerate box coordinates: {xyxy!r}")
        if image_size is not None:
            img_w, img_h = float(image_size[0]), float(image_size[1])
            x1 = max(0.0, min(x1, img_w))
            y1 = max(0.0, min(y1, img_h))
            x2 = max(0.0, min(x2, img_w))
            y2 = max(0.0, min(y2, img_h))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"Box becomes degenerate after clamping to {image_size}: {xyxy!r}"
                )
        if int(input_size) < 0:
            raise ValueError(f"input_size must be non-negative, got {input_size}")
        return cls(
            proposal_id=proposal_id.strip(),
            source=source.strip(),
            label=label,
            score=score,
            xyxy=(x1, y1, x2, y2),
            weight_hash=str(weight_hash),
            input_size=int(input_size),
        )


@dataclasses.dataclass(frozen=True)
class MatchingConfig:
    """Size-adaptive geometry matching thresholds."""

    iou_thresholds: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: {
            "<15": 0.35,
            "15-30": 0.45,
            "30-60": 0.50,
            ">60": 0.55,
        }
    )
    centre_pads: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: {
            "<15": 4.0,
            "15-30": 6.0,
            "30-60": 8.0,
            ">60": 12.0,
        }
    )
    localization_iou_floor: float = 0.20
    max_size_ratio: float = 2.5

    def iou_threshold_for(self, bucket: str) -> float:
        return float(self.iou_thresholds.get(bucket, 0.50))

    def centre_pad_for(self, bucket: str) -> float:
        return float(self.centre_pads.get(bucket, 8.0))


@dataclasses.dataclass(frozen=True)
class ProposalCluster:
    """One-to-one cross-source proposal cluster with explicit agreement relation."""

    cluster_id: str
    proposals: tuple[Proposal, ...]
    relation: str

    @property
    def anchor(self) -> Proposal:
        return self.proposals[0]

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(p.source for p in self.proposals)


def _pair_tight_geometry_ok(
    anchor: Proposal, candidate: Proposal, config: MatchingConfig
) -> bool:
    bucket = anchor.size_bucket
    iou = box_iou(anchor.xyxy, candidate.xyxy)
    if iou >= config.iou_threshold_for(bucket):
        return True
    dist = center_distance(anchor.xyxy, candidate.xyxy)
    ratio = relative_size_ratio(anchor.xyxy, candidate.xyxy)
    return (
        iou > 0.0
        and dist <= config.centre_pad_for(bucket)
        and ratio <= config.max_size_ratio
    )


def _pair_cost(
    anchor: Proposal, candidate: Proposal, config: MatchingConfig
) -> float:
    iou = box_iou(anchor.xyxy, candidate.xyxy)
    tight = _pair_tight_geometry_ok(anchor, candidate, config)
    if not tight and iou < config.localization_iou_floor:
        return _FORBIDDEN_COST
    dist = center_distance(anchor.xyxy, candidate.xyxy)
    pad = max(config.centre_pad_for(anchor.size_bucket), 1.0)
    # Lower cost prefers higher IoU and smaller center distance; tight pairs always beat loose ones.
    base = (0.0 if tight else 1.0) + (1.0 - iou) + 0.1 * min(dist / pad, 5.0)
    return base


def _classify_cluster_relation(
    members: Sequence[Proposal], config: MatchingConfig
) -> str:
    if len(members) == 1:
        return f"{members[0].source}_only"
    labels = {p.label for p in members}
    if len(labels) > 1:
        return "class_conflict"
    anchor = members[0]
    for other in members[1:]:
        if not _pair_tight_geometry_ok(anchor, other, config):
            return "localization_conflict"
    return "agree"


def _proposal_sort_key(p: Proposal) -> tuple:
    return (p.xyxy[1], p.xyxy[0], p.xyxy[3], p.xyxy[2], p.source, p.proposal_id)


def match_sources(
    proposals: Sequence[Proposal],
    config: MatchingConfig,
    source_priority: Sequence[str] = DEFAULT_SOURCE_PRIORITY,
) -> list[ProposalCluster]:
    """Deterministically cluster independent detector proposals via one-to-one assignment.

    Sources are merged sequentially in ``source_priority`` order (default
    ``r7 -> r4 -> rfdetr``) using SciPy's ``linear_sum_assignment``. Each cluster
    holds at most one proposal per source and is anchored by its highest-priority
    member.
    """
    if not proposals:
        return []

    by_source: dict[str, list[Proposal]] = {}
    for prop in proposals:
        by_source.setdefault(prop.source, []).append(prop)
    for src in by_source:
        by_source[src].sort(key=_proposal_sort_key)

    ordered_sources: list[str] = [s for s in source_priority if s in by_source]
    remaining = sorted(s for s in by_source if s not in ordered_sources)
    ordered_sources.extend(remaining)

    clusters: list[list[Proposal]] = [[p] for p in by_source[ordered_sources[0]]]

    for src in ordered_sources[1:]:
        incoming = by_source[src]
        if not incoming:
            continue
        if not clusters:
            clusters = [[p] for p in incoming]
            continue

        cost = np.full((len(clusters), len(incoming)), _FORBIDDEN_COST, dtype=np.float64)
        for ci, members in enumerate(clusters):
            anchor = members[0]
            for pi, cand in enumerate(incoming):
                cost[ci, pi] = _pair_cost(anchor, cand, config)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_cols: set[int] = set()
        for ci, pi in zip(row_ind, col_ind):
            if cost[ci, pi] < _FORBIDDEN_COST * 0.5:
                clusters[ci].append(incoming[pi])
                matched_cols.add(int(pi))

        for pi, cand in enumerate(incoming):
            if pi not in matched_cols:
                clusters.append([cand])

    clusters.sort(key=lambda members: _proposal_sort_key(members[0]))

    output: list[ProposalCluster] = []
    for idx, members in enumerate(clusters):
        relation = _classify_cluster_relation(members, config)
        output.append(
            ProposalCluster(
                cluster_id=f"c{idx:04d}",
                proposals=tuple(members),
                relation=relation,
            )
        )
    return output
