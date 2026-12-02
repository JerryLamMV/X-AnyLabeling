"""Shared decision and metadata contracts for the aircraft cascade pipeline."""

from __future__ import annotations

import dataclasses

IMAGE_ROUTES: tuple[str, ...] = (
    "auto_accept",
    "review_required",
    "review_no_detection",
    "review_error",
)

ACCEPTANCE_TIERS: tuple[str, ...] = (
    "auto_accept",
    "review_consensus",
    "review_rescue",
)


@dataclasses.dataclass(frozen=True)
class ObjectDecision:
    """Routing decision for a single candidate object."""

    proposal_id: str
    acceptance_tier: str
    reason: str
    auto_exportable: bool

    def __post_init__(self) -> None:
        if self.acceptance_tier not in ACCEPTANCE_TIERS:
            raise ValueError(
                f"Invalid acceptance_tier {self.acceptance_tier!r}; expected {ACCEPTANCE_TIERS}"
            )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ImageDecision:
    """Image-level routing decision aggregated from object decisions."""

    image_route: str
    review_required: bool
    auto_exportable: bool
    objects: tuple[ObjectDecision, ...] = ()
    audit_selected: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if self.image_route not in IMAGE_ROUTES:
            raise ValueError(
                f"Invalid image_route {self.image_route!r}; expected {IMAGE_ROUTES}"
            )

    def to_dict(self) -> dict:
        return {
            "image_route": self.image_route,
            "review_required": self.review_required,
            "auto_exportable": self.auto_exportable,
            "audit_selected": self.audit_selected,
            "reason": self.reason,
            "objects": [obj.to_dict() for obj in self.objects],
        }


def build_pipeline_metadata(
    *,
    image_route: str,
    review_required: bool,
    domain_id: str,
    pipeline_run_id: str,
    source_shapes_hash: str,
    auto_exportable: bool = False,
    audit_selected: bool = False,
    reason: str = "",
) -> dict:
    """Build the canonical top-level JSON ``pipeline`` dictionary."""
    if image_route not in IMAGE_ROUTES:
        raise ValueError(f"Unsupported image_route: {image_route!r}")
    return {
        "image_route": image_route,
        "review_required": bool(review_required),
        "auto_exportable": bool(auto_exportable),
        "audit_selected": bool(audit_selected),
        "domain_id": domain_id,
        "pipeline_run_id": pipeline_run_id,
        "source_shapes_hash": source_shapes_hash,
        "reason": reason,
    }
