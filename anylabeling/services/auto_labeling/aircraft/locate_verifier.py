"""LocateAnything crop dual-prompt verifier and full-image fallback candidate finder."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage

from . import AIRCRAFT_CLASSES, AIRCRAFT_PROMPTS
from .proposals import (
    Proposal,
    box_iou,
    center_distance,
    relative_size_ratio,
    size_bucket,
)


@dataclasses.dataclass(frozen=True)
class CropConfig:
    """Cropping, bounded upscaling, and degenerate full-crop filter parameters."""

    factor: float = 2.5
    min_side: int = 128
    upscale: float = 4.0
    max_upscaled_side: int = 1024
    degenerate_fraction: float = 0.90

    def __post_init__(self) -> None:
        if self.factor <= 0 or self.min_side <= 0 or self.upscale <= 0:
            raise ValueError("CropConfig numeric parameters must be positive")
        if self.max_upscaled_side <= 0:
            raise ValueError("max_upscaled_side must be positive")
        if not (0.0 < self.degenerate_fraction <= 1.0):
            raise ValueError("degenerate_fraction must be in (0, 1]")


@dataclasses.dataclass(frozen=True)
class LocateGeometryGate:
    """Calibrated geometry acceptance thresholds for LocateAnything verification."""

    iou_thresholds: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: {
            "<15": 0.30,
            "15-30": 0.40,
            "30-60": 0.45,
            ">60": 0.50,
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
    max_size_ratio: float = 2.5

    def iou_threshold_for(self, bucket: str) -> float:
        return float(self.iou_thresholds.get(bucket, 0.45))

    def centre_pad_for(self, bucket: str) -> float:
        return float(self.centre_pads.get(bucket, 8.0))


@dataclasses.dataclass(frozen=True)
class PromptEvidence:
    """Structured outcome of a single LocateAnything prompt query."""

    prompt: str
    response_status: str  # ok | empty | invalid | failed
    passed: bool
    best_iou: float | None
    centre_ok: bool
    boxes: tuple[tuple[float, float, float, float], ...]
    best_box: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "response_status": self.response_status,
            "passed": self.passed,
            "best_iou": self.best_iou,
            "centre_ok": self.centre_ok,
            "boxes": [list(b) for b in self.boxes],
            "best_box": list(self.best_box) if self.best_box else None,
        }


@dataclasses.dataclass(frozen=True)
class LocateVerdict:
    """Combined dual-prompt verdict for a single proposal."""

    status: str
    expected_evidence: PromptEvidence
    alternate_evidence: PromptEvidence
    refined_xyxy: tuple[float, float, float, float] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "expected_evidence": self.expected_evidence.to_dict(),
            "alternate_evidence": self.alternate_evidence.to_dict(),
            "refined_xyxy": list(self.refined_xyxy) if self.refined_xyxy else None,
        }


def validate_loopback_server_url(server_url: str) -> str:
    """Strictly require http(s)://127.0.0.1[:port] so images never leave localhost."""
    if not isinstance(server_url, str) or not server_url.strip():
        raise ValueError("LocateAnything server_url must be a 127.0.0.1 URL")
    parsed = urlparse(server_url.strip())
    if parsed.scheme not in ("http", "https") or parsed.hostname != "127.0.0.1":
        raise ValueError(
            f"LocateAnything server_url must strictly target 127.0.0.1, got {server_url!r}"
        )
    return server_url.strip().rstrip("/")


def _extract_valid_xyxy_boxes(
    shapes: Sequence[Any],
    max_w: float,
    max_h: float,
    *,
    degenerate_fraction: float | None = None,
) -> tuple[list[tuple[float, float, float, float]], bool]:
    """Extract finite positive xyxy boxes and filter full-crop degenerate responses.

    Returns ``(valid_boxes, had_invalid_shape)``.
    """
    valid: list[tuple[float, float, float, float]] = []
    had_invalid = False
    frame_area = max_w * max_h
    for sh in shapes:
        points = getattr(sh, "points", None)
        if not points or len(points) < 2:
            had_invalid = True
            continue
        try:
            xs = [float(p.x()) for p in points]
            ys = [float(p.y()) for p in points]
        except Exception:
            had_invalid = True
            continue
        if not all(math.isfinite(v) for v in (*xs, *ys)):
            had_invalid = True
            continue
        x1 = max(0.0, min(min(xs), max_w))
        y1 = max(0.0, min(min(ys), max_h))
        x2 = max(0.0, min(max(xs), max_w))
        y2 = max(0.0, min(max(ys), max_h))
        if x2 <= x1 or y2 <= y1:
            had_invalid = True
            continue
        if degenerate_fraction is not None and frame_area > 0.0:
            box_area = (x2 - x1) * (y2 - y1)
            if (box_area / frame_area) >= degenerate_fraction:
                continue
        valid.append((x1, y1, x2, y2))
    return valid, had_invalid


class LocateVerifier:
    """Dual-prompt LocateAnything verifier built on top of the safe RemoteServer client."""

    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8000",
        *,
        timeout: int = 180,
        crop_config: CropConfig | None = None,
        geometry_gate: LocateGeometryGate | None = None,
        client: Any = None,
        on_message=None,
    ) -> None:
        self.server_url = validate_loopback_server_url(server_url)
        self.timeout = int(timeout)
        self.crop_config = crop_config or CropConfig()
        self.geometry_gate = geometry_gate or LocateGeometryGate()
        self._client = client
        self._on_message = on_message or (lambda _msg: None)

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        from ..remote_server import RemoteServer

        client = RemoteServer(
            {
                "type": "remote_server",
                "display_name": "LocateAnything Verifier",
                "server_url": self.server_url,
                "timeout": self.timeout,
            },
            on_message=self._on_message,
        )
        client.set_model_id("locateanything")
        client.set_task("grounding")
        self._client = client
        return self._client

    def crop_for_proposal(
        self, image: QImage, proposal: Proposal
    ) -> tuple[QImage, tuple[int, int, int, int], float, float]:
        """Crop around proposal with boundary clamping and max_upscaled_side cap."""
        img_w, img_h = image.width(), image.height()
        if img_w <= 0 or img_h <= 0:
            raise ValueError("Image for LocateAnything crop is empty")

        x1, y1, x2, y2 = proposal.xyxy
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = x2 - x1
        bh = y2 - y1
        side_w = max(bw * self.crop_config.factor, float(self.crop_config.min_side))
        side_h = max(bh * self.crop_config.factor, float(self.crop_config.min_side))

        crop_x1 = max(0, int(math.floor(cx - 0.5 * side_w)))
        crop_y1 = max(0, int(math.floor(cy - 0.5 * side_h)))
        crop_x2 = min(img_w, int(math.ceil(cx + 0.5 * side_w)))
        crop_y2 = min(img_h, int(math.ceil(cy + 0.5 * side_h)))
        if crop_x2 <= crop_x1:
            crop_x1, crop_x2 = 0, img_w
        if crop_y2 <= crop_y1:
            crop_y1, crop_y2 = 0, img_h

        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        cropped = image.copy(crop_x1, crop_y1, crop_w, crop_h)

        longest = max(crop_w, crop_h)
        if longest >= self.crop_config.max_upscaled_side:
            scale = 1.0
        else:
            scale = min(
                self.crop_config.upscale,
                self.crop_config.max_upscaled_side / float(longest),
            )
        scaled_w = max(1, int(round(crop_w * scale)))
        scaled_h = max(1, int(round(crop_h * scale)))
        if scaled_w != crop_w or scaled_h != crop_h:
            cropped = cropped.scaled(
                scaled_w,
                scaled_h,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        scale_x = crop_w / float(cropped.width())
        scale_y = crop_h / float(cropped.height())
        return cropped, (crop_x1, crop_y1, crop_x2, crop_y2), scale_x, scale_y

    def _query_crop_prompt(
        self,
        crop_img: QImage,
        crop_origin: tuple[int, int, int, int],
        scale_x: float,
        scale_y: float,
        img_w: int,
        img_h: int,
        proposal: Proposal,
        prompt: str,
    ) -> PromptEvidence:
        client = self._ensure_client()
        try:
            result = client.predict_shapes(
                crop_img, image_path=None, text_prompt=prompt
            )
        except Exception:
            return PromptEvidence(
                prompt=prompt,
                response_status="failed",
                passed=False,
                best_iou=None,
                centre_ok=False,
                boxes=(),
            )
        if result is None or getattr(result, "failed", False):
            return PromptEvidence(
                prompt=prompt,
                response_status="failed",
                passed=False,
                best_iou=None,
                centre_ok=False,
                boxes=(),
            )

        cw, ch = float(crop_img.width()), float(crop_img.height())
        crop_boxes, had_invalid = _extract_valid_xyxy_boxes(
            result.shapes or [],
            cw,
            ch,
            degenerate_fraction=self.crop_config.degenerate_fraction,
        )
        if had_invalid and not crop_boxes:
            return PromptEvidence(
                prompt=prompt,
                response_status="invalid",
                passed=False,
                best_iou=None,
                centre_ok=False,
                boxes=(),
            )
        if not crop_boxes:
            return PromptEvidence(
                prompt=prompt,
                response_status="empty",
                passed=False,
                best_iou=None,
                centre_ok=False,
                boxes=(),
            )

        ox, oy = float(crop_origin[0]), float(crop_origin[1])
        mapped_boxes: list[tuple[float, float, float, float]] = []
        for bx1, by1, bx2, by2 in crop_boxes:
            mx1 = max(0.0, min(ox + bx1 * scale_x, float(img_w)))
            my1 = max(0.0, min(oy + by1 * scale_y, float(img_h)))
            mx2 = max(0.0, min(ox + bx2 * scale_x, float(img_w)))
            my2 = max(0.0, min(oy + by2 * scale_y, float(img_h)))
            if mx2 > mx1 and my2 > my1:
                mapped_boxes.append((mx1, my1, mx2, my2))

        if not mapped_boxes:
            return PromptEvidence(
                prompt=prompt,
                response_status="empty",
                passed=False,
                best_iou=None,
                centre_ok=False,
                boxes=(),
            )

        bucket = proposal.size_bucket
        iou_thr = self.geometry_gate.iou_threshold_for(bucket)
        centre_pad = self.geometry_gate.centre_pad_for(bucket)
        best_box: tuple[float, float, float, float] | None = None
        best_iou = -1.0
        best_centre_ok = False
        passed = False

        for box in mapped_boxes:
            cur_iou = box_iou(proposal.xyxy, box)
            dist = center_distance(proposal.xyxy, box)
            ratio = relative_size_ratio(proposal.xyxy, box)
            c_ok = (
                cur_iou > 0.0
                and dist <= centre_pad
                and ratio <= self.geometry_gate.max_size_ratio
            )
            box_passes = cur_iou >= iou_thr or c_ok
            if cur_iou > best_iou or (box_passes and not passed):
                best_iou = cur_iou
                best_box = box
                best_centre_ok = c_ok
            if box_passes:
                passed = True

        return PromptEvidence(
            prompt=prompt,
            response_status="ok",
            passed=passed,
            best_iou=best_iou if best_iou >= 0.0 else None,
            centre_ok=best_centre_ok,
            boxes=tuple(mapped_boxes),
            best_box=best_box,
        )

    def verify(self, image: QImage, proposal: Proposal) -> LocateVerdict:
        """Run dual-prompt FixedWing + MultRotor crop verification for one proposal."""
        crop_img, crop_origin, scale_x, scale_y = self.crop_for_proposal(
            image, proposal
        )
        img_w, img_h = image.width(), image.height()

        # Always query FixedWing then MultRotor deterministically, once each (no auto-retry).
        evidence_by_class: dict[str, PromptEvidence] = {}
        for cls_name in AIRCRAFT_CLASSES:
            prompt = AIRCRAFT_PROMPTS[cls_name]
            evidence_by_class[cls_name] = self._query_crop_prompt(
                crop_img,
                crop_origin,
                scale_x,
                scale_y,
                img_w,
                img_h,
                proposal,
                prompt,
            )

        expected_cls = proposal.label
        alternate_cls = (
            "MultRotor" if expected_cls == "FixedWing" else "FixedWing"
        )
        expected_ev = evidence_by_class[expected_cls]
        alternate_ev = evidence_by_class[alternate_cls]

        if expected_ev.response_status in ("failed", "invalid") or (
            alternate_ev.response_status in ("failed", "invalid")
        ):
            return LocateVerdict(
                status="verification_unavailable",
                expected_evidence=expected_ev,
                alternate_evidence=alternate_ev,
                refined_xyxy=None,
            )
        if expected_ev.passed and not alternate_ev.passed:
            return LocateVerdict(
                status="supported",
                expected_evidence=expected_ev,
                alternate_evidence=alternate_ev,
                refined_xyxy=expected_ev.best_box,
            )
        if not expected_ev.passed and alternate_ev.passed:
            return LocateVerdict(
                status="la_class_conflict",
                expected_evidence=expected_ev,
                alternate_evidence=alternate_ev,
                refined_xyxy=None,
            )
        if expected_ev.passed and alternate_ev.passed:
            return LocateVerdict(
                status="la_class_ambiguous",
                expected_evidence=expected_ev,
                alternate_evidence=alternate_ev,
                refined_xyxy=None,
            )
        if expected_ev.boxes:
            return LocateVerdict(
                status="la_localization_conflict",
                expected_evidence=expected_ev,
                alternate_evidence=alternate_ev,
                refined_xyxy=None,
            )
        return LocateVerdict(
            status="suspected_fp",
            expected_evidence=expected_ev,
            alternate_evidence=alternate_ev,
            refined_xyxy=None,
        )

    def full_image_candidates(
        self, image: QImage, image_sha256: str
    ) -> tuple[list[Proposal], list[dict[str, Any]], bool]:
        """Run dual-prompt full-image query when all detectors produced zero candidates.

        Returns ``(proposals, verification_logs, had_failure)``.
        """
        client = self._ensure_client()
        img_w, img_h = float(image.width()), float(image.height())
        proposals: list[Proposal] = []
        logs: list[dict[str, Any]] = []
        had_failure = False
        counter = 0

        for cls_name in AIRCRAFT_CLASSES:
            prompt = AIRCRAFT_PROMPTS[cls_name]
            try:
                result = client.predict_shapes(
                    image, image_path=None, text_prompt=prompt
                )
            except Exception:
                had_failure = True
                logs.append({"prompt": prompt, "mode": "full_image", "status": "failed"})
                continue
            if result is None or getattr(result, "failed", False):
                had_failure = True
                logs.append({"prompt": prompt, "mode": "full_image", "status": "failed"})
                continue
            boxes, had_invalid = _extract_valid_xyxy_boxes(
                result.shapes or [],
                img_w,
                img_h,
                degenerate_fraction=self.crop_config.degenerate_fraction,
            )
            if had_invalid and not boxes:
                had_failure = True
                logs.append({"prompt": prompt, "mode": "full_image", "status": "invalid"})
                continue
            logs.append(
                {
                    "prompt": prompt,
                    "mode": "full_image",
                    "status": "ok" if boxes else "empty",
                    "count": len(boxes),
                }
            )
            for box in boxes:
                try:
                    proposals.append(
                        Proposal.from_xyxy(
                            proposal_id=f"la_full_{image_sha256[:8]}_{counter:04d}",
                            source="la_full",
                            label=cls_name,
                            score=None,
                            xyxy=box,
                            weight_hash="locateanything",
                            input_size=int(max(img_w, img_h)),
                            image_size=(int(img_w), int(img_h)),
                        )
                    )
                    counter += 1
                except ValueError:
                    continue
        return proposals, logs, had_failure
