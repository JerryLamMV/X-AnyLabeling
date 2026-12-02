"""Tiered aircraft cascade pseudo-model implementing X-AnyLabeling's Model interface."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from PyQt6 import QtCore
from PyQt6.QtGui import QImage

from anylabeling.views.labeling.shape import Shape

from ..model import Model
from ..types import AutoLabelingResult
from .audit import AuditWriter
from .contracts import ImageDecision, ObjectDecision, build_pipeline_metadata
from .detectors import DetectorExecutionError, DetectorPort, build_detector_from_spec
from .domain import (
    DOMAIN_MANIFEST_FILENAME,
    ImageContext,
    build_image_context,
    load_domain_manifest,
)
from .locate_verifier import CropConfig, LocateGeometryGate, LocateVerdict, LocateVerifier
from .policy import DomainPolicy, load_released_policy, stratum_key
from .proposals import MatchingConfig, Proposal, ProposalCluster, match_sources
from .router import evaluate_object_decision, route_image
from .triggers import (
    TriggerPolicy,
    is_audit_selected,
    merge_detector_evidence,
    should_run_rfdetr,
)


def _fallback_shapes_hash(shapes: Sequence[dict[str, Any]]) -> str:
    """Deterministic fallback hash used before Task 6 persistence module is imported."""
    normalized = []
    for item in shapes:
        points = [
            [round(float(pt[0]), 3), round(float(pt[1]), 3)]
            for pt in item.get("points", [])
        ]
        proposal_id = item.get("proposal_id")
        if proposal_id is None and isinstance(item.get("other_data"), dict):
            proposal_id = item["other_data"].get("proposal_id")
        normalized.append(
            {
                "label": item.get("label"),
                "shape_type": item.get("shape_type", "rectangle"),
                "points": points,
                "group_id": item.get("group_id"),
                "difficult": bool(item.get("difficult", False)),
                "description": item.get("description") or "",
                "review_status": item.get("review_status", "pending"),
                "proposal_id": proposal_id,
            }
        )
    normalized.sort(key=lambda row: json.dumps(row, sort_keys=True))
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_shapes_hash(shapes: Sequence[dict[str, Any]]) -> str:
    try:
        from .persistence import canonical_shapes_hash

        return canonical_shapes_hash(shapes)
    except ImportError:
        return _fallback_shapes_hash(shapes)


def _xyxy_to_rectangle_shape(
    *,
    label: str,
    score: float | None,
    xyxy: tuple[float, float, float, float],
    other_data: dict[str, Any],
) -> Shape:
    x1, y1, x2, y2 = xyxy
    shape = Shape(
        label=label,
        score=score,
        shape_type="rectangle",
        description="",
    )
    shape.add_point(QtCore.QPointF(x1, y1))
    shape.add_point(QtCore.QPointF(x2, y1))
    shape.add_point(QtCore.QPointF(x2, y2))
    shape.add_point(QtCore.QPointF(x1, y2))
    shape.other_data.update(other_data)
    return shape


class AircraftCascade(Model):
    """Serial multi-detector cascade for FixedWing / MultRotor auto-labeling."""

    class Meta(Model.Meta):
        required_config_names = ["type", "name", "display_name"]
        widgets = ["button_run"]
        output_modes = {"rectangle": "Rectangle"}
        default_output_mode = "rectangle"

    def __init__(self, model_config, on_message) -> None:
        super().__init__(model_config, on_message)
        self.replace = False
        self.pipeline_run_id = str(
            self.config.get("pipeline_run_id") or f"run_{uuid.uuid4().hex[:12]}"
        )
        self.manifest_path = (
            Path(self.config["domain_manifest_path"])
            if self.config.get("domain_manifest_path")
            else None
        )
        self.policy_dir = (
            Path(self.config["policy_dir"])
            if self.config.get("policy_dir")
            else None
        )
        matching_cfg = self.config.get("matching") or {}
        self.matching_config = MatchingConfig(
            iou_thresholds=matching_cfg.get(
                "iou_thresholds",
                {"<15": 0.35, "15-30": 0.45, "30-60": 0.50, ">60": 0.55},
            ),
            centre_pads=matching_cfg.get(
                "centre_pads",
                {"<15": 4.0, "15-30": 6.0, "30-60": 8.0, ">60": 12.0},
            ),
            localization_iou_floor=float(
                matching_cfg.get("localization_iou_floor", 0.20)
            ),
            max_size_ratio=float(matching_cfg.get("max_size_ratio", 2.5)),
        )

        detector_specs = self.config.get("detectors") or []
        if not detector_specs:
            raise ValueError("aircraft_cascade requires at least one detector entry")

        seen_sources: set[str] = set()
        self.detectors: list[DetectorPort] = []
        for spec in detector_specs:
            detector = build_detector_from_spec(spec, on_message=self.on_message)
            if detector.source in seen_sources:
                raise ValueError(f"Duplicate detector source: {detector.source!r}")
            seen_sources.add(detector.source)
            self.detectors.append(detector)

        self.rfdetr_reviewer: DetectorPort | None = None
        rf_spec = self.config.get("rfdetr_reviewer")
        if rf_spec:
            reviewer = build_detector_from_spec(rf_spec, on_message=self.on_message)
            if reviewer.source in seen_sources:
                raise ValueError(f"Duplicate detector source: {reviewer.source!r}")
            seen_sources.add(reviewer.source)
            self.rfdetr_reviewer = reviewer

        self.locate_verifier: LocateVerifier | None = None
        la_spec = self.config.get("locate_verifier")
        if la_spec:
            if isinstance(la_spec, LocateVerifier):
                self.locate_verifier = la_spec
            elif isinstance(la_spec, dict) and la_spec.get("instance") is not None:
                self.locate_verifier = la_spec["instance"]
            elif isinstance(la_spec, dict):
                crop_d = la_spec.get("crop") or {}
                gate_d = la_spec.get("geometry_gate") or {}
                self.locate_verifier = LocateVerifier(
                    server_url=str(la_spec.get("server_url", "http://127.0.0.1:8000")),
                    timeout=int(la_spec.get("timeout", 180)),
                    crop_config=CropConfig(**crop_d) if crop_d else CropConfig(),
                    geometry_gate=LocateGeometryGate(**gate_d) if gate_d else LocateGeometryGate(),
                    on_message=self.on_message,
                )

        trig_cfg = self.config.get("trigger_policy") or {}
        self.trigger_policy = TriggerPolicy(
            calibration=bool(trig_cfg.get("calibration", True)),
            review_small_objects=bool(trig_cfg.get("review_small_objects", True)),
            review_low_margin=bool(trig_cfg.get("review_low_margin", True)),
            small_buckets=tuple(trig_cfg.get("small_buckets", ("<15", "15-30"))),
            low_margin_score=float(trig_cfg.get("low_margin_score", 0.50)),
            audit_rate=float(trig_cfg.get("audit_rate", 0.05)),
            audit_seed=int(trig_cfg.get("audit_seed", 20261202)),
        )

        self._audit_writer: AuditWriter | None = None
        if self.config.get("audit_run_dir"):
            all_sources = [d.source for d in self.detectors]
            if self.rfdetr_reviewer is not None:
                all_sources.append(self.rfdetr_reviewer.source)
            self._audit_writer = AuditWriter.create(
                Path(self.config["audit_run_dir"]),
                {
                    "pipeline_run_id": self.pipeline_run_id,
                    "model_type": "aircraft_cascade",
                    "sources": all_sources,
                    "weight_hashes": self.get_weight_hashes(),
                    "mode": "calibration" if self.trigger_policy.calibration else "stable",
                },
            )

    def get_weight_hashes(self) -> dict[str, str]:
        hashes = {d.source: d.weight_hash for d in self.detectors}
        if self.rfdetr_reviewer is not None:
            hashes[self.rfdetr_reviewer.source] = self.rfdetr_reviewer.weight_hash
        return hashes

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_event is not None and self._cancel_event.is_set())

    def _error_result(
        self,
        filename: str | None,
        reason: str,
        *,
        domain_id: str = "unknown:unknown:0x0",
        image_sha256: str = "",
        timings_ms: dict[str, float] | None = None,
    ) -> AutoLabelingResult:
        pipeline_meta = build_pipeline_metadata(
            image_route="review_error",
            review_required=True,
            auto_exportable=False,
            domain_id=domain_id,
            pipeline_run_id=self.pipeline_run_id,
            source_shapes_hash=_compute_shapes_hash([]),
            reason=reason,
        )
        if self._audit_writer is not None:
            self._audit_writer.append(
                "decisions",
                {
                    "pipeline_run_id": self.pipeline_run_id,
                    "image_path": str(filename) if filename else "",
                    "image_sha256": image_sha256,
                    "domain_id": domain_id,
                    "image_route": "review_error",
                    "review_required": True,
                    "auto_exportable": False,
                    "reason": reason,
                    "source_shapes_hash": pipeline_meta["source_shapes_hash"],
                    "emitted_shapes": [],
                    "timings_ms": timings_ms or {},
                },
            )
        result = AutoLabelingResult(
            [],
            replace=False,
            image_path=filename,
            image_metadata={"pipeline": pipeline_meta},
        )
        result.failed = True
        return result

    def _build_cluster_shapes_and_decisions(
        self,
        clusters: Sequence[ProposalCluster],
        context: ImageContext,
        divergence_flags: dict[str, list[str]] | None = None,
        verdicts_by_proposal_id: dict[str, LocateVerdict] | None = None,
        la_full_proposals: Sequence[Proposal] = (),
        policy: DomainPolicy | None = None,
        calibration: bool = True,
        audit_selected: bool = False,
    ) -> tuple[list[Shape], ImageDecision]:
        shapes: list[Shape] = []
        obj_decisions: list[ObjectDecision] = []
        divergence_flags = divergence_flags or {}
        verdicts_by_proposal_id = verdicts_by_proposal_id or {}

        for cluster in clusters:
            anchor = cluster.anchor
            sources_meta = [
                {"source": p.source, "weight_hash": p.weight_hash}
                for p in cluster.proposals
            ]
            source_scores = {p.source: p.score for p in cluster.proposals}
            verdict = verdicts_by_proposal_id.get(anchor.proposal_id)

            obj_dec = evaluate_object_decision(
                cluster, verdict, policy, calibration=calibration
            )
            obj_decisions.append(obj_dec)

            box_xyxy = anchor.xyxy
            box_source = anchor.source
            if policy is not None and policy.released:
                rule = policy.strata.get(stratum_key(anchor.label, anchor.size_bucket))
                if (
                    rule is not None
                    and rule.box_source == "la_refined"
                    and verdict is not None
                    and verdict.status == "supported"
                    and verdict.refined_xyxy is not None
                ):
                    box_xyxy = verdict.refined_xyxy
                    box_source = "la_refined"

            other_data = {
                "review_status": "pending",
                "proposal_id": anchor.proposal_id,
                "proposal_sources": sources_meta,
                "source_scores": source_scores,
                "detector_relation": cluster.relation,
                "divergence_flags": list(divergence_flags.get(cluster.cluster_id, [])),
                "la_verdict": verdict.status if verdict is not None else "not_run",
                "la_class_evidence": (
                    {
                        "expected": verdict.expected_evidence.to_dict(),
                        "alternate": verdict.alternate_evidence.to_dict(),
                    }
                    if verdict is not None
                    else None
                ),
                "acceptance_tier": obj_dec.acceptance_tier,
                "pipeline_run_id": self.pipeline_run_id,
                "domain_id": context.domain_id,
                "box_source": box_source,
            }
            shapes.append(
                _xyxy_to_rectangle_shape(
                    label=anchor.label,
                    score=anchor.score,
                    xyxy=box_xyxy,
                    other_data=other_data,
                )
            )

        for la_prop in la_full_proposals:
            obj_decisions.append(
                ObjectDecision(
                    proposal_id=la_prop.proposal_id,
                    acceptance_tier="review_rescue",
                    reason="la_only_possible_fn",
                    auto_exportable=False,
                )
            )
            other_data = {
                "review_status": "pending",
                "proposal_id": la_prop.proposal_id,
                "proposal_sources": [
                    {"source": "la_full", "weight_hash": la_prop.weight_hash}
                ],
                "source_scores": {"la_full": None},
                "detector_relation": "la_only",
                "divergence_flags": ["la_only_possible_fn"],
                "la_verdict": "la_only_possible_fn",
                "la_class_evidence": None,
                "acceptance_tier": "review_rescue",
                "pipeline_run_id": self.pipeline_run_id,
                "domain_id": context.domain_id,
                "box_source": "la_full",
            }
            shapes.append(
                _xyxy_to_rectangle_shape(
                    label=la_prop.label,
                    score=None,
                    xyxy=la_prop.xyxy,
                    other_data=other_data,
                )
            )

        decision = route_image(
            obj_decisions,
            policy,
            calibration=calibration,
            audit_selected=audit_selected,
        )
        return shapes, decision

    def predict_shapes(self, image, filename=None) -> AutoLabelingResult:
        """Run serial dual-YOLO cascade and return non-destructive calibration results."""
        t_start = time.perf_counter()
        timings_ms: dict[str, float] = {}

        if not filename:
            return self._error_result(filename, "missing_filename")
        img_path = Path(filename)
        if not img_path.is_file():
            return self._error_result(filename, f"image_not_found:{filename}")

        try:
            manifest = load_domain_manifest(img_path.parent, self.manifest_path)
            context = build_image_context(img_path, manifest)
        except Exception as exc:
            return self._error_result(filename, f"image_context_error:{exc}")

        all_proposals: list[Proposal] = []
        for detector in self.detectors:
            if self._is_cancelled():
                timings_ms["total"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._error_result(
                    filename,
                    "cancelled",
                    domain_id=context.domain_id,
                    image_sha256=context.sha256,
                    timings_ms=timings_ms,
                )
            t0 = time.perf_counter()
            try:
                props = detector.predict(image, filename)
            except Exception as exc:
                timings_ms[detector.source] = round(
                    (time.perf_counter() - t0) * 1000.0, 2
                )
                timings_ms["total"] = round(
                    (time.perf_counter() - t_start) * 1000.0, 2
                )
                return self._error_result(
                    filename,
                    f"detector_failed:{detector.source}:{exc}",
                    domain_id=context.domain_id,
                    image_sha256=context.sha256,
                    timings_ms=timings_ms,
                )
            timings_ms[detector.source] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )
            all_proposals.extend(props)
            if self._audit_writer is not None:
                self._audit_writer.append(
                    "proposals",
                    {
                        "pipeline_run_id": self.pipeline_run_id,
                        "image_path": str(img_path),
                        "image_sha256": context.sha256,
                        "domain_id": context.domain_id,
                        "source": detector.source,
                        "weight_hash": detector.weight_hash,
                        "input_size": detector.input_size,
                        "elapsed_ms": timings_ms[detector.source],
                        "proposals": [p.to_dict() for p in props],
                    },
                )

        released_policy = load_released_policy(
            context, self.get_weight_hashes(), policy_dir=self.policy_dir
        )
        effective_calibration = (
            self.trigger_policy.calibration
            or released_policy is None
            or not released_policy.released
        )
        effective_trigger = (
            released_policy.trigger_policy
            if (not effective_calibration and released_policy is not None)
            else self.trigger_policy
        )
        effective_matching = (
            released_policy.matching_config
            if (not effective_calibration and released_policy is not None)
            else self.matching_config
        )

        yolo_clusters = match_sources(all_proposals, effective_matching)
        rf_proposals: list[Proposal] = []
        audit_policy_id = (
            released_policy.policy_id if released_policy is not None else context.domain_id
        )
        audit_selected = is_audit_selected(
            audit_policy_id,
            effective_trigger.audit_seed,
            context.sha256,
            effective_trigger.audit_rate,
        )
        if self.rfdetr_reviewer is not None and should_run_rfdetr(
            yolo_clusters,
            effective_trigger if not effective_calibration else self.trigger_policy,
            audit_selected=audit_selected,
        ):
            if self._is_cancelled():
                timings_ms["total"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._error_result(
                    filename,
                    "cancelled",
                    domain_id=context.domain_id,
                    image_sha256=context.sha256,
                    timings_ms=timings_ms,
                )
            t_rf = time.perf_counter()
            try:
                rf_proposals = self.rfdetr_reviewer.predict(image, filename)
            except Exception as exc:
                timings_ms[self.rfdetr_reviewer.source] = round(
                    (time.perf_counter() - t_rf) * 1000.0, 2
                )
                timings_ms["total"] = round(
                    (time.perf_counter() - t_start) * 1000.0, 2
                )
                return self._error_result(
                    filename,
                    f"detector_failed:{self.rfdetr_reviewer.source}:{exc}",
                    domain_id=context.domain_id,
                    image_sha256=context.sha256,
                    timings_ms=timings_ms,
                )
            timings_ms[self.rfdetr_reviewer.source] = round(
                (time.perf_counter() - t_rf) * 1000.0, 2
            )
            if self._audit_writer is not None:
                self._audit_writer.append(
                    "proposals",
                    {
                        "pipeline_run_id": self.pipeline_run_id,
                        "image_path": str(img_path),
                        "image_sha256": context.sha256,
                        "domain_id": context.domain_id,
                        "source": self.rfdetr_reviewer.source,
                        "weight_hash": self.rfdetr_reviewer.weight_hash,
                        "input_size": self.rfdetr_reviewer.input_size,
                        "elapsed_ms": timings_ms[self.rfdetr_reviewer.source],
                        "proposals": [p.to_dict() for p in rf_proposals],
                    },
                )

        clusters, divergence_flags = merge_detector_evidence(
            all_proposals, rf_proposals, effective_matching
        )

        verdicts_by_pid: dict[str, LocateVerdict] = {}
        la_full_proposals: list[Proposal] = []
        if self.locate_verifier is not None:
            # Always load from img_path so batch runs never crop the wrong GUI image.
            crop_source_qimage = QImage(str(img_path))
            if crop_source_qimage.isNull() and isinstance(image, QImage) and not image.isNull():
                crop_source_qimage = image
            t_la = time.perf_counter()
            if clusters:
                for cluster in clusters:
                    if self._is_cancelled():
                        timings_ms["total"] = round(
                            (time.perf_counter() - t_start) * 1000.0, 2
                        )
                        return self._error_result(
                            filename,
                            "cancelled",
                            domain_id=context.domain_id,
                            image_sha256=context.sha256,
                            timings_ms=timings_ms,
                        )
                    verdict = self.locate_verifier.verify(
                        crop_source_qimage, cluster.anchor
                    )
                    verdicts_by_pid[cluster.anchor.proposal_id] = verdict
                    if self._audit_writer is not None:
                        self._audit_writer.append(
                            "verifications",
                            {
                                "pipeline_run_id": self.pipeline_run_id,
                                "image_path": str(img_path),
                                "image_sha256": context.sha256,
                                "domain_id": context.domain_id,
                                "proposal_id": cluster.anchor.proposal_id,
                                "expected_label": cluster.anchor.label,
                                "verdict": verdict.to_dict(),
                            },
                        )
            else:
                la_full_proposals, full_logs, _had_fail = (
                    self.locate_verifier.full_image_candidates(
                        crop_source_qimage, context.sha256
                    )
                )
                if self._audit_writer is not None:
                    self._audit_writer.append(
                        "verifications",
                        {
                            "pipeline_run_id": self.pipeline_run_id,
                            "image_path": str(img_path),
                            "image_sha256": context.sha256,
                            "domain_id": context.domain_id,
                            "mode": "full_image_rescue",
                            "queries": full_logs,
                            "found_count": len(la_full_proposals),
                        },
                    )
            timings_ms["locateanything"] = round(
                (time.perf_counter() - t_la) * 1000.0, 2
            )

        shapes, decision = self._build_cluster_shapes_and_decisions(
            clusters,
            context,
            divergence_flags=divergence_flags,
            verdicts_by_proposal_id=verdicts_by_pid,
            la_full_proposals=la_full_proposals,
            policy=released_policy,
            calibration=effective_calibration,
            audit_selected=audit_selected,
        )
        emitted_dicts = [shape.to_dict() for shape in shapes]
        shapes_hash = _compute_shapes_hash(emitted_dicts)
        timings_ms["total"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        pipeline_meta = build_pipeline_metadata(
            image_route=decision.image_route,
            review_required=decision.review_required,
            auto_exportable=decision.auto_exportable,
            audit_selected=decision.audit_selected,
            domain_id=context.domain_id,
            pipeline_run_id=self.pipeline_run_id,
            source_shapes_hash=shapes_hash,
            reason=decision.reason,
        )

        if self._audit_writer is not None:
            self._audit_writer.append(
                "decisions",
                {
                    "pipeline_run_id": self.pipeline_run_id,
                    "image_path": str(img_path),
                    "image_sha256": context.sha256,
                    "domain_id": context.domain_id,
                    "batch_id": context.batch_id,
                    "width": context.width,
                    "height": context.height,
                    "image_route": decision.image_route,
                    "review_required": decision.review_required,
                    "auto_exportable": decision.auto_exportable,
                    "audit_selected": decision.audit_selected,
                    "reason": decision.reason,
                    "source_shapes_hash": shapes_hash,
                    "objects": [obj.to_dict() for obj in decision.objects],
                    "emitted_shapes": emitted_dicts,
                    "timings_ms": timings_ms,
                },
            )

        return AutoLabelingResult(
            shapes,
            replace=False,
            image_path=filename,
            image_metadata={"pipeline": pipeline_meta, "timings_ms": timings_ms},
        )

    def should_skip_existing_label(self, label_data: dict[str, Any]) -> bool:
        """Return True when existing label state must not be re-inferred or overwritten."""
        from .persistence import pipeline_rerun_allowed

        return not pipeline_rerun_allowed(label_data)

    def record_skipped_image(self, image_path: str, reason: str = "skipped_human_locked") -> None:
        """Log pre-inference skip event into decisions.jsonl when audit logging is active."""
        if self._audit_writer is None:
            return
        self._audit_writer.append(
            "decisions",
            {
                "pipeline_run_id": self.pipeline_run_id,
                "image_path": str(image_path),
                "image_route": "skipped_human_locked",
                "review_required": False,
                "auto_exportable": False,
                "reason": reason,
                "emitted_shapes": [],
            },
        )

    def get_batch_run_summary(self, image_files: Sequence[str]) -> str:
        """Read-only domain & mode summary shown in Auto Run confirmation dialog."""
        if not image_files:
            return "Domain: unknown | Mode: calibration"
        first_root = Path(image_files[0]).parent
        manifest_file = (
            self.manifest_path
            if self.manifest_path is not None
            else first_root / DOMAIN_MANIFEST_FILENAME
        )
        manifest = load_domain_manifest(first_root, self.manifest_path)
        if manifest is None:
            return (
                f"Manifest: missing/invalid ({manifest_file}) | "
                "Domain: unknown | Mode: calibration"
            )
        resolutions: set[str] = set()
        for img_file in image_files[:200]:
            try:
                from PIL import Image

                with Image.open(img_file) as img:
                    resolutions.add(f"{img.size[0]}x{img.size[1]}")
            except Exception:
                resolutions.add("unreadable")
            if len(resolutions) > 1:
                break
        if len(resolutions) == 1:
            res_token = next(iter(resolutions))
            domain_display = f"{manifest.camera_id}:{manifest.scene_id}:{res_token}"
            mode_label = "calibration"
            if not self.trigger_policy.calibration and "x" in res_token:
                w_str, h_str = res_token.split("x", 1)
                probe_ctx = ImageContext(
                    image_path=Path(image_files[0]),
                    domain_id=domain_display,
                    batch_id=manifest.batch_id,
                    width=int(w_str),
                    height=int(h_str),
                    sha256="",
                    is_known_domain=True,
                )
                if (
                    load_released_policy(
                        probe_ctx,
                        self.get_weight_hashes(),
                        policy_dir=self.policy_dir,
                    )
                    is not None
                ):
                    mode_label = "stable"
        else:
            domain_display = (
                f"{manifest.camera_id}:{manifest.scene_id}:mixed_resolution"
            )
            mode_label = "calibration"
        return (
            f"Manifest: {manifest_file} | Domain: {domain_display} | "
            f"Mode: {mode_label}"
        )

    def unload(self) -> None:
        for detector in self.detectors:
            detector.unload()
        if self.rfdetr_reviewer is not None:
            self.rfdetr_reviewer.unload()
