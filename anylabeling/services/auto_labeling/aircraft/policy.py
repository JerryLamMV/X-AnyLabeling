"""Domain policy calibration, one-shot holdout freezing, and weight/domain-bound loading."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from anylabeling.config import get_work_directory

from . import AIRCRAFT_CLASSES
from .domain import ImageContext
from .evaluation import CandidateEvalRecord, EvaluationReport, wilson_interval
from .locate_verifier import LocateGeometryGate
from .persistence import atomic_write_json
from .proposals import SIZE_BUCKETS, MatchingConfig
from .triggers import TriggerPolicy


def stratum_key(label: str, size_bucket: str) -> str:
    return f"{label}:{size_bucket}"


@dataclasses.dataclass(frozen=True)
class StratumRule:
    """Calibrated auto-accept rule for one (class, size_bucket) stratum."""

    label: str
    size_bucket: str
    min_r7_score: float
    min_r4_score: float
    box_source: str
    support: int
    precision_50: float | None
    wilson_95: tuple[float, float] | None
    precision_75: float | None
    coverage: float
    enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "size_bucket": self.size_bucket,
            "min_r7_score": self.min_r7_score,
            "min_r4_score": self.min_r4_score,
            "box_source": self.box_source,
            "support": self.support,
            "precision_50": self.precision_50,
            "wilson_95": list(self.wilson_95) if self.wilson_95 else None,
            "precision_75": self.precision_75,
            "coverage": self.coverage,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StratumRule":
        w = raw.get("wilson_95")
        return cls(
            label=str(raw["label"]),
            size_bucket=str(raw["size_bucket"]),
            min_r7_score=float(raw["min_r7_score"]),
            min_r4_score=float(raw["min_r4_score"]),
            box_source=str(raw.get("box_source", "r7")),
            support=int(raw["support"]),
            precision_50=(
                float(raw["precision_50"])
                if raw.get("precision_50") is not None
                else None
            ),
            wilson_95=(float(w[0]), float(w[1])) if isinstance(w, list) and len(w) == 2 else None,
            precision_75=(
                float(raw["precision_75"])
                if raw.get("precision_75") is not None
                else None
            ),
            coverage=float(raw["coverage"]),
            enabled=bool(raw["enabled"]),
        )


@dataclasses.dataclass(frozen=True)
class CandidatePolicy:
    """Unfrozen policy fit strictly on calibration split."""

    domain_id: str
    weight_hashes: dict[str, str]
    trigger_policy: TriggerPolicy
    matching_config: MatchingConfig
    geometry_gate: LocateGeometryGate
    min_precision: float
    min_support: int
    strata: dict[str, StratumRule]
    calibration_samples: int


@dataclasses.dataclass(frozen=True)
class DomainPolicy:
    """Frozen domain policy bound to domain_id and all model weight hashes."""

    policy_id: str
    domain_id: str
    weight_hashes: dict[str, str]
    trigger_policy: TriggerPolicy
    matching_config: MatchingConfig
    geometry_gate: LocateGeometryGate
    min_precision: float
    min_support: int
    strata: dict[str, StratumRule]
    calibration_samples: int
    holdout_samples: int
    holdout_metrics: dict[str, Any]
    released: bool
    release_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "policy_id": self.policy_id,
            "domain_id": self.domain_id,
            "weight_hashes": dict(self.weight_hashes),
            "trigger_policy": self.trigger_policy.to_dict(),
            "matching_config": {
                "iou_thresholds": dict(self.matching_config.iou_thresholds),
                "centre_pads": dict(self.matching_config.centre_pads),
                "localization_iou_floor": self.matching_config.localization_iou_floor,
                "max_size_ratio": self.matching_config.max_size_ratio,
            },
            "geometry_gate": {
                "iou_thresholds": dict(self.geometry_gate.iou_thresholds),
                "centre_pads": dict(self.geometry_gate.centre_pads),
                "max_size_ratio": self.geometry_gate.max_size_ratio,
            },
            "min_precision": self.min_precision,
            "min_support": self.min_support,
            "strata": {k: v.to_dict() for k, v in self.strata.items()},
            "calibration_samples": self.calibration_samples,
            "holdout_samples": self.holdout_samples,
            "holdout_metrics": dict(self.holdout_metrics),
            "released": self.released,
            "release_reason": self.release_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DomainPolicy":
        tp_raw = raw.get("trigger_policy") or {}
        mc_raw = raw.get("matching_config") or {}
        gg_raw = raw.get("geometry_gate") or {}
        return cls(
            policy_id=str(raw["policy_id"]),
            domain_id=str(raw["domain_id"]),
            weight_hashes={str(k): str(v) for k, v in (raw.get("weight_hashes") or {}).items()},
            trigger_policy=TriggerPolicy(
                calibration=bool(tp_raw.get("calibration", False)),
                review_small_objects=bool(tp_raw.get("review_small_objects", True)),
                review_low_margin=bool(tp_raw.get("review_low_margin", True)),
                small_buckets=tuple(tp_raw.get("small_buckets", ("<15", "15-30"))),
                low_margin_score=float(tp_raw.get("low_margin_score", 0.50)),
                audit_rate=float(tp_raw.get("audit_rate", 0.05)),
                audit_seed=int(tp_raw.get("audit_seed", 20261202)),
            ),
            matching_config=MatchingConfig(
                iou_thresholds=dict(mc_raw.get("iou_thresholds") or MatchingConfig().iou_thresholds),
                centre_pads=dict(mc_raw.get("centre_pads") or MatchingConfig().centre_pads),
                localization_iou_floor=float(mc_raw.get("localization_iou_floor", 0.20)),
                max_size_ratio=float(mc_raw.get("max_size_ratio", 2.5)),
            ),
            geometry_gate=LocateGeometryGate(
                iou_thresholds=dict(gg_raw.get("iou_thresholds") or LocateGeometryGate().iou_thresholds),
                centre_pads=dict(gg_raw.get("centre_pads") or LocateGeometryGate().centre_pads),
                max_size_ratio=float(gg_raw.get("max_size_ratio", 2.5)),
            ),
            min_precision=float(raw["min_precision"]),
            min_support=int(raw["min_support"]),
            strata={
                str(k): StratumRule.from_dict(v)
                for k, v in (raw.get("strata") or {}).items()
            },
            calibration_samples=int(raw.get("calibration_samples", 0)),
            holdout_samples=int(raw.get("holdout_samples", 0)),
            holdout_metrics=dict(raw.get("holdout_metrics") or {}),
            released=bool(raw.get("released", False)),
            release_reason=str(raw.get("release_reason", "")),
        )


def _is_auto_eligible_record(rec: CandidateEvalRecord, domain_id: str) -> bool:
    if rec.domain_id != domain_id:
        return False
    if rec.detector_relation != "agree":
        return False
    if rec.la_verdict != "supported":
        return False
    if rec.source_scores.get("r7") is None or rec.source_scores.get("r4") is None:
        return False
    return True


def fit_policy(
    calibration: EvaluationReport,
    *,
    domain_id: str | None = None,
    weight_hashes: Mapping[str, str] | None = None,
    min_precision: float = 0.98,
    min_support: int = 50,
    trigger_policy: TriggerPolicy | None = None,
    matching_config: MatchingConfig | None = None,
    geometry_gate: LocateGeometryGate | None = None,
) -> CandidatePolicy:
    """Fit per-(class, size_bucket) thresholds maximizing coverage subject to precision >= min_precision."""
    target_domain = domain_id or (
        calibration.domain_ids[0] if calibration.domain_ids else "unknown:unknown:0x0"
    )
    all_dom_records = [
        r for r in calibration.candidate_records if r.domain_id == target_domain
    ]
    by_stratum_all: dict[str, list[CandidateEvalRecord]] = defaultdict(list)
    by_stratum_elig: dict[str, list[CandidateEvalRecord]] = defaultdict(list)
    for rec in all_dom_records:
        sk = stratum_key(rec.label, rec.size_bucket)
        by_stratum_all[sk].append(rec)
        if _is_auto_eligible_record(rec, target_domain):
            by_stratum_elig[sk].append(rec)

    strata: dict[str, StratumRule] = {}
    for cls_name in AIRCRAFT_CLASSES:
        for bucket in SIZE_BUCKETS:
            sk = stratum_key(cls_name, bucket)
            total_in_stratum = len(by_stratum_all.get(sk, ()))
            elig = by_stratum_elig.get(sk, [])
            if len(elig) < min_support:
                strata[sk] = StratumRule(
                    label=cls_name,
                    size_bucket=bucket,
                    min_r7_score=1.0,
                    min_r4_score=1.0,
                    box_source="r7",
                    support=len(elig),
                    precision_50=None,
                    wilson_95=None,
                    precision_75=None,
                    coverage=0.0,
                    enabled=False,
                )
                continue

            # Search candidate threshold pairs over observed score grid
            r7_grid = sorted({round(float(r.source_scores["r7"]), 4) for r in elig})
            r4_grid = sorted({round(float(r.source_scores["r4"]), 4) for r in elig})
            best_rule: StratumRule | None = None
            for t7 in r7_grid:
                for t4 in r4_grid:
                    accepted = [
                        r
                        for r in elig
                        if float(r.source_scores["r7"]) >= t7
                        and float(r.source_scores["r4"]) >= t4
                    ]
                    n_acc = len(accepted)
                    if n_acc < min_support:
                        continue
                    tp50 = sum(1 for r in accepted if r.is_tp_50)
                    tp75 = sum(1 for r in accepted if r.is_tp_75)
                    prec50 = tp50 / n_acc
                    if prec50 < min_precision:
                        continue
                    cov = n_acc / max(1, total_in_stratum)
                    cand = StratumRule(
                        label=cls_name,
                        size_bucket=bucket,
                        min_r7_score=t7,
                        min_r4_score=t4,
                        box_source="r7",
                        support=n_acc,
                        precision_50=prec50,
                        wilson_95=wilson_interval(tp50, n_acc),
                        precision_75=tp75 / n_acc,
                        coverage=cov,
                        enabled=True,
                    )
                    if best_rule is None or (
                        cand.coverage,
                        cand.precision_50 or 0.0,
                        cand.min_r7_score + cand.min_r4_score,
                    ) > (
                        best_rule.coverage,
                        best_rule.precision_50 or 0.0,
                        best_rule.min_r7_score + best_rule.min_r4_score,
                    ):
                        best_rule = cand

            if best_rule is None:
                strata[sk] = StratumRule(
                    label=cls_name,
                    size_bucket=bucket,
                    min_r7_score=1.0,
                    min_r4_score=1.0,
                    box_source="r7",
                    support=len(elig),
                    precision_50=None,
                    wilson_95=None,
                    precision_75=None,
                    coverage=0.0,
                    enabled=False,
                )
            else:
                strata[sk] = best_rule

    return CandidatePolicy(
        domain_id=target_domain,
        weight_hashes=dict(weight_hashes or {}),
        trigger_policy=trigger_policy or TriggerPolicy(calibration=False),
        matching_config=matching_config or MatchingConfig(),
        geometry_gate=geometry_gate or LocateGeometryGate(),
        min_precision=float(min_precision),
        min_support=int(min_support),
        strata=strata,
        calibration_samples=len(all_dom_records),
    )


def freeze_policy(
    candidate: CandidatePolicy,
    holdout: EvaluationReport,
    *,
    min_holdout_support: int | None = None,
) -> DomainPolicy:
    """Validate a candidate policy once on frozen holdout and mark released only if passing."""
    holdout_floor = (
        int(min_holdout_support)
        if min_holdout_support is not None
        else max(1, int(round(candidate.min_support * 0.25)))
    )
    holdout_dom = [
        r for r in holdout.candidate_records if r.domain_id == candidate.domain_id
    ]
    frozen_strata: dict[str, StratumRule] = {}
    holdout_metrics: dict[str, Any] = {}
    enabled_count = 0

    for sk, rule in candidate.strata.items():
        if not rule.enabled:
            frozen_strata[sk] = rule
            continue
        matched = [
            r
            for r in holdout_dom
            if _is_auto_eligible_record(r, candidate.domain_id)
            and stratum_key(r.label, r.size_bucket) == sk
            and float(r.source_scores["r7"]) >= rule.min_r7_score
            and float(r.source_scores["r4"]) >= rule.min_r4_score
        ]
        n_hold = len(matched)
        tp50 = sum(1 for r in matched if r.is_tp_50)
        tp75 = sum(1 for r in matched if r.is_tp_75)
        prec50 = (tp50 / n_hold) if n_hold > 0 else None
        prec75 = (tp75 / n_hold) if n_hold > 0 else None
        passed = (
            n_hold >= holdout_floor
            and prec50 is not None
            and prec50 >= candidate.min_precision
        )
        holdout_metrics[sk] = {
            "support": n_hold,
            "tp_50": tp50,
            "precision_50": prec50,
            "wilson_95": list(wilson_interval(tp50, n_hold)) if n_hold > 0 else None,
            "precision_75": prec75,
            "passed": passed,
        }
        frozen_strata[sk] = dataclasses.replace(rule, enabled=passed)
        if passed:
            enabled_count += 1

    released = enabled_count > 0
    reason = (
        f"passed_holdout:{enabled_count}_strata"
        if released
        else "holdout_failed_or_insufficient_support"
    )
    sig = hashlib.sha256(
        json.dumps(
            {
                "domain_id": candidate.domain_id,
                "weights": candidate.weight_hashes,
                "cal": candidate.calibration_samples,
                "hold": len(holdout_dom),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]

    return DomainPolicy(
        policy_id=f"pol_{sig}",
        domain_id=candidate.domain_id,
        weight_hashes=dict(candidate.weight_hashes),
        trigger_policy=candidate.trigger_policy,
        matching_config=candidate.matching_config,
        geometry_gate=candidate.geometry_gate,
        min_precision=candidate.min_precision,
        min_support=candidate.min_support,
        strata=frozen_strata,
        calibration_samples=candidate.calibration_samples,
        holdout_samples=len(holdout_dom),
        holdout_metrics=holdout_metrics,
        released=released,
        release_reason=reason,
    )


def default_policy_directory() -> Path:
    return Path(get_work_directory()) / "aircraft_policies"


def policy_file_path(domain_id: str, policy_dir: Path | None = None) -> Path:
    root = Path(policy_dir) if policy_dir is not None else default_policy_directory()
    digest = hashlib.sha256(domain_id.encode("utf-8")).hexdigest()[:16]
    return root / f"{digest}.json"


def save_policy(
    policy: DomainPolicy, policy_dir: Path | None = None, *, overwrite: bool = False
) -> Path:
    target = policy_file_path(policy.domain_id, policy_dir=policy_dir)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite frozen domain policy: {target}")
    atomic_write_json(target, policy.to_dict())
    return target


def load_released_policy(
    context: ImageContext,
    weight_hashes: Mapping[str, str],
    *,
    policy_dir: Path | None = None,
) -> DomainPolicy | None:
    """Load a released policy only if domain_id is known, exact, and all weight hashes match."""
    if not context.is_known_domain:
        return None
    target = policy_file_path(context.domain_id, policy_dir=policy_dir)
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        policy = DomainPolicy.from_dict(raw)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not policy.released:
        return None
    if policy.domain_id != context.domain_id:
        return None
    if dict(policy.weight_hashes) != {str(k): str(v) for k, v in weight_hashes.items()}:
        return None
    return policy
