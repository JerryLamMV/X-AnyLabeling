"""Offline human-correction diff, true FN/FP evaluation, and stratified batch splitting."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import AIRCRAFT_CLASSES
from .persistence import atomic_write_json
from .proposals import SIZE_BUCKETS, Proposal, box_iou, size_bucket

_FORBIDDEN_COST = 1e6


@dataclasses.dataclass(frozen=True)
class Correction:
    """Single human correction inferred by comparing before snapshot vs final JSON."""

    kind: str
    image_path: str
    image_sha256: str
    pipeline_run_id: str
    proposal_id: str | None = None
    before_label: str | None = None
    after_label: str | None = None
    before_xyxy: tuple[float, float, float, float] | None = None
    after_xyxy: tuple[float, float, float, float] | None = None
    sources: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "image_path": self.image_path,
            "image_sha256": self.image_sha256,
            "pipeline_run_id": self.pipeline_run_id,
            "proposal_id": self.proposal_id,
            "before_label": self.before_label,
            "after_label": self.after_label,
            "before_xyxy": list(self.before_xyxy) if self.before_xyxy else None,
            "after_xyxy": list(self.after_xyxy) if self.after_xyxy else None,
            "sources": list(self.sources),
        }


@dataclasses.dataclass(frozen=True)
class DetectionMetrics:
    """True detection metrics computed strictly against human-checked ground truth."""

    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    wilson_95: tuple[float, float] | None
    mean_iou: float | None
    class_confusions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "support_pred": self.tp + self.fp,
            "support_gt": self.tp + self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "wilson_95": list(self.wilson_95) if self.wilson_95 else None,
            "mean_iou": self.mean_iou,
            "class_confusions": self.class_confusions,
        }


@dataclasses.dataclass(frozen=True)
class HumanRecord:
    """Summary of one image used for stratified calibration/holdout splitting."""

    image_path: str
    image_sha256: str
    domain_id: str
    width: int
    height: int
    checked: bool
    target_presence: str | None
    labels: tuple[str, ...]
    size_buckets: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SplitManifest:
    """Frozen, zero-overlap calibration / domain_holdout split."""

    seed: int
    holdout_fraction: float
    calibration_hashes: tuple[str, ...]
    holdout_hashes: tuple[str, ...]
    strata_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "holdout_fraction": self.holdout_fraction,
            "calibration_count": len(self.calibration_hashes),
            "holdout_count": len(self.holdout_hashes),
            "calibration_hashes": list(self.calibration_hashes),
            "holdout_hashes": list(self.holdout_hashes),
            "strata_warnings": list(self.strata_warnings),
        }


@dataclasses.dataclass(frozen=True)
class CandidateEvalRecord:
    """Per-emitted-object evaluation record used for downstream policy calibration."""

    image_sha256: str
    domain_id: str
    label: str
    size_bucket: str
    detector_relation: str
    la_verdict: str
    source_scores: Mapping[str, float | None]
    is_tp_50: bool
    is_tp_75: bool
    matched_iou: float


@dataclasses.dataclass(frozen=True)
class EvaluationReport:
    """Aggregated offline evaluation report."""

    evaluated_images: int
    domain_ids: tuple[str, ...]
    by_source: dict[str, dict[str, DetectionMetrics]]
    by_class: dict[str, dict[str, dict[str, DetectionMetrics]]]
    by_size_bucket: dict[str, dict[str, dict[str, DetectionMetrics]]]
    by_domain: dict[str, dict[str, dict[str, DetectionMetrics]]]
    by_resolution: dict[str, dict[str, dict[str, DetectionMetrics]]]
    correction_counts: dict[str, int]
    candidate_records: tuple[CandidateEvalRecord, ...] = ()
    split_manifest: SplitManifest | None = None

    def to_dict(self) -> dict[str, Any]:
        def _ser(obj: Any) -> Any:
            if isinstance(obj, DetectionMetrics):
                return obj.to_dict()
            if isinstance(obj, dict):
                return {k: _ser(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_ser(v) for v in obj]
            return obj

        return {
            "evaluated_images": self.evaluated_images,
            "domain_ids": list(self.domain_ids),
            "by_source": _ser(self.by_source),
            "by_class": _ser(self.by_class),
            "by_size_bucket": _ser(self.by_size_bucket),
            "by_domain": _ser(self.by_domain),
            "by_resolution": _ser(self.by_resolution),
            "correction_counts": dict(self.correction_counts),
            "candidate_record_count": len(self.candidate_records),
        }


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Compute 95% Wilson score confidence interval."""
    if total <= 0:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _shape_xyxy(shape: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    points = shape.get("points") or []
    if len(points) < 2:
        return None
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _shape_proposal_id(shape: Mapping[str, Any]) -> str | None:
    pid = shape.get("proposal_id")
    if pid is None and isinstance(shape.get("other_data"), Mapping):
        pid = shape["other_data"].get("proposal_id")
    return str(pid) if pid else None


def _shape_sources(shape: Mapping[str, Any]) -> tuple[str, ...]:
    raw = shape.get("proposal_sources")
    if raw is None and isinstance(shape.get("other_data"), Mapping):
        raw = shape["other_data"].get("proposal_sources")
    if not isinstance(raw, list):
        return ()
    out = []
    for entry in raw:
        if isinstance(entry, Mapping) and entry.get("source"):
            out.append(str(entry["source"]))
        elif isinstance(entry, str):
            out.append(entry)
    return tuple(out)


def diff_annotations(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    box_adjust_tol_px: float = 1.0,
    iou_match_threshold: float = 0.5,
) -> list[Correction]:
    """Compare immutable pre-annotation snapshot ``before`` vs final human JSON ``after``."""
    image_path = str(before.get("image_path") or after.get("imagePath") or "")
    image_sha256 = str(before.get("image_sha256") or "")
    run_id = str(
        before.get("pipeline_run_id")
        or (after.get("pipeline") or {}).get("pipeline_run_id")
        or ""
    )
    before_shapes = list(before.get("shapes") or before.get("emitted_shapes") or [])
    after_shapes = list(after.get("shapes") or [])

    if not before_shapes and not after_shapes:
        if after.get("checked") is True and after.get("target_presence") == "absent":
            return [
                Correction(
                    kind="confirm_empty",
                    image_path=image_path,
                    image_sha256=image_sha256,
                    pipeline_run_id=run_id,
                )
            ]
        return []

    matched_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    used_before: set[int] = set()
    used_after: set[int] = set()

    # 1. Priority match by proposal_id
    after_by_pid: dict[str, list[int]] = defaultdict(list)
    for j, ash in enumerate(after_shapes):
        pid = _shape_proposal_id(ash)
        if pid is not None:
            after_by_pid[pid].append(j)

    for i, bsh in enumerate(before_shapes):
        pid = _shape_proposal_id(bsh)
        if pid is not None and after_by_pid.get(pid):
            j = after_by_pid[pid].pop(0)
            matched_pairs.append((bsh, after_shapes[j]))
            used_before.add(i)
            used_after.add(j)

    # 2. One-to-one IoU match for remaining shapes
    rem_before = [i for i in range(len(before_shapes)) if i not in used_before]
    rem_after = [j for j in range(len(after_shapes)) if j not in used_after]
    if rem_before and rem_after:
        cost = np.full((len(rem_before), len(rem_after)), _FORBIDDEN_COST, dtype=np.float64)
        for ri, i in enumerate(rem_before):
            b_box = _shape_xyxy(before_shapes[i])
            if b_box is None:
                continue
            for cj, j in enumerate(rem_after):
                a_box = _shape_xyxy(after_shapes[j])
                if a_box is None:
                    continue
                iou = box_iou(b_box, a_box)
                if iou >= iou_match_threshold:
                    cost[ri, cj] = 1.0 - iou
        r_ind, c_ind = linear_sum_assignment(cost)
        for ri, cj in zip(r_ind, c_ind):
            if cost[ri, cj] < _FORBIDDEN_COST * 0.5:
                i = rem_before[int(ri)]
                j = rem_after[int(cj)]
                matched_pairs.append((before_shapes[i], after_shapes[j]))
                used_before.add(i)
                used_after.add(j)

    corrections: list[Correction] = []
    for bsh, ash in matched_pairs:
        b_box = _shape_xyxy(bsh)
        a_box = _shape_xyxy(ash)
        b_label = str(bsh.get("label") or "")
        a_label = str(ash.get("label") or "")
        pid = _shape_proposal_id(bsh) or _shape_proposal_id(ash)
        sources = _shape_sources(bsh)
        if b_label != a_label:
            corrections.append(
                Correction(
                    kind="class_change",
                    image_path=image_path,
                    image_sha256=image_sha256,
                    pipeline_run_id=run_id,
                    proposal_id=pid,
                    before_label=b_label,
                    after_label=a_label,
                    before_xyxy=b_box,
                    after_xyxy=a_box,
                    sources=sources,
                )
            )
        if b_box is not None and a_box is not None:
            max_delta = max(abs(x - y) for x, y in zip(b_box, a_box))
            if max_delta > box_adjust_tol_px:
                corrections.append(
                    Correction(
                        kind="box_adjust",
                        image_path=image_path,
                        image_sha256=image_sha256,
                        pipeline_run_id=run_id,
                        proposal_id=pid,
                        before_label=b_label,
                        after_label=a_label,
                        before_xyxy=b_box,
                        after_xyxy=a_box,
                        sources=sources,
                    )
                )

    for i, bsh in enumerate(before_shapes):
        if i not in used_before:
            corrections.append(
                Correction(
                    kind="human_delete",
                    image_path=image_path,
                    image_sha256=image_sha256,
                    pipeline_run_id=run_id,
                    proposal_id=_shape_proposal_id(bsh),
                    before_label=str(bsh.get("label") or ""),
                    before_xyxy=_shape_xyxy(bsh),
                    sources=_shape_sources(bsh),
                )
            )

    for j, ash in enumerate(after_shapes):
        if j not in used_after:
            corrections.append(
                Correction(
                    kind="human_add",
                    image_path=image_path,
                    image_sha256=image_sha256,
                    pipeline_run_id=run_id,
                    proposal_id=_shape_proposal_id(ash),
                    after_label=str(ash.get("label") or ""),
                    after_xyxy=_shape_xyxy(ash),
                )
            )

    return corrections


def match_ground_truth(
    predictions: Sequence[Proposal],
    truth: Sequence[Proposal],
    iou_threshold: float,
) -> DetectionMetrics:
    """Strict one-to-one prediction-to-GT matching guaranteeing no GT is double-consumed."""
    n_pred = len(predictions)
    n_gt = len(truth)
    if n_pred == 0 and n_gt == 0:
        return DetectionMetrics(0, 0, 0, None, None, None, None, 0)
    if n_pred == 0:
        return DetectionMetrics(0, 0, n_gt, None, 0.0, None, None, 0)
    if n_gt == 0:
        return DetectionMetrics(0, n_pred, 0, 0.0, None, wilson_interval(0, n_pred), None, 0)

    # Same-class one-to-one assignment
    cost = np.full((n_pred, n_gt), _FORBIDDEN_COST, dtype=np.float64)
    iou_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, pred in enumerate(predictions):
        for j, gt in enumerate(truth):
            val = box_iou(pred.xyxy, gt.xyxy)
            iou_mat[i, j] = val
            if pred.label == gt.label and val >= iou_threshold:
                cost[i, j] = 1.0 - val

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    matched_ious: list[float] = []
    for i, j in zip(row_ind, col_ind):
        if cost[i, j] < _FORBIDDEN_COST * 0.5:
            matched_preds.add(int(i))
            matched_gts.add(int(j))
            matched_ious.append(float(iou_mat[i, j]))

    # Count cross-class confusions among unmatched items (diagnostic only)
    class_confusions = 0
    rem_p = [i for i in range(n_pred) if i not in matched_preds]
    rem_g = [j for j in range(n_gt) if j not in matched_gts]
    if rem_p and rem_g:
        conf_cost = np.full((len(rem_p), len(rem_g)), _FORBIDDEN_COST, dtype=np.float64)
        for ri, i in enumerate(rem_p):
            for cj, j in enumerate(rem_g):
                if predictions[i].label != truth[j].label and iou_mat[i, j] >= iou_threshold:
                    conf_cost[ri, cj] = 1.0 - iou_mat[i, j]
        r2, c2 = linear_sum_assignment(conf_cost)
        class_confusions = sum(
            1 for r, c in zip(r2, c2) if conf_cost[r, c] < _FORBIDDEN_COST * 0.5
        )

    tp = len(matched_preds)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    return DetectionMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        wilson_95=wilson_interval(tp, tp + fp),
        mean_iou=float(np.mean(matched_ious)) if matched_ious else None,
        class_confusions=class_confusions,
    )


def _aggregate_metrics(items: Sequence[DetectionMetrics]) -> DetectionMetrics:
    tp = sum(m.tp for m in items)
    fp = sum(m.fp for m in items)
    fn = sum(m.fn for m in items)
    conf = sum(m.class_confusions for m in items)
    ious = [m.mean_iou for m in items if m.mean_iou is not None and m.tp > 0]
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    return DetectionMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        wilson_95=wilson_interval(tp, tp + fp),
        mean_iou=float(np.mean(ious)) if ious else None,
        class_confusions=conf,
    )


def split_first_batch(
    records: Sequence[HumanRecord],
    holdout_fraction: float = 0.25,
    seed: int = 20261202,
) -> SplitManifest:
    """Deterministically split human-checked records into calibration and frozen holdout."""
    if not (0.0 < holdout_fraction < 1.0):
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")

    unique_checked: dict[str, HumanRecord] = {}
    for rec in records:
        if not rec.checked:
            continue
        if rec.image_sha256 not in unique_checked:
            unique_checked[rec.image_sha256] = rec

    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for sha, rec in sorted(unique_checked.items()):
        if not rec.labels:
            cls_key = "empty"
            bucket_key = "empty"
        else:
            # Stratify by rarest / deterministic sorted label & smallest size bucket
            cls_key = "+".join(sorted(set(rec.labels)))
            order = {b: idx for idx, b in enumerate(SIZE_BUCKETS)}
            bucket_key = min(rec.size_buckets, key=lambda b: order.get(b, 99)) if rec.size_buckets else "unknown"
        strata[(rec.domain_id, cls_key, bucket_key)].append(sha)

    rng = random.Random(seed)
    calibration: list[str] = []
    holdout: list[str] = []
    warnings: list[str] = []

    for stratum_key in sorted(strata.keys()):
        hashes = list(strata[stratum_key])
        rng.shuffle(hashes)
        n = len(hashes)
        n_hold = int(round(n * holdout_fraction))
        if n < 2 or n_hold == 0 or n_hold >= n:
            warnings.append(
                f"Stratum {stratum_key} has only {n} checked image(s); kept in calibration without holdout split"
            )
            calibration.extend(hashes)
        else:
            holdout.extend(hashes[:n_hold])
            calibration.extend(hashes[n_hold:])

    return SplitManifest(
        seed=seed,
        holdout_fraction=holdout_fraction,
        calibration_hashes=tuple(sorted(calibration)),
        holdout_hashes=tuple(sorted(holdout)),
        strata_warnings=tuple(warnings),
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _proposal_from_dict(raw: Mapping[str, Any]) -> Proposal | None:
    try:
        return Proposal.from_xyxy(
            proposal_id=str(raw["proposal_id"]),
            source=str(raw["source"]),
            label=str(raw["label"]),
            score=raw.get("score"),
            xyxy=raw["xyxy"],
            weight_hash=str(raw.get("weight_hash", "")),
            input_size=int(raw.get("input_size", 0)),
        )
    except (KeyError, ValueError, TypeError):
        return None


def _gt_proposals_from_label(label_data: Mapping[str, Any]) -> list[Proposal]:
    out: list[Proposal] = []
    for idx, shape in enumerate(label_data.get("shapes") or []):
        xyxy = _shape_xyxy(shape)
        label = str(shape.get("label") or "")
        if xyxy is None or label not in AIRCRAFT_CLASSES:
            continue
        out.append(
            Proposal.from_xyxy(
                proposal_id=f"gt_{idx:04d}",
                source="gt",
                label=label,
                score=None,
                xyxy=xyxy,
                weight_hash="human",
                input_size=0,
            )
        )
    return out


def evaluate_run(
    run_dir: Path,
    label_root: Path,
    output: Path,
    *,
    write_split: bool = False,
    holdout_fraction: float = 0.25,
    seed: int = 20261202,
    allowed_hashes: set[str] | None = None,
) -> EvaluationReport:
    """Evaluate a completed run against human-checked native JSON labels without mutating inputs."""
    run_dir = Path(run_dir)
    label_root = Path(label_root)
    output = Path(output)

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty evaluation output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    decision_rows = _load_jsonl(run_dir / "decisions.jsonl")
    proposal_rows = _load_jsonl(run_dir / "proposals.jsonl")

    # Latest decision per image_sha256 (excluding skipped rows without sha)
    decisions_by_sha: dict[str, dict[str, Any]] = {}
    for row in decision_rows:
        sha = str(row.get("image_sha256") or "")
        if sha:
            decisions_by_sha[sha] = row

    proposals_by_sha_source: dict[str, dict[str, list[Proposal]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in proposal_rows:
        sha = str(row.get("image_sha256") or "")
        src = str(row.get("source") or "")
        if not sha or not src:
            continue
        parsed = [
            p for p in (_proposal_from_dict(item) for item in (row.get("proposals") or [])) if p is not None
        ]
        proposals_by_sha_source[sha][src] = parsed

    # Index checked labels by image stem
    checked_labels_by_stem: dict[str, dict[str, Any]] = {}
    for json_file in sorted(label_root.glob("*.json")):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("checked") is True:
            checked_labels_by_stem[json_file.stem] = data

    all_corrections: list[Correction] = []
    human_records: list[HumanRecord] = []
    candidate_records: list[CandidateEvalRecord] = []

    source_metrics_acc: dict[str, dict[str, list[DetectionMetrics]]] = defaultdict(
        lambda: {"iou_0.50": [], "iou_0.75": []}
    )
    class_metrics_acc: dict[str, dict[str, dict[str, list[DetectionMetrics]]]] = defaultdict(
        lambda: {
            "iou_0.50": {c: [] for c in AIRCRAFT_CLASSES},
            "iou_0.75": {c: [] for c in AIRCRAFT_CLASSES},
        }
    )
    bucket_metrics_acc: dict[str, dict[str, dict[str, list[DetectionMetrics]]]] = defaultdict(
        lambda: {
            "iou_0.50": {b: [] for b in SIZE_BUCKETS},
            "iou_0.75": {b: [] for b in SIZE_BUCKETS},
        }
    )
    domain_metrics_acc: dict[str, dict[str, dict[str, list[DetectionMetrics]]]] = defaultdict(
        lambda: defaultdict(lambda: {"iou_0.50": [], "iou_0.75": []})
    )
    res_metrics_acc: dict[str, dict[str, dict[str, list[DetectionMetrics]]]] = defaultdict(
        lambda: defaultdict(lambda: {"iou_0.50": [], "iou_0.75": []})
    )

    evaluated_images = 0
    seen_domains: set[str] = set()

    for sha, dec in sorted(decisions_by_sha.items()):
        if allowed_hashes is not None and sha not in allowed_hashes:
            continue
        img_path = Path(str(dec.get("image_path") or ""))
        label_data = checked_labels_by_stem.get(img_path.stem)
        if label_data is None:
            continue

        evaluated_images += 1
        domain_id = str(dec.get("domain_id") or "unknown:unknown:0x0")
        seen_domains.add(domain_id)
        width = int(dec.get("width") or label_data.get("imageWidth") or 0)
        height = int(dec.get("height") or label_data.get("imageHeight") or 0)
        res_key = f"{width}x{height}"

        gt_props = _gt_proposals_from_label(label_data)
        human_records.append(
            HumanRecord(
                image_path=str(img_path),
                image_sha256=sha,
                domain_id=domain_id,
                width=width,
                height=height,
                checked=True,
                target_presence=label_data.get("target_presence"),
                labels=tuple(p.label for p in gt_props),
                size_buckets=tuple(p.size_bucket for p in gt_props),
            )
        )

        # Offline corrections from immutable decisions.jsonl snapshot vs human JSON
        all_corrections.extend(diff_annotations(dec, label_data))

        # Per-source + union detection metrics
        src_map = dict(proposals_by_sha_source.get(sha, {}))
        emitted_props: list[Proposal] = []
        for idx, sh in enumerate(dec.get("emitted_shapes") or []):
            xyxy = _shape_xyxy(sh)
            lbl = str(sh.get("label") or "")
            if xyxy is None or lbl not in AIRCRAFT_CLASSES:
                continue
            emitted_props.append(
                Proposal.from_xyxy(
                    proposal_id=_shape_proposal_id(sh) or f"em_{idx:04d}",
                    source="cascade_emitted",
                    label=lbl,
                    score=sh.get("score"),
                    xyxy=xyxy,
                    weight_hash="",
                    input_size=0,
                )
            )
        src_map["cascade_emitted"] = emitted_props

        # Build per-candidate evaluation records for downstream policy fitting
        for sh in dec.get("emitted_shapes") or []:
            xyxy = _shape_xyxy(sh)
            lbl = str(sh.get("label") or "")
            if xyxy is None or lbl not in AIRCRAFT_CLASSES:
                continue
            best_iou = max(
                (box_iou(xyxy, gt.xyxy) for gt in gt_props if gt.label == lbl),
                default=0.0,
            )
            candidate_records.append(
                CandidateEvalRecord(
                    image_sha256=sha,
                    domain_id=domain_id,
                    label=lbl,
                    size_bucket=size_bucket(xyxy),
                    detector_relation=str(sh.get("detector_relation") or ""),
                    la_verdict=str(sh.get("la_verdict") or "not_run"),
                    source_scores=dict(sh.get("source_scores") or {}),
                    is_tp_50=best_iou >= 0.5,
                    is_tp_75=best_iou >= 0.75,
                    matched_iou=best_iou,
                )
            )

        for src, preds in src_map.items():
            for iou_key, iou_thr in (("iou_0.50", 0.50), ("iou_0.75", 0.75)):
                m = match_ground_truth(preds, gt_props, iou_thr)
                source_metrics_acc[src][iou_key].append(m)
                domain_metrics_acc[domain_id][src][iou_key].append(m)
                res_metrics_acc[res_key][src][iou_key].append(m)
                for cls_name in AIRCRAFT_CLASSES:
                    class_metrics_acc[src][iou_key][cls_name].append(
                        match_ground_truth(
                            [p for p in preds if p.label == cls_name],
                            [g for g in gt_props if g.label == cls_name],
                            iou_thr,
                        )
                    )
                for bucket in SIZE_BUCKETS:
                    bucket_metrics_acc[src][iou_key][bucket].append(
                        match_ground_truth(
                            [p for p in preds if p.size_bucket == bucket],
                            [g for g in gt_props if g.size_bucket == bucket],
                            iou_thr,
                        )
                    )

    by_source = {
        src: {k: _aggregate_metrics(v) for k, v in iou_map.items()}
        for src, iou_map in source_metrics_acc.items()
    }
    by_class = {
        src: {
            iou_k: {c: _aggregate_metrics(ms) for c, ms in cls_map.items()}
            for iou_k, cls_map in iou_map.items()
        }
        for src, iou_map in class_metrics_acc.items()
    }
    by_size_bucket = {
        src: {
            iou_k: {b: _aggregate_metrics(ms) for b, ms in b_map.items()}
            for iou_k, b_map in iou_map.items()
        }
        for src, iou_map in bucket_metrics_acc.items()
    }
    by_domain = {
        dom: {
            src: {k: _aggregate_metrics(v) for k, v in iou_map.items()}
            for src, iou_map in src_map.items()
        }
        for dom, src_map in domain_metrics_acc.items()
    }
    by_resolution = {
        rk: {
            src: {k: _aggregate_metrics(v) for k, v in iou_map.items()}
            for src, iou_map in src_map.items()
        }
        for rk, src_map in res_metrics_acc.items()
    }

    correction_counts: dict[str, int] = defaultdict(int)
    for c in all_corrections:
        correction_counts[c.kind] += 1

    split_manifest: SplitManifest | None = None
    if write_split:
        split_manifest = split_first_batch(
            human_records, holdout_fraction=holdout_fraction, seed=seed
        )
        split_path = output / "split_manifest.json"
        if split_path.exists():
            raise FileExistsError(f"Refusing to overwrite split manifest: {split_path}")
        atomic_write_json(split_path, split_manifest.to_dict())

    corr_path = output / "corrections.jsonl"
    with corr_path.open("w", encoding="utf-8") as handle:
        for corr in all_corrections:
            handle.write(json.dumps(corr.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")

    report = EvaluationReport(
        evaluated_images=evaluated_images,
        domain_ids=tuple(sorted(seen_domains)),
        by_source=by_source,
        by_class=by_class,
        by_size_bucket=by_size_bucket,
        by_domain=by_domain,
        by_resolution=by_resolution,
        correction_counts=dict(correction_counts),
        candidate_records=tuple(candidate_records),
        split_manifest=split_manifest,
    )
    atomic_write_json(output / "metrics.json", report.to_dict())
    return report
