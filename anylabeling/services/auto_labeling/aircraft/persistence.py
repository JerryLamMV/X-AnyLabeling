"""Safe persistence, canonical shape hashing, and rerun protection for aircraft pipeline."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..types import AutoLabelingResult


def _normalize_shape_for_hash(shape: Mapping[str, Any]) -> dict[str, Any]:
    points = [
        [round(float(pt[0]), 3), round(float(pt[1]), 3)]
        for pt in shape.get("points", [])
    ]
    proposal_id = shape.get("proposal_id")
    if proposal_id is None and isinstance(shape.get("other_data"), Mapping):
        proposal_id = shape["other_data"].get("proposal_id")
    return {
        "label": shape.get("label"),
        "shape_type": shape.get("shape_type", "rectangle"),
        "points": points,
        "group_id": shape.get("group_id"),
        "difficult": bool(shape.get("difficult", False)),
        "description": shape.get("description") or "",
        "review_status": shape.get("review_status", "pending"),
        "proposal_id": proposal_id,
    }


def canonical_shapes_hash(shapes: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA256 over canonical shape geometry and review fields."""
    normalized = [_normalize_shape_for_hash(shape) for shape in shapes]
    normalized.sort(key=lambda item: json.dumps(item, sort_keys=True))
    encoded = json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def pipeline_rerun_allowed(label_data: Mapping[str, Any]) -> bool:
    """Return True only when existing label data has not been checked or human-edited.

    Rules:
    - ``checked is True`` or ``checked == "failed"`` -> always False.
    - Existing ``pipeline`` metadata -> allowed iff current shapes hash exactly
      matches ``pipeline["source_shapes_hash"]``.
    - No ``pipeline`` metadata -> allowed iff there are no existing shapes
      (never overwrite pre-existing human annotations).
    """
    if not isinstance(label_data, Mapping):
        return False
    checked = label_data.get("checked", False)
    if checked is True or checked == "failed":
        return False
    shapes = label_data.get("shapes", [])
    if not isinstance(shapes, list):
        return False
    pipeline = label_data.get("pipeline")
    if isinstance(pipeline, Mapping):
        recorded_hash = pipeline.get("source_shapes_hash")
        if not isinstance(recorded_hash, str) or not recorded_hash:
            return False
        return canonical_shapes_hash(shapes) == recorded_hash
    return len(shapes) == 0


def merge_pipeline_result(
    label_data: Mapping[str, Any], result: AutoLabelingResult
) -> dict[str, Any]:
    """Safely merge an aircraft pipeline AutoLabelingResult into label JSON data.

    Preserves ``target_presence``, human ``description``, ``image_tags`` and
    never sets ``checked=True``. Raises ``PermissionError`` if ``label_data`` is
    locked by human verification or edits.
    """
    if not pipeline_rerun_allowed(label_data):
        raise PermissionError(
            "Refusing to overwrite checked or human-edited label data"
        )
    merged = copy.deepcopy(dict(label_data))
    merged.setdefault("shapes", [])
    merged["checked"] = False

    meta = getattr(result, "image_metadata", None) or {}
    pipeline_meta = copy.deepcopy(meta.get("pipeline") or {})

    if getattr(result, "failed", False):
        # Preserve existing shapes untouched on error; only update pipeline error route.
        pipeline_meta["image_route"] = "review_error"
        pipeline_meta["review_required"] = True
        pipeline_meta["auto_exportable"] = False
        pipeline_meta["source_shapes_hash"] = canonical_shapes_hash(
            merged["shapes"]
        )
        merged["pipeline"] = pipeline_meta
        return merged

    new_shapes = [shape.to_dict() for shape in (result.shapes or [])]
    # Because pipeline_rerun_allowed() verified either empty shapes or exact match
    # with the prior pipeline run, replacing prior pipeline shapes is idempotent
    # and avoids duplicating candidates across reruns.
    merged["shapes"] = new_shapes
    pipeline_meta["source_shapes_hash"] = canonical_shapes_hash(new_shapes)
    merged["pipeline"] = pipeline_meta

    if result.description:
        if not merged.get("description"):
            merged["description"] = result.description
    return merged


def atomic_write_json(target: str | Path, data: Mapping[str, Any]) -> None:
    """Write JSON atomically via same-directory temp file + os.replace."""
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=".label_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
