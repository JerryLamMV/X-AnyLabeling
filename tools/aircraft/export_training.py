"""Export verified (checked=True or released auto_accept) labels to YOLO training manifests."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from anylabeling.services.auto_labeling.aircraft.evaluation import diff_annotations
from anylabeling.services.auto_labeling.aircraft.persistence import atomic_write_json

CLASS_TO_ID: dict[str, int] = {"FixedWing": 0, "MultRotor": 1}


@dataclasses.dataclass(frozen=True)
class ExportManifest:
    """Summary of exported training manifest and human correction provenance."""

    exported_images: int
    checked_images: int
    auto_accepted_images: int
    excluded_images: int
    corrections_count: int
    train_images_file: str
    labels_dir: str
    corrections_file: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _is_exportable(label_data: Mapping[str, Any]) -> tuple[bool, str]:
    if label_data.get("checked") is True:
        return True, "human_checked"
    pipeline = label_data.get("pipeline")
    if (
        isinstance(pipeline, Mapping)
        and pipeline.get("image_route") == "auto_accept"
        and pipeline.get("auto_exportable") is True
        and pipeline.get("review_required") is False
    ):
        return True, "auto_accept"
    return False, "excluded"


def _shape_to_yolo_line(
    shape: Mapping[str, Any], img_w: float, img_h: float
) -> str | None:
    label = str(shape.get("label") or "")
    if label not in CLASS_TO_ID:
        return None
    points = shape.get("points") or []
    if len(points) < 2 or img_w <= 0 or img_h <= 0:
        return None
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x1 = max(0.0, min(min(xs), img_w))
    y1 = max(0.0, min(min(ys), img_h))
    x2 = max(0.0, min(max(xs), img_w))
    y2 = max(0.0, min(max(ys), img_h))
    if x2 <= x1 or y2 <= y1:
        return None
    cx = ((x1 + x2) * 0.5) / img_w
    cy = ((y1 + y2) * 0.5) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{CLASS_TO_ID[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _load_decisions_by_stem(run_dir: Path) -> dict[str, dict[str, Any]]:
    decisions_path = run_dir / "decisions.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not decisions_path.is_file():
        return out
    for line in decisions_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        img_p = str(row.get("image_path") or "")
        if img_p:
            out[Path(img_p).stem] = row
    return out


def export_training(
    run_dir: Path, label_root: Path, output: Path
) -> ExportManifest:
    """Export only checked=True or released auto_accept images to YOLO labels + manifests."""
    run_dir = Path(run_dir)
    label_root = Path(label_root)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty training export directory: {output}"
        )
    labels_dir = output / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    decisions_by_stem = _load_decisions_by_stem(run_dir)

    exported_paths: list[str] = []
    provenance_rows: list[dict[str, Any]] = []
    correction_rows: list[dict[str, Any]] = []
    checked_count = 0
    auto_count = 0
    excluded_count = 0

    for json_file in sorted(label_root.glob("*.json")):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            excluded_count += 1
            continue
        if not isinstance(data, dict):
            excluded_count += 1
            continue

        ok, source_tier = _is_exportable(data)
        if not ok:
            excluded_count += 1
            continue

        decision = decisions_by_stem.get(json_file.stem, {})
        img_path_str = str(
            decision.get("image_path")
            or (label_root / str(data.get("imagePath") or f"{json_file.stem}.png"))
        )
        img_sha256 = str(decision.get("image_sha256") or "")
        img_w = float(data.get("imageWidth") or decision.get("width") or 0)
        img_h = float(data.get("imageHeight") or decision.get("height") or 0)

        yolo_lines: list[str] = []
        for sh in data.get("shapes") or []:
            line = _shape_to_yolo_line(sh, img_w, img_h)
            if line is not None:
                yolo_lines.append(line)

        (labels_dir / f"{json_file.stem}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
            encoding="utf-8",
        )
        exported_paths.append(img_path_str)
        if source_tier == "human_checked":
            checked_count += 1
            if decision:
                for corr in diff_annotations(decision, data):
                    correction_rows.append(corr.to_dict())
        else:
            auto_count += 1

        provenance_rows.append(
            {
                "image_path": img_path_str,
                "image_sha256": img_sha256,
                "source_tier": source_tier,
                "domain_id": decision.get("domain_id")
                or (data.get("pipeline") or {}).get("domain_id"),
                "pipeline_run_id": (data.get("pipeline") or {}).get("pipeline_run_id"),
                "box_count": len(yolo_lines),
            }
        )

    train_images_file = output / "train_images.txt"
    train_images_file.write_text(
        "\n".join(exported_paths) + ("\n" if exported_paths else ""),
        encoding="utf-8",
    )

    corrections_file = output / "corrections_export.jsonl"
    with corrections_file.open("w", encoding="utf-8") as handle:
        for row in correction_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = ExportManifest(
        exported_images=len(exported_paths),
        checked_images=checked_count,
        auto_accepted_images=auto_count,
        excluded_images=excluded_count,
        corrections_count=len(correction_rows),
        train_images_file=str(train_images_file),
        labels_dir=str(labels_dir),
        corrections_file=str(corrections_file),
    )
    atomic_write_json(
        output / "export_manifest.json",
        {**manifest.to_dict(), "images": provenance_rows},
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export verified aircraft annotations to YOLO training format."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = export_training(args.run_dir, args.label_root, args.output)
    print(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
