"""Reproducible YOLO ONNX export wrapper and asset manifest writer."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Mapping, Sequence

DEFAULT_CLASS_ID_MAP: dict[int, str] = {0: "FixedWing", 1: "MultRotor"}


@dataclasses.dataclass(frozen=True)
class AssetRecord:
    """Provenance record for an exported ONNX detector asset."""

    name: str
    role: str
    framework: str
    source_weights: str
    source_sha256: str
    onnx_path: str
    onnx_sha256: str
    input_size: int
    num_classes: int
    onnx_input_dtype: str = "float32"
    output_logit_dim: int | None = None
    class_id_map: Mapping[int, str] = dataclasses.field(
        default_factory=lambda: dict(DEFAULT_CLASS_ID_MAP)
    )
    tool_versions: Mapping[str, str] = dataclasses.field(default_factory=dict)
    opset: int | None = 17

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "role": self.role,
            "framework": self.framework,
            "source_weights": self.source_weights,
            "source_sha256": self.source_sha256,
            "onnx_path": self.onnx_path,
            "onnx_sha256": self.onnx_sha256,
            "input_size": int(self.input_size),
            "num_classes": int(self.num_classes),
            "onnx_input_dtype": self.onnx_input_dtype,
            "output_logit_dim": self.output_logit_dim,
            "class_id_map": {
                str(int(k)): str(v) for k, v in self.class_id_map.items()
            },
            "tool_versions": dict(self.tool_versions),
            "opset": self.opset,
        }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA256 hex digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_asset_manifest(
    records: Sequence[AssetRecord], output: Path
) -> Path:
    """Atomically write asset manifest JSON, refusing to overwrite existing files."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "assets": [record.to_dict() for record in records],
    }
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output.parent), prefix=".manifest_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, output)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return output


def _validate_exported_onnx_float32(onnx_path: Path) -> None:
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    if not model.graph.input:
        raise ValueError(f"Exported ONNX has no inputs: {onnx_path}")
    elem_type = model.graph.input[0].type.tensor_type.elem_type
    if elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(
            f"Expected float32 ONNX input (TensorProto.FLOAT=1), got elem_type={elem_type}"
        )


def _default_yolo_exporter(staged_weights: Path, imgsz: int, opset: int) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(staged_weights))
    exported = model.export(
        format="onnx",
        imgsz=int(imgsz),
        opset=int(opset),
        simplify=False,
        dynamic=False,
        half=False,
    )
    exported_path = Path(exported)
    _validate_exported_onnx_float32(exported_path)
    return exported_path


def export_yolo(
    weights: Path,
    imgsz: int,
    output: Path,
    *,
    opset: int = 17,
    exporter: Callable[[Path, int, int], Path] | None = None,
) -> Path:
    """Export a YOLO `.pt` checkpoint to ONNX without touching source directories."""
    weights = Path(weights)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not weights.is_file():
        raise FileNotFoundError(f"Source YOLO weights not found: {weights}")
    if imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {imgsz}")

    output.parent.mkdir(parents=True, exist_ok=True)
    run_export = exporter or _default_yolo_exporter

    with tempfile.TemporaryDirectory(prefix="yolo_export_") as tmp_dir:
        staged_weights = Path(tmp_dir) / weights.name
        shutil.copy2(weights, staged_weights)
        exported_path = Path(run_export(staged_weights, int(imgsz), int(opset)))
        if not exported_path.is_file():
            raise FileNotFoundError(
                f"YOLO exporter did not produce expected file: {exported_path}"
            )
        fd, tmp_target = tempfile.mkstemp(
            dir=str(output.parent), prefix=".onnx_", suffix=".tmp"
        )
        os.close(fd)
        try:
            shutil.copy2(exported_path, tmp_target)
            os.replace(tmp_target, output)
        except Exception:
            if os.path.exists(tmp_target):
                os.remove(tmp_target)
            raise
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export YOLO checkpoint to ONNX.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)

    result = export_yolo(args.weights, args.imgsz, args.output, opset=args.opset)
    print(
        json.dumps(
            {
                "output": str(result),
                "source_sha256": sha256_file(args.weights),
                "onnx_sha256": sha256_file(result),
                "imgsz": args.imgsz,
                "opset": args.opset,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
