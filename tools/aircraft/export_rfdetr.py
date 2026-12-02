"""Reproducible RF-DETR float32 ONNX export wrapper."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.aircraft.export_yolo import sha256_file


def _ensure_onnx_importable() -> None:
    try:
        import onnx  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    base_site = Path(sys.base_prefix) / "Lib" / "site-packages"
    if base_site.is_dir() and str(base_site) not in sys.path:
        sys.path.append(str(base_site))


def _validate_exported_onnx_float32(onnx_path: Path) -> None:
    _ensure_onnx_importable()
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


def _default_rfdetr_exporter(
    checkpoint: Path,
    resolution: int,
    num_classes: int,
    staging_dir: Path,
    opset: int,
    *,
    trust_checkpoint: bool,
    fp16: bool,
) -> Path:
    _ensure_onnx_importable()
    from rfdetr import RFDETRLarge

    model = RFDETRLarge(
        pretrain_weights=str(checkpoint),
        resolution=int(resolution),
        num_classes=int(num_classes),
        trust_checkpoint=trust_checkpoint,
    )
    exported = model.export(
        output_dir=str(staging_dir),
        shape=(int(resolution), int(resolution)),
        opset_version=int(opset),
        format="onnx",
        fp16=fp16,
        verbose=False,
    )
    exported_path = Path(exported) if exported is not None else None
    if exported_path is None or not exported_path.is_file():
        candidates = sorted(staging_dir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(
                f"RF-DETR exporter produced no .onnx in {staging_dir}"
            )
        exported_path = candidates[0]
    _validate_exported_onnx_float32(exported_path)
    return exported_path


def export_rfdetr(
    checkpoint: Path,
    resolution: int,
    num_classes: int,
    output: Path,
    *,
    opset: int = 17,
    exporter: Callable[..., Path] | None = None,
) -> Path:
    """Export an RF-DETR `.pth` checkpoint to float32 ONNX without overwriting outputs."""
    checkpoint = Path(checkpoint)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Source RF-DETR checkpoint not found: {checkpoint}")
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    output.parent.mkdir(parents=True, exist_ok=True)
    run_export = exporter or _default_rfdetr_exporter

    with tempfile.TemporaryDirectory(prefix="rfdetr_export_") as tmp_dir:
        staging_dir = Path(tmp_dir)
        exported_path = Path(
            run_export(
                checkpoint,
                int(resolution),
                int(num_classes),
                staging_dir,
                int(opset),
                trust_checkpoint=True,
                fp16=False,
            )
        )
        if not exported_path.is_file():
            raise FileNotFoundError(
                f"RF-DETR exporter did not produce expected file: {exported_path}"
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
    parser = argparse.ArgumentParser(
        description="Export RF-DETR checkpoint to float32 ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=704)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)

    result = export_rfdetr(
        args.checkpoint,
        args.resolution,
        args.num_classes,
        args.output,
        opset=args.opset,
    )
    print(
        json.dumps(
            {
                "output": str(result),
                "source_sha256": sha256_file(args.checkpoint),
                "onnx_sha256": sha256_file(result),
                "resolution": args.resolution,
                "num_classes": args.num_classes,
                "opset": args.opset,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
