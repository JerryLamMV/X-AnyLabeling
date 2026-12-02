"""Detector adapters for aircraft_cascade with strict error surfacing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Protocol

from PIL import Image
from PyQt6.QtGui import QImage

from .proposals import Proposal


class DetectorExecutionError(RuntimeError):
    """Raised whenever image loading or detector inference fails."""


class DetectorPort(Protocol):
    """Uniform interface implemented by each cascade detector adapter."""

    source: str
    weight_hash: str
    input_size: int

    def predict(self, image: QImage, filename: str) -> list[Proposal]:
        ...

    def unload(self) -> None:
        ...


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_readable_image(image: QImage | None, filename: str | None) -> tuple[int, int]:
    """Validate that an image is genuinely readable before calling underlying models.

    Prevents legacy ``YOLO.predict_shapes`` / ``RFDETR.predict_shapes`` blocks
    from swallowing image-load failures into ``return []``.
    """
    if filename:
        path = Path(filename)
        if not path.is_file():
            raise DetectorExecutionError(f"Image file not found: {filename}")
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                w, h = img.size
            if w <= 0 or h <= 0:
                raise DetectorExecutionError(f"Invalid image dimensions: {w}x{h}")
            return int(w), int(h)
        except DetectorExecutionError:
            raise
        except Exception as exc:
            raise DetectorExecutionError(
                f"Failed to decode image {filename}: {exc}"
            ) from exc
    if isinstance(image, QImage) and not image.isNull():
        return int(image.width()), int(image.height())
    raise DetectorExecutionError("No readable image or filename provided")


def _shape_to_xyxy(shape: Any) -> tuple[float, float, float, float]:
    points = getattr(shape, "points", None) or []
    if len(points) < 2:
        raise DetectorExecutionError(
            f"Detector returned malformed shape with {len(points)} points"
        )
    xs = [float(p.x()) for p in points]
    ys = [float(p.y()) for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


class YoloDetectorAdapter:
    """Lazy-loading wrapper around existing ``YOLO11`` ONNX inference."""

    def __init__(
        self,
        source: str,
        model_config: str | Path | dict[str, Any],
        on_message=None,
    ) -> None:
        self.source = str(source).strip()
        if not self.source:
            raise ValueError("Detector source must be a non-empty string")
        self._model_config = model_config
        self._on_message = on_message or (lambda _msg: None)
        self._model: Any = None
        self._weight_hash: str | None = None
        self._input_size: int | None = None

    def _resolve_config_dict(self) -> dict[str, Any]:
        if isinstance(self._model_config, dict):
            return dict(self._model_config)
        from ..model import load_model_config

        cfg_path = Path(self._model_config)
        if not cfg_path.is_file():
            raise DetectorExecutionError(
                f"Detector config not found for {self.source}: {cfg_path}"
            )
        with cfg_path.open("r", encoding="utf-8") as handle:
            data = load_model_config(handle)
        if not isinstance(data, dict):
            raise DetectorExecutionError(
                f"Detector config is not a mapping: {cfg_path}"
            )
        return data

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ..yolo11 import YOLO11

            cfg = self._resolve_config_dict()
            model_path = Path(str(cfg["model_path"]))
            if not model_path.is_file():
                raise DetectorExecutionError(
                    f"ONNX model not found for {self.source}: {model_path}"
                )
            self._weight_hash = _sha256_file(model_path)
            self._model = YOLO11(cfg, on_message=self._on_message)
            input_shape = getattr(self._model, "input_shape", None)
            if input_shape and len(input_shape) >= 2:
                self._input_size = int(max(input_shape[0], input_shape[1]))
            else:
                self._input_size = int(cfg.get("input_width", 0))
            return self._model
        except DetectorExecutionError:
            raise
        except Exception as exc:
            raise DetectorExecutionError(
                f"Failed to load YOLO detector {self.source}: {exc}"
            ) from exc

    @property
    def weight_hash(self) -> str:
        if self._weight_hash is None:
            cfg = self._resolve_config_dict()
            model_path = Path(str(cfg.get("model_path", "")))
            if model_path.is_file():
                self._weight_hash = _sha256_file(model_path)
            else:
                self._weight_hash = ""
        return self._weight_hash

    @property
    def input_size(self) -> int:
        if self._input_size is None:
            cfg = self._resolve_config_dict()
            self._input_size = int(
                max(cfg.get("input_width", 0), cfg.get("input_height", 0))
            )
        return self._input_size

    def predict(self, image: QImage, filename: str) -> list[Proposal]:
        img_w, img_h = _validate_readable_image(image, filename)
        model = self._ensure_loaded()
        try:
            result = model.predict_shapes(image, filename)
        except Exception as exc:
            raise DetectorExecutionError(
                f"YOLO detector {self.source} failed on {filename}: {exc}"
            ) from exc
        if result is None or isinstance(result, list):
            # YOLO.predict_shapes returns raw [] only on caught errors.
            raise DetectorExecutionError(
                f"YOLO detector {self.source} returned error sentinel on {filename}"
            )

        proposals: list[Proposal] = []
        weight_hash = self.weight_hash
        input_size = self.input_size
        for idx, shape in enumerate(result.shapes):
            xyxy = _shape_to_xyxy(shape)
            try:
                proposal = Proposal.from_xyxy(
                    proposal_id=f"{self.source}_{idx:04d}",
                    source=self.source,
                    label=str(shape.label),
                    score=shape.score,
                    xyxy=xyxy,
                    weight_hash=weight_hash,
                    input_size=input_size,
                    image_size=(img_w, img_h),
                )
            except ValueError:
                continue
            proposals.append(proposal)
        return proposals

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.unload()
            finally:
                self._model = None


def build_detector_from_spec(
    spec: Mapping[str, Any], on_message=None
) -> DetectorPort:
    """Build a DetectorPort from a cascade YAML detector entry or injected fake."""
    source = str(spec.get("source", "")).strip()
    if not source:
        raise ValueError("Detector entry is missing a non-empty 'source' field")
    if "instance" in spec and spec["instance"] is not None:
        return spec["instance"]
    framework = str(spec.get("framework", "yolo11")).strip().lower()
    config_ref = spec.get("config_path") or spec.get("config")
    if config_ref is None:
        raise ValueError(
            f"Detector {source!r} requires either 'config_path', 'config', or 'instance'"
        )
    if framework == "yolo11":
        return YoloDetectorAdapter(source=source, model_config=config_ref, on_message=on_message)
    raise ValueError(f"Unsupported detector framework {framework!r} for source {source!r}")
