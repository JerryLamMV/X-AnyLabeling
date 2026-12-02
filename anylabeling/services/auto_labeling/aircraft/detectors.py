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


def _qimage_to_pil_rgb(image: QImage) -> Image.Image:
    """Convert an in-memory QImage directly into a PIL RGB Image."""
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    width = rgb.width()
    height = rgb.height()
    ptr = rgb.bits()
    ptr.setsize(rgb.sizeInBytes())
    raw = bytes(ptr)
    bytes_per_line = rgb.bytesPerLine()
    return Image.frombytes("RGB", (width, height), raw, "raw", "RGB", bytes_per_line, 1)


def _parse_class_id_map(cfg: Mapping[str, Any]) -> dict[int, str]:
    raw_map = cfg.get("class_id_map") or cfg.get("classes")
    if isinstance(raw_map, Mapping):
        return {int(k): str(v) for k, v in raw_map.items()}
    if isinstance(raw_map, list):
        return {idx: str(name) for idx, name in enumerate(raw_map)}
    return {0: "FixedWing", 1: "MultRotor"}


class RfDetrDetectorAdapter:
    """Lazy-loading RF-DETR ONNX adapter with safe 3-logit class filtering and no global NMS."""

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
        self._net: Any = None
        self._cfg_cache: dict[str, Any] | None = None
        self._weight_hash: str | None = None
        self._input_size: int | None = None

    def _resolve_config_dict(self) -> dict[str, Any]:
        if self._cfg_cache is not None:
            return self._cfg_cache
        if isinstance(self._model_config, dict):
            self._cfg_cache = dict(self._model_config)
            return self._cfg_cache
        from ..model import load_model_config

        cfg_path = Path(self._model_config)
        if not cfg_path.is_file():
            raise DetectorExecutionError(
                f"RF-DETR config not found for {self.source}: {cfg_path}"
            )
        with cfg_path.open("r", encoding="utf-8") as handle:
            data = load_model_config(handle)
        if not isinstance(data, dict):
            raise DetectorExecutionError(
                f"RF-DETR config is not a mapping: {cfg_path}"
            )
        self._cfg_cache = data
        return self._cfg_cache

    def _ensure_loaded(self) -> Any:
        if self._net is not None:
            return self._net
        try:
            from anylabeling.app_info import __preferred_device__
            from ..engines.build_onnx_engine import OnnxBaseModel

            cfg = self._resolve_config_dict()
            model_path = Path(str(cfg["model_path"]))
            if not model_path.is_file():
                raise DetectorExecutionError(
                    f"RF-DETR ONNX model not found for {self.source}: {model_path}"
                )
            self._weight_hash = _sha256_file(model_path)
            self._net = OnnxBaseModel(str(model_path), __preferred_device__)
            _, _, inp_h, inp_w = self._net.get_input_shape()
            if isinstance(inp_w, int) and isinstance(inp_h, int):
                self._input_size = int(max(inp_w, inp_h))
            else:
                self._input_size = int(
                    max(cfg.get("input_width", 704), cfg.get("input_height", 704))
                )
            return self._net
        except DetectorExecutionError:
            raise
        except Exception as exc:
            raise DetectorExecutionError(
                f"Failed to load RF-DETR detector {self.source}: {exc}"
            ) from exc

    @property
    def weight_hash(self) -> str:
        if self._weight_hash is None:
            cfg = self._resolve_config_dict()
            model_path = Path(str(cfg.get("model_path", "")))
            self._weight_hash = _sha256_file(model_path) if model_path.is_file() else ""
        return self._weight_hash

    @property
    def input_size(self) -> int:
        if self._input_size is None:
            cfg = self._resolve_config_dict()
            self._input_size = int(
                max(cfg.get("input_width", 704), cfg.get("input_height", 704))
            )
        return self._input_size

    def _load_pil_rgb(self, image: QImage | None, filename: str | None) -> Image.Image:
        if filename:
            path = Path(filename)
            if not path.is_file():
                raise DetectorExecutionError(f"Image file not found: {filename}")
            try:
                with Image.open(path) as img:
                    return img.convert("RGB")
            except Exception as exc:
                raise DetectorExecutionError(
                    f"Failed to read image {filename}: {exc}"
                ) from exc
        if isinstance(image, QImage) and not image.isNull():
            return _qimage_to_pil_rgb(image)
        raise DetectorExecutionError("No readable image or filename provided for RF-DETR")

    def predict(self, image: QImage, filename: str) -> list[Proposal]:
        import numpy as np

        pil_img = self._load_pil_rgb(image, filename)
        img_w, img_h = pil_img.size
        if img_w <= 0 or img_h <= 0:
            raise DetectorExecutionError(f"Invalid image dimensions: {img_w}x{img_h}")

        net = self._ensure_loaded()
        cfg = self._resolve_config_dict()
        conf_thres = float(cfg.get("conf_threshold", 0.20))
        num_select = int(cfg.get("num_select", 300))
        class_id_map = _parse_class_id_map(cfg)
        inp_size = self.input_size

        try:
            resized = pil_img.resize((inp_size, inp_size), Image.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
            blob = ((arr.transpose(2, 0, 1) - mean) / std)[None, ...].astype(np.float32)
            outs = net.get_ort_inference(blob, extract=False, squeeze=False)
            out_boxes, out_logits = outs[0], outs[1]
        except Exception as exc:
            raise DetectorExecutionError(
                f"RF-DETR inference failed for {self.source} on {filename}: {exc}"
            ) from exc

        logit_dim = int(out_logits.shape[2])
        prob = 1.0 / (1.0 + np.exp(-np.clip(out_logits, -88.0, 88.0)))
        flat = prob.reshape(1, -1)
        k = min(num_select, flat.shape[1])
        topk_idx = np.argpartition(-flat, k - 1, axis=1)[:, :k]
        topk_vals = np.take_along_axis(flat, topk_idx, axis=1)
        order = np.argsort(-topk_vals, axis=1)
        scores = np.take_along_axis(topk_vals, order, axis=1)[0]
        topk_idx = np.take_along_axis(topk_idx, order, axis=1)[0]
        box_idx = topk_idx // logit_dim
        cls_ids = topk_idx % logit_dim

        proposals: list[Proposal] = []
        weight_hash = self.weight_hash
        for idx, (bi, score_val, cid) in enumerate(zip(box_idx, scores, cls_ids)):
            if float(score_val) < conf_thres:
                continue
            cid_int = int(cid)
            # Explicitly filter unmapped background class index (e.g. index 2 on 3-logit head)
            if cid_int not in class_id_map:
                continue
            label = class_id_map[cid_int]
            cx, cy, bw, bh = out_boxes[0, int(bi)]
            xyxy = (
                float((cx - 0.5 * bw) * img_w),
                float((cy - 0.5 * bh) * img_h),
                float((cx + 0.5 * bw) * img_w),
                float((cy + 0.5 * bh) * img_h),
            )
            try:
                proposals.append(
                    Proposal.from_xyxy(
                        proposal_id=f"{self.source}_{idx:04d}",
                        source=self.source,
                        label=label,
                        score=float(score_val),
                        xyxy=xyxy,
                        weight_hash=weight_hash,
                        input_size=inp_size,
                        image_size=(img_w, img_h),
                    )
                )
            except ValueError:
                continue
        return proposals

    def unload(self) -> None:
        self._net = None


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
    if framework == "rfdetr":
        return RfDetrDetectorAdapter(source=source, model_config=config_ref, on_message=on_message)
    raise ValueError(f"Unsupported detector framework {framework!r} for source {source!r}")
