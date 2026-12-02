"""Compare PyTorch native vs float32 ONNX detector predictions on fixed sample images."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def _ensure_ort_importable() -> None:
    try:
        import onnxruntime  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    base_site = Path(sys.base_prefix) / "Lib" / "site-packages"
    if base_site.is_dir() and str(base_site) not in sys.path:
        sys.path.append(str(base_site))


@dataclasses.dataclass(frozen=True)
class DetectionBox:
    """Single detection box in original image pixel coordinates."""

    label: str
    score: float
    xyxy: tuple[float, float, float, float]
    raw_class_id: int | None = None


@dataclasses.dataclass(frozen=True)
class ParitySummary:
    """One-to-one parity statistics between native and ONNX detections."""

    matched_count: int
    class_mismatches: int
    unmatched_native: int
    unmatched_onnx: int
    mean_coord_diff_px: float
    max_coord_diff_px: float
    max_score_diff: float

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_parity_summary(
    native: Sequence[DetectionBox],
    onnx_boxes: Sequence[DetectionBox],
    iou_threshold: float = 0.5,
) -> ParitySummary:
    """Match detections one-to-one by IoU and measure class/box/score parity."""
    if not native or not onnx_boxes:
        return ParitySummary(
            matched_count=0,
            class_mismatches=0,
            unmatched_native=len(native),
            unmatched_onnx=len(onnx_boxes),
            mean_coord_diff_px=0.0,
            max_coord_diff_px=0.0,
            max_score_diff=0.0,
        )

    iou_matrix = np.zeros((len(native), len(onnx_boxes)), dtype=np.float64)
    for i, nb in enumerate(native):
        for j, ob in enumerate(onnx_boxes):
            iou_matrix[i, j] = box_iou(nb.xyxy, ob.xyxy)

    row_ind, col_ind = linear_sum_assignment(1.0 - iou_matrix)

    coord_diffs: list[float] = []
    score_diffs: list[float] = []
    matched = 0
    class_mismatches = 0
    for i, j in zip(row_ind, col_ind):
        if iou_matrix[i, j] < iou_threshold:
            continue
        matched += 1
        nb = native[i]
        ob = onnx_boxes[j]
        if nb.label != ob.label:
            class_mismatches += 1
        diffs = [abs(a - b) for a, b in zip(nb.xyxy, ob.xyxy)]
        coord_diffs.extend(diffs)
        score_diffs.append(abs(nb.score - ob.score))

    return ParitySummary(
        matched_count=matched,
        class_mismatches=class_mismatches,
        unmatched_native=len(native) - matched,
        unmatched_onnx=len(onnx_boxes) - matched,
        mean_coord_diff_px=float(np.mean(coord_diffs)) if coord_diffs else 0.0,
        max_coord_diff_px=float(np.max(coord_diffs)) if coord_diffs else 0.0,
        max_score_diff=float(np.max(score_diffs)) if score_diffs else 0.0,
    )


def inspect_onnx_io(onnx_path: Path) -> dict:
    """Inspect ONNX input/output tensor names, shapes, and types via ORT."""
    _ensure_ort_importable()
    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    return {
        "inputs": [
            {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
            for inp in sess.get_inputs()
        ],
        "outputs": [
            {"name": out.name, "shape": list(out.shape), "type": out.type}
            for out in sess.get_outputs()
        ],
    }


def _run_yolo_native(
    weights: Path, image_paths: Sequence[Path], imgsz: int, conf: float
) -> dict[str, list[DetectionBox]]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = model.names
    results: dict[str, list[DetectionBox]] = {}
    for path in image_paths:
        preds = model.predict(
            source=str(path), imgsz=imgsz, conf=conf, iou=0.45, verbose=False
        )
        boxes_out: list[DetectionBox] = []
        for box in preds[0].boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            label = str(names[cls_id])
            boxes_out.append(
                DetectionBox(
                    label=label, score=score, xyxy=xyxy, raw_class_id=cls_id
                )
            )
        results[str(path)] = boxes_out
    return results


def _run_yolo_onnx(
    onnx_path: Path,
    image_paths: Sequence[Path],
    imgsz: int,
    conf: float,
    class_id_map: Mapping[int, str],
) -> dict[str, list[DetectionBox]]:
    import cv2
    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    results: dict[str, list[DetectionBox]] = {}

    for path in image_paths:
        img_bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        h0, w0 = img_bgr.shape[:2]
        r = min(imgsz / h0, imgsz / w0)
        new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        dw = (imgsz - new_w) / 2.0
        dh = (imgsz - new_h) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        raw = sess.run(None, {input_name: blob})[0][0].T  # (N, 4 + num_classes)
        cx, cy, bw, bh = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        cls_scores = raw[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(raw)), cls_ids]
        keep = scores >= conf
        if not np.any(keep):
            results[str(path)] = []
            continue

        x1 = (cx[keep] - bw[keep] / 2.0 - left) / r
        y1 = (cy[keep] - bh[keep] / 2.0 - top) / r
        x2 = (cx[keep] + bw[keep] / 2.0 - left) / r
        y2 = (cy[keep] + bh[keep] / 2.0 - top) / r
        x1 = np.clip(x1, 0, w0)
        y1 = np.clip(y1, 0, h0)
        x2 = np.clip(x2, 0, w0)
        y2 = np.clip(y2, 0, h0)
        kept_scores = scores[keep]
        kept_cls = cls_ids[keep]

        # Class-wise NMS matching Ultralytics default (iou=0.45)
        final_boxes: list[DetectionBox] = []
        for cid in np.unique(kept_cls):
            idx = np.where(kept_cls == cid)[0]
            xywh_list = [
                [float(x1[k]), float(y1[k]), float(x2[k] - x1[k]), float(y2[k] - y1[k])]
                for k in idx
            ]
            sc_list = [float(kept_scores[k]) for k in idx]
            nms_idx = cv2.dnn.NMSBoxes(xywh_list, sc_list, conf, 0.45)
            if len(nms_idx) == 0:
                continue
            for m in np.array(nms_idx).reshape(-1):
                k = idx[int(m)]
                final_boxes.append(
                    DetectionBox(
                        label=class_id_map[int(cid)],
                        score=float(kept_scores[k]),
                        xyxy=(float(x1[k]), float(y1[k]), float(x2[k]), float(y2[k])),
                        raw_class_id=int(cid),
                    )
                )
        results[str(path)] = final_boxes
    return results


def _run_rfdetr_native(
    checkpoint: Path,
    image_paths: Sequence[Path],
    resolution: int,
    num_classes: int,
    conf: float,
    class_names: Mapping[int, str],
) -> tuple[dict[str, list[DetectionBox]], set[int]]:
    from PIL import Image
    from rfdetr import RFDETRLarge

    model = RFDETRLarge(
        pretrain_weights=str(checkpoint),
        resolution=resolution,
        num_classes=num_classes,
        trust_checkpoint=True,
    )
    results: dict[str, list[DetectionBox]] = {}
    observed_ids: set[int] = set()
    for path in image_paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            dets = model.predict(rgb, threshold=conf)
        boxes_out: list[DetectionBox] = []
        for xyxy, score, cid in zip(dets.xyxy, dets.confidence, dets.class_id):
            cid_int = int(cid)
            observed_ids.add(cid_int)
            label = class_names.get(cid_int, str(cid_int))
            boxes_out.append(
                DetectionBox(
                    label=label,
                    score=float(score),
                    xyxy=tuple(float(v) for v in xyxy),
                    raw_class_id=cid_int,
                )
            )
        results[str(path)] = boxes_out
    return results, observed_ids


def _run_rfdetr_onnx(
    onnx_path: Path,
    image_paths: Sequence[Path],
    resolution: int,
    conf: float,
    class_id_map: Mapping[int, str],
) -> tuple[dict[str, list[DetectionBox]], int, set[int]]:
    _ensure_ort_importable()
    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    results: dict[str, list[DetectionBox]] = {}
    logit_dim = -1
    observed_ids: set[int] = set()

    for path in image_paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            w0, h0 = rgb.size
            resized = rgb.resize((resolution, resolution), Image.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
        blob = ((arr.transpose(2, 0, 1) - mean) / std)[None, ...]
        outs = sess.run(None, {input_name: blob})
        out_boxes, out_logits = outs[0], outs[1]
        logit_dim = int(out_logits.shape[2])
        prob = 1.0 / (1.0 + np.exp(-np.clip(out_logits, -88.0, 88.0)))
        flat = prob.reshape(1, -1)
        num_select = min(300, flat.shape[1])
        topk_idx = np.argpartition(-flat, num_select - 1, axis=1)[:, :num_select]
        topk_vals = np.take_along_axis(flat, topk_idx, axis=1)
        order = np.argsort(-topk_vals, axis=1)
        scores = np.take_along_axis(topk_vals, order, axis=1)[0]
        topk_idx = np.take_along_axis(topk_idx, order, axis=1)[0]
        box_idx = topk_idx // logit_dim
        cls_ids = topk_idx % logit_dim

        keep = scores >= conf
        boxes_out: list[DetectionBox] = []
        for bi, sc, cid in zip(box_idx[keep], scores[keep], cls_ids[keep]):
            cid_int = int(cid)
            observed_ids.add(cid_int)
            if cid_int not in class_id_map:
                continue
            cx, cy, bw, bh = out_boxes[0, int(bi)]
            x1 = float((cx - 0.5 * bw) * w0)
            y1 = float((cy - 0.5 * bh) * h0)
            x2 = float((cx + 0.5 * bw) * w0)
            y2 = float((cy + 0.5 * bh) * h0)
            boxes_out.append(
                DetectionBox(
                    label=class_id_map[cid_int],
                    score=float(sc),
                    xyxy=(x1, y1, x2, y2),
                    raw_class_id=cid_int,
                )
            )
        results[str(path)] = boxes_out
    return results, logit_dim, observed_ids


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check PyTorch vs ONNX parity.")
    parser.add_argument("--framework", choices=("yolo", "rfdetr"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--class-offset", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    class_id_map = {
        args.class_offset: "FixedWing",
        args.class_offset + 1: "MultRotor",
    }
    io_info = inspect_onnx_io(args.onnx)
    extra: dict = {}

    if args.framework == "yolo":
        native = _run_yolo_native(args.weights, args.images, args.imgsz, args.conf)
        onnx_res = _run_yolo_onnx(
            args.onnx, args.images, args.imgsz, args.conf, class_id_map
        )
    else:
        native, native_ids = _run_rfdetr_native(
            args.weights, args.images, args.imgsz, 2, args.conf, class_id_map
        )
        onnx_res, logit_dim, onnx_ids = _run_rfdetr_onnx(
            args.onnx, args.images, args.imgsz, args.conf, class_id_map
        )
        extra["output_logit_dim"] = logit_dim
        extra["native_observed_class_ids"] = sorted(native_ids)
        extra["onnx_observed_class_ids"] = sorted(onnx_ids)

    per_image = {}
    all_native: list[DetectionBox] = []
    all_onnx: list[DetectionBox] = []
    coord_means: list[float] = []
    total_matched = 0
    total_mismatches = 0
    max_coord = 0.0
    max_score = 0.0

    for img_path in args.images:
        key = str(img_path)
        summary = compute_parity_summary(native[key], onnx_res[key], iou_threshold=0.5)
        per_image[img_path.name] = summary.to_dict()
        all_native.extend(native[key])
        all_onnx.extend(onnx_res[key])
        if summary.matched_count > 0:
            coord_means.append(summary.mean_coord_diff_px)
        total_matched += summary.matched_count
        total_mismatches += summary.class_mismatches
        max_coord = max(max_coord, summary.max_coord_diff_px)
        max_score = max(max_score, summary.max_score_diff)

    report = {
        "framework": args.framework,
        "weights": str(args.weights),
        "onnx": str(args.onnx),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "class_id_map": {str(k): v for k, v in class_id_map.items()},
        "io": io_info,
        "total_native": len(all_native),
        "total_onnx": len(all_onnx),
        "total_matched": total_matched,
        "total_class_mismatches": total_mismatches,
        "mean_coord_diff_px": float(np.mean(coord_means)) if coord_means else 0.0,
        "max_coord_diff_px": max_coord,
        "max_score_diff": max_score,
        "per_image": per_image,
        **extra,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
