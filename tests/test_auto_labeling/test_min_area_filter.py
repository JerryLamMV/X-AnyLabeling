"""Tests for the min-area filter applied to YOLO detections."""

import types

import numpy as np
import pytest

from anylabeling.services.auto_labeling.__base__ import yolo as yolo_module
from anylabeling.services.auto_labeling import model_manager as mm_module


class _FilterHarness:
    """Minimal stand-in carrying only what ``_filter_by_area`` reads.

    ``YOLO`` derives from ``QObject``, whose metaclass refuses instances
    built without ``__init__``, and the real ``__init__`` builds an ONNX
    session. ``_filter_by_area`` itself touches nothing on the Qt side,
    so the production method is bound onto a plain object instead.
    """

    def __init__(self, task="det", min_area=0.0):
        self.task = task
        self.min_area = min_area


_FilterHarness._filter_by_area = (
    yolo_module.YOLO._filter_by_area
)
_FilterHarness.set_auto_labeling_min_area = (
    yolo_module.YOLO.set_auto_labeling_min_area
)


def _boxes(*xyxy):
    return np.array(xyxy, dtype=np.float32)


def test_zero_threshold_keeps_everything():
    harness = _FilterHarness(min_area=0.0)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    out = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.8]), None, None
    )

    np.testing.assert_array_equal(out[0], boxes)
    assert len(out[1]) == 2


def test_drops_boxes_below_threshold():
    harness = _FilterHarness(min_area=500.0)
    # areas: 1*1=1 (drop), 100*100=10000 (keep)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    class_ids = np.array([3, 5])
    scores = np.array([0.9, 0.8])

    out_boxes, out_classes, out_scores, _, _ = harness._filter_by_area(
        boxes, class_ids, scores, None, None
    )

    assert out_boxes.shape == (1, 4)
    np.testing.assert_array_equal(out_boxes[0], [0, 0, 100, 100])
    np.testing.assert_array_equal(out_classes, [5])
    np.testing.assert_array_equal(out_scores, [0.8])


def test_area_equal_to_threshold_is_kept():
    harness = _FilterHarness(min_area=10000.0)
    boxes = _boxes([0, 0, 100, 100])  # area exactly 10000

    out_boxes, _, _, _, _ = harness._filter_by_area(
        boxes, np.array([0]), np.array([0.9]), None, None
    )

    assert out_boxes.shape == (1, 4)


def test_obb_uses_width_times_height():
    harness = _FilterHarness(task="obb", min_area=500.0)
    # obb box is [cx, cy, w, h, angle]; areas are 10*10=100 (drop) and
    # 30*30=900 (keep). A naive (x2-x1)*(y2-y1) reading would treat
    # columns 0 and 2 as x1/x2 and get nonsense.
    boxes = np.array(
        [[50, 50, 10, 10, 0.0], [200, 200, 30, 30, 0.0]], dtype=np.float32
    )

    out_boxes, _, _, _, _ = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.9]), None, None
    )

    assert out_boxes.shape == (1, 5)
    np.testing.assert_array_equal(out_boxes[0][:4], [200, 200, 30, 30])


def test_empty_input_is_safe():
    harness = _FilterHarness(min_area=100.0)
    boxes = np.empty((0, 4), dtype=np.float32)

    out = harness._filter_by_area(
        boxes, np.array([]), np.array([]), None, None
    )

    assert out[0].shape == (0, 4)
    assert out[3] is None
    assert out[4] is None


def test_masks_and_keypoints_filtered_in_step():
    harness = _FilterHarness(task="seg", min_area=500.0)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    masks = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    keypoints = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)

    _, _, _, out_masks, out_kpts = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.8]), masks, keypoints
    )

    assert out_masks.shape == (1, 4, 4)
    np.testing.assert_array_equal(out_masks[0], masks[1])
    assert out_kpts.shape == (1, 3, 2)
    np.testing.assert_array_equal(out_kpts[0], keypoints[1])


def test_masks_as_list_are_filtered_in_step():
    """predict_shapes may hold masks as a list once converted upstream."""
    harness = _FilterHarness(task="seg", min_area=500.0)
    boxes = _boxes([0, 0, 1, 1], [0, 0, 100, 100])
    masks = [[0.0], [1.0]]
    keypoints = [[[0.0, 0.0]], [[1.0, 1.0]]]

    _, _, _, out_masks, out_kpts = harness._filter_by_area(
        boxes, np.array([0, 1]), np.array([0.9, 0.8]), masks, keypoints
    )

    assert out_masks == [[1.0]]
    assert out_kpts == [[[1.0, 1.0]]]


def test_yolo_init_reads_min_area_from_config():
    """YOLO.__init__ must wire the yaml key into self.min_area."""
    import inspect
    import re

    source = inspect.getsource(yolo_module.YOLO.__init__)
    match = re.search(
        r"self\.min_area\s*=\s*self\._coerce_min_area\(\s*"
        r"self\.config\.get\(\s*[\"']min_area[\"']",
        source,
    )

    assert match, "YOLO.__init__ does not read the min_area config key"


def test_coerce_min_area_handles_bad_config_values():
    """A malformed yaml value must not crash model loading."""
    assert yolo_module.YOLO._coerce_min_area("1000px") == 0.0
    assert yolo_module.YOLO._coerce_min_area(None) == 0.0
    assert yolo_module.YOLO._coerce_min_area(-5) == 0.0
    assert yolo_module.YOLO._coerce_min_area("42.5") == 42.5

def test_setter_rejects_non_numeric_value_without_raising():
    """A bad value must not escape a Qt slot as an exception."""
    harness = _FilterHarness(min_area=0.0)

    harness.set_auto_labeling_min_area("not-a-number")

    assert harness.min_area == 0.0


def test_setter_clamps_negative_values():
    harness = _FilterHarness(min_area=0.0)

    harness.set_auto_labeling_min_area(-50.0)

    assert harness.min_area == 0.0


class _RecordingTracker:
    """Tracker double that records the boxes it was handed."""

    def __init__(self):
        self.seen = None

    def update(self, scores, boxes, class_ids, image):
        self.seen = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        n = len(self.seen)
        return np.empty((0, 7), dtype=np.float32)


class _LiveHarness(yolo_module.YOLO):
    """Real YOLO subclass wiring, without an ONNX session.

    ``Model`` derives from ``QObject``, so the Qt base must be
    initialised explicitly; everything else is stubbed per test.
    """

    def __init__(self, min_area, tracker=None):
        from PyQt6.QtCore import QObject

        QObject.__init__(self)
        self.task = "det"
        self.model_type = "yolo11"
        self.min_area = min_area
        self.replace = True
        self.show_boxes = False
        self.epsilon_factor = 0.005
        self.tracker = tracker
        self.image_shape = (480, 640, 3)
        self.classes = ["a", "b"]

    def preprocess(self, image, upsample_mode="letterbox"):
        return np.zeros((1, 3, 64, 64), dtype=np.float32)

    def inference(self, blob):
        return [np.zeros((1, 7, 3), dtype=np.float32)]

    def postprocess(self, outputs):
        return (
            _boxes([0, 0, 1, 1], [0, 0, 100, 100]),
            np.array([0, 1]),
            np.array([0.9, 0.8]),
            None,
            None,
        )


def test_predict_shapes_drops_small_detections(monkeypatch):
    """The 1x1 box is dropped, the 100x100 box survives."""
    monkeypatch.setattr(
        yolo_module, "qt_img_to_rgb_cv_img", lambda image, path: image
    )
    harness = _LiveHarness(min_area=500.0)

    result = harness.predict_shapes(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    assert len(result.shapes) == 1
    assert result.shapes[0].points[2].x() == pytest.approx(100)


def test_predict_shapes_keeps_everything_when_disabled(monkeypatch):
    """min_area=0 must leave both detections in place."""
    monkeypatch.setattr(
        yolo_module, "qt_img_to_rgb_cv_img", lambda image, path: image
    )
    harness = _LiveHarness(min_area=0.0)

    result = harness.predict_shapes(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    assert len(result.shapes) == 2


def test_filter_runs_before_tracker(monkeypatch):
    """Discarded detections must never reach the tracker."""
    monkeypatch.setattr(
        yolo_module, "qt_img_to_rgb_cv_img", lambda image, path: image
    )
    tracker = _RecordingTracker()
    harness = _LiveHarness(min_area=500.0, tracker=tracker)

    harness.predict_shapes(np.zeros((480, 640, 3), dtype=np.uint8))

    assert tracker.seen is not None, "tracker was never called"
    assert tracker.seen.shape == (1, 4)
    # predict_shapes hands the tracker xywh, so the surviving 100x100
    # box at the origin arrives as [cx, cy, w, h] = [50, 50, 100, 100].
    np.testing.assert_array_equal(
        tracker.seen[0], [50, 50, 100, 100]
    )


class _ManagerHarness:
    """Carries only the state set_auto_labeling_min_area reads.

    ``ModelManager`` derives from ``QObject``, whose metaclass refuses
    instances built without ``__init__``. The production method is bound
    onto a plain object instead, mirroring the YOLO harness above.
    """


_ManagerHarness.set_auto_labeling_min_area = (
    mm_module.ModelManager.set_auto_labeling_min_area
)


def test_model_manager_forwards_min_area():
    received = []

    class _StubModel:
        def set_auto_labeling_min_area(self, value):
            received.append(value)

    manager = _ManagerHarness()
    manager.loaded_model_config = {"model": _StubModel()}

    manager.set_auto_labeling_min_area(250.0)

    assert received == [250.0]


def test_model_manager_ignores_min_area_without_loaded_model():
    manager = _ManagerHarness()
    manager.loaded_model_config = None

    # Must not raise.
    manager.set_auto_labeling_min_area(250.0)


def test_seg_boxes_are_scaled_to_source_before_filtering(monkeypatch):
    """Seg boxes must leave postprocess in source-image coordinates.

    Without the rescale, a 640x640 letterboxed prediction carries boxes in
    model input space, so the area filter would compare input-space areas
    against a source-pixel threshold and let small objects through.
    """
    import inspect

    source = inspect.getsource(yolo_module.YOLO.postprocess)
    seg_branch_start = source.index('if self.task == "seg":')
    # Both seg paths (end2end and plain) must rescale before returning.
    seg_branch = source[seg_branch_start:]
    obb_branch = seg_branch.index('elif self.task == "obb":')
    seg_branch = seg_branch[:obb_branch]

    assert seg_branch.count("scale_boxes(") == 2, (
        "both the end-to-end and plain seg paths must rescale boxes"
    )
