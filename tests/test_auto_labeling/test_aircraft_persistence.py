"""Unit tests for aircraft pipeline safe persistence, rerun locking, and batch pre-skip."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt6 import QtCore, QtWidgets
import pytest

from anylabeling.services.auto_labeling.aircraft.contracts import (
    build_pipeline_metadata,
)
from anylabeling.services.auto_labeling.aircraft.persistence import (
    atomic_write_json,
    canonical_shapes_hash,
    merge_pipeline_result,
    pipeline_rerun_allowed,
)
from anylabeling.services.auto_labeling.types import AutoLabelingResult
from anylabeling.views.labeling.shape import Shape
from anylabeling.views.labeling.utils import batch


def _make_rect_shape(
    label: str = "FixedWing",
    x1: float = 10.0,
    y1: float = 20.0,
    x2: float = 50.0,
    y2: float = 60.0,
    proposal_id: str = "r7_0000",
) -> Shape:
    s = Shape(label=label, score=0.9, shape_type="rectangle", description="")
    s.add_point(QtCore.QPointF(x1, y1))
    s.add_point(QtCore.QPointF(x2, y1))
    s.add_point(QtCore.QPointF(x2, y2))
    s.add_point(QtCore.QPointF(x1, y2))
    s.other_data.update(
        {
            "proposal_id": proposal_id,
            "review_status": "pending",
            "acceptance_tier": "review_consensus",
        }
    )
    return s


def _make_pipeline_result(
    shapes: list[Shape],
    *,
    image_path: str = "img.png",
    image_route: str = "review_required",
    run_id: str = "run_1",
    failed: bool = False,
) -> AutoLabelingResult:
    shape_dicts = [s.to_dict() for s in shapes]
    meta = build_pipeline_metadata(
        image_route=image_route,
        review_required=(image_route != "auto_accept"),
        auto_exportable=(image_route == "auto_accept"),
        domain_id="cam1:sky:640x480",
        pipeline_run_id=run_id,
        source_shapes_hash=canonical_shapes_hash(shape_dicts),
    )
    res = AutoLabelingResult(
        shapes,
        replace=False,
        image_path=image_path,
        image_metadata={"pipeline": meta},
    )
    res.failed = failed
    return res


def test_human_edit_blocks_pipeline_rerun():
    label_data = {
        "shapes": [],
        "checked": False,
        "target_presence": "present",
        "description": "human note",
        "image_tags": ["keep_tag"],
    }
    result = _make_pipeline_result([_make_rect_shape()])

    merged = merge_pipeline_result(label_data, result)
    assert merged["checked"] is False
    assert merged["target_presence"] == "present"
    assert merged["description"] == "human note"
    assert merged["image_tags"] == ["keep_tag"]
    assert pipeline_rerun_allowed(merged) is True

    # Moving a box vertex invalidates the hash and blocks rerun
    edited = json.loads(json.dumps(merged))
    edited["shapes"][0]["points"][0][0] += 3.0
    assert pipeline_rerun_allowed(edited) is False

    # Changing review_status (e.g. human marks false_positive) also blocks rerun
    reviewed = json.loads(json.dumps(merged))
    reviewed["shapes"][0]["review_status"] = "false_positive"
    assert pipeline_rerun_allowed(reviewed) is False


def test_checked_or_non_pipeline_human_labels_never_allow_rerun():
    assert pipeline_rerun_allowed({"checked": True, "shapes": []}) is False
    assert (
        pipeline_rerun_allowed(
            {
                "checked": False,
                "shapes": [
                    {
                        "label": "FixedWing",
                        "shape_type": "rectangle",
                        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    }
                ],
            }
        )
        is False
    )
    # Empty fresh label without pipeline metadata is allowed
    assert pipeline_rerun_allowed({"checked": False, "shapes": []}) is True


def test_idempotent_rerun_replaces_prior_pipeline_shapes_without_duplicating():
    initial = {"shapes": [], "checked": False}
    first = merge_pipeline_result(initial, _make_pipeline_result([_make_rect_shape()], run_id="run_1"))
    assert len(first["shapes"]) == 1

    second = merge_pipeline_result(
        first,
        _make_pipeline_result(
            [_make_rect_shape(x1=12.0, x2=52.0, proposal_id="r7_0001")],
            run_id="run_2",
        ),
    )
    assert len(second["shapes"]) == 1
    assert second["shapes"][0]["proposal_id"] == "r7_0001"
    assert second["pipeline"]["pipeline_run_id"] == "run_2"


def test_no_detection_writes_image_pipeline_without_fabricating_shapes():
    result = _make_pipeline_result([], image_route="review_no_detection")
    merged = merge_pipeline_result({"shapes": [], "checked": False}, result)
    assert merged["shapes"] == []
    assert merged["checked"] is False
    assert merged["pipeline"]["image_route"] == "review_no_detection"
    assert merged["pipeline"]["review_required"] is True


def test_atomic_write_json_leaves_original_intact_on_failure(tmp_path):
    target = tmp_path / "sample.json"
    target.write_text('{"checked": true, "shapes": []}', encoding="utf-8")

    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "checked": True,
        "shapes": [],
    }
    assert list(tmp_path.glob("*.tmp")) == []


def test_batch_thread_skips_human_locked_json_before_inference(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img_locked = tmp_path / "locked.png"
    img_fresh = tmp_path / "fresh.png"
    Image.new("RGB", (64, 64), (0, 0, 0)).save(img_locked)
    Image.new("RGB", (64, 64), (0, 0, 0)).save(img_fresh)

    (tmp_path / "locked.json").write_text(
        json.dumps(
            {
                "checked": False,
                "shapes": [
                    {
                        "label": "FixedWing",
                        "shape_type": "rectangle",
                        "points": [[1, 1], [10, 1], [10, 10], [1, 10]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    skipped_log: list[tuple[str, str]] = []
    predicted_files: list[str] = []

    class FakeCascadeModel:
        def should_skip_existing_label(self, label_data):
            return not pipeline_rerun_allowed(label_data)

        def record_skipped_image(self, image_path, reason="skipped_human_locked"):
            skipped_log.append((image_path, reason))

    model = FakeCascadeModel()

    def fake_predict(_image, image_file, **_kwargs):
        predicted_files.append(image_file)
        return _make_pipeline_result([_make_rect_shape()], image_path=image_file)

    manager = SimpleNamespace(
        loaded_model_config={"type": "aircraft_cascade", "model": model},
        predict_shapes=fake_predict,
        set_auto_labeling_reset_tracker=lambda: None,
    )
    fake_app = SimpleNamespace(
        image=object(),
        output_dir=None,
        cancel_processing=False,
        auto_labeling_widget=SimpleNamespace(model_manager=manager),
    )

    thread = batch.BatchProcessingThread(
        fake_app,
        [str(img_locked), str(img_fresh)],
        0,
        "aircraft_cascade",
        "",
        False,
        False,
    )
    thread.run()

    assert predicted_files == [str(img_fresh)]
    assert len(skipped_log) == 1
    assert skipped_log[0][0] == str(img_locked)
    # Locked file was not modified
    locked_after = json.loads((tmp_path / "locked.json").read_text(encoding="utf-8"))
    assert "pipeline" not in locked_after
    # Fresh file got atomic pipeline JSON
    fresh_after = json.loads((tmp_path / "fresh.json").read_text(encoding="utf-8"))
    assert fresh_after["checked"] is False
    assert fresh_after["pipeline"]["image_route"] == "review_required"
    assert len(fresh_after["shapes"]) == 1


def test_batch_range_dialog_displays_readonly_domain_summary():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    summary_text = "Manifest: missing/invalid | Domain: unknown | Mode: calibration"
    dialog = batch.BatchRangeDialog(5, 1, batch_summary=summary_text)
    try:
        labels = [lbl.text() for lbl in dialog.findChildren(QtWidgets.QLabel)]
        assert summary_text in labels
        # No checkbox or toggle allows switching to stable mode
        checkbox_texts = [cb.text().lower() for cb in dialog.findChildren(QtWidgets.QCheckBox)]
        assert not any("stable" in t or "稳定" in t for t in checkbox_texts)
    finally:
        dialog.close()


def test_single_image_new_shapes_protects_checked_and_syncs_pipeline(tmp_path):
    from anylabeling.views.labeling.label_widget import LabelingWidget

    img_a = str(tmp_path / "a.png")
    img_b = str(tmp_path / "b.png")
    loaded_calls: list[tuple[list[Shape], bool]] = []
    dirty_calls: list[bool] = []

    class FakeCanvas:
        def __init__(self, shapes=None):
            self.shapes = list(shapes or [])
            self.relations = []

        def update(self):
            pass

    class FakeLabelList:
        def clear(self):
            pass

        def find_item_by_shape(self, _shape):
            return None

        def remove_item(self, _item):
            pass

    def make_widget(filename, shapes=None, other_data=None):
        canvas = FakeCanvas(shapes)

        def load_shapes(new_shapes, replace=True):
            loaded_calls.append((list(new_shapes), replace))
            if replace:
                canvas.shapes = list(new_shapes)
            else:
                canvas.shapes.extend(new_shapes)

        return SimpleNamespace(
            image=object(),
            image_path=filename,
            filename=filename,
            canvas=canvas,
            label_list=FakeLabelList(),
            other_data=dict(other_data or {"checked": False}),
            load_shapes=load_shapes,
            set_dirty=lambda: dirty_calls.append(True),
            _sync_annotation_checked_state=lambda: None,
        )

    # 1. Checked image refuses pipeline result and keeps checked=True
    w_checked = make_widget(img_a, other_data={"checked": True, "target_presence": "present"})
    LabelingWidget.new_shapes_from_auto_labeling(
        w_checked, _make_pipeline_result([_make_rect_shape()], image_path=img_a)
    )
    assert w_checked.other_data["checked"] is True
    assert w_checked.canvas.shapes == []
    assert dirty_calls == []

    # 2. Stale async image_path is ignored
    w_stale = make_widget(img_a, other_data={"checked": False})
    LabelingWidget.new_shapes_from_auto_labeling(
        w_stale, _make_pipeline_result([_make_rect_shape()], image_path=img_b)
    )
    assert w_stale.canvas.shapes == []

    # 3. Fresh image applies shapes, syncs other_data["pipeline"], and idempotent rerun replaces cleanly
    w_fresh = make_widget(img_a, other_data={"checked": False, "target_presence": "present"})
    LabelingWidget.new_shapes_from_auto_labeling(
        w_fresh, _make_pipeline_result([_make_rect_shape(proposal_id="p1")], image_path=img_a, run_id="run_1")
    )
    assert len(w_fresh.canvas.shapes) == 1
    assert w_fresh.other_data["pipeline"]["pipeline_run_id"] == "run_1"
    assert w_fresh.other_data["checked"] is False
    assert w_fresh.other_data["target_presence"] == "present"

    LabelingWidget.new_shapes_from_auto_labeling(
        w_fresh, _make_pipeline_result([_make_rect_shape(proposal_id="p2")], image_path=img_a, run_id="run_2")
    )
    assert len(w_fresh.canvas.shapes) == 1
    assert w_fresh.canvas.shapes[0].other_data["proposal_id"] == "p2"
    assert w_fresh.other_data["pipeline"]["pipeline_run_id"] == "run_2"
