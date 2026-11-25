import json
import os
from unittest.mock import Mock

import pytest
from PIL import Image
from PyQt6 import QtCore, QtWidgets

from anylabeling.services.auto_labeling.types import AutoLabelingMode
from anylabeling.views.labeling.label_file import LabelFile, LabelFileError

pytest_plugins = ["tests.test_labeling.test_check_status"]


def read_label(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def test_new_image_starts_unconfirmed(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)

    assert widget.load_file(path)

    assert widget._target_presence() == "unconfirmed"
    assert widget.canvas_adjustment.target_presence_buttons[
        "unconfirmed"
    ].isChecked()


def test_absent_selection_saves_empty_shapes_immediately(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)

    widget.set_target_presence("absent")

    assert widget._target_presence() == "absent"
    data = read_label(widget.get_label_file())
    assert data["target_presence"] == "absent"
    assert data["shapes"] == []
    assert not widget.dirty


def test_absent_state_survives_reload(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.set_target_presence("absent")

    widget.filename = None
    assert widget.load_file(path)

    assert widget._target_presence() == "absent"
    assert widget.canvas_adjustment.target_presence_buttons[
        "absent"
    ].isChecked()


def test_confirmed_survives_plain_save_with_shapes(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.set_target_presence("confirmed")
    widget.add_label(
        _rectangle("person", 10, 30), update_last_label=True
    )

    assert widget.save_labels(widget.get_label_file())

    data = read_label(widget.get_label_file())
    assert data["target_presence"] == "confirmed"
    assert len(data["shapes"]) == 1

    widget.filename = None
    assert widget.load_file(path)
    assert widget._target_presence() == "confirmed"


def test_legacy_json_without_field_loads_unconfirmed_without_rewrite(
    window, tmp_path
):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    label_path = str(tmp_path / "image.json")
    legacy = {
        "version": "4.0.0",
        "flags": {},
        "shapes": [],
        "imagePath": "image.png",
        "imageData": None,
        "imageHeight": 64,
        "imageWidth": 64,
    }
    with open(label_path, "w", encoding="utf-8") as stream:
        json.dump(legacy, stream)

    assert widget.load_file(path)

    assert widget._target_presence() == "unconfirmed"
    # Opening a file must not decide the human's answer for them.
    assert read_label(label_path) == legacy


def test_failed_save_keeps_selection_and_reports_error(
    window, tmp_path, monkeypatch
):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    errors = []
    widget.error_message = lambda *args: errors.append(args)

    def fail_save(*args, **kwargs):
        raise LabelFileError("simulated disk failure")

    monkeypatch.setattr(LabelFile, "save", fail_save)

    widget.set_target_presence("confirmed")

    # The human's answer stays on screen; it is not silently downgraded.
    assert widget._target_presence() == "confirmed"
    assert widget.canvas_adjustment.target_presence_buttons[
        "confirmed"
    ].isChecked()
    assert len(errors) == 1
    assert "Error saving label data" in errors[0][0]
    # Nothing was written, so no label file exists to disagree with.
    assert not os.path.exists(widget.get_label_file())


def _rectangle(label, x1, x2):
    from PyQt6 import QtGui

    from anylabeling.views.labeling.shape import Shape

    shape = Shape(label=label, shape_type="rectangle")
    shape.points = [
        QtCore.QPointF(x1, 10),
        QtCore.QPointF(x2, 10),
        QtCore.QPointF(x2, 40),
        QtCore.QPointF(x1, 40),
    ]
    shape.close()
    return shape


DRAWING_ACTION_NAMES = (
    "create_mode",
    "create_brush_polygon_mode",
    "create_magic_wand_mode",
    "create_rectangle_mode",
    "create_cuboid_mode",
    "create_rotation_mode",
    "create_quadrilateral_mode",
    "create_circle_mode",
    "create_line_mode",
    "create_point_mode",
    "create_line_strip_mode",
)

DIGIT_ACTION_NAMES = tuple(f"digit_shortcut_{i}" for i in range(10))


@pytest.mark.parametrize("status", ["unconfirmed", "absent", "confirmed"])
def test_every_target_state_allows_creation_entries(window, tmp_path, status):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.set_target_presence(status)

    for name in DRAWING_ACTION_NAMES + DIGIT_ACTION_NAMES:
        assert getattr(widget.actions, name).isEnabled(), name
    assert widget.canvas.editing()
    assert widget.actions.toggle_annotation_checked.isEnabled()


@pytest.mark.parametrize("status", ["unconfirmed", "absent", "confirmed"])
def test_every_target_state_allows_drawing(window, tmp_path, status):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.set_target_presence(status)

    widget.toggle_draw_mode(edit=False, create_mode="rectangle")

    assert widget.canvas.drawing()
    assert widget.canvas.create_mode == "rectangle"


def test_target_state_change_does_not_cancel_drawing(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.toggle_draw_mode(edit=False, create_mode="rectangle")
    assert widget.canvas.drawing()

    widget.set_target_presence("absent")
    assert widget.canvas.drawing()
    widget.set_target_presence("confirmed")
    assert widget.canvas.drawing()


@pytest.mark.parametrize(
    "enter",
    [
        lambda widget: widget.create_digit_mode(0),
        lambda widget: widget.toggle_brush_polygon_mode(),
        lambda widget: widget.toggle_magic_wand_mode(),
    ],
    ids=["digit", "brush", "magic_wand"],
)
def test_unconfirmed_allows_special_drawing_entries(window, tmp_path, enter):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.drawing_digit_shortcuts = {
        0: {"label": "object", "mode": "rectangle"}
    }

    enter(widget)

    assert widget.canvas.drawing()


def test_switching_images_never_inherits_drawing_state(window, tmp_path):
    widget = window.labeling_widget.view
    first = str(tmp_path / "first.png")
    second = str(tmp_path / "second.png")
    Image.new("RGB", (64, 64)).save(first)
    Image.new("RGB", (64, 64)).save(second)
    assert widget.load_file(first)
    widget.set_target_presence("confirmed")
    widget.toggle_draw_mode(edit=False, create_mode="rectangle")
    assert widget.canvas.drawing()

    assert widget.save_labels(widget.get_label_file())
    widget.set_target_presence("confirmed")
    assert widget.load_file(second)

    assert widget.canvas.editing()
    assert widget.canvas.current is None


def test_unconfirmed_allows_auto_labeling_entries(window, tmp_path, monkeypatch):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    auto = widget.auto_labeling_widget
    predict = Mock()
    marks = Mock()
    monkeypatch.setattr(
        auto.model_manager, "predict_shapes_threading", predict
    )
    monkeypatch.setattr(auto.model_manager, "set_auto_labeling_marks", marks)
    auto.edit_text = Mock(text=Mock(return_value="person"))
    auto._amg_warning_confirmed = True

    auto.set_auto_labeling_mode(
        AutoLabelingMode.ADD, AutoLabelingMode.POINT
    )
    auto.run_prediction()
    auto.run_vl_prediction()
    auto.on_segment_everything_clicked()

    assert predict.call_count == 3
    assert marks.call_count == 2
    assert auto.auto_labeling_mode.edit_mode == AutoLabelingMode.ADD
    assert auto.auto_labeling_mode.shape_type == AutoLabelingMode.POINT


@pytest.mark.parametrize("status", ["unconfirmed", "absent", "confirmed"])
def test_target_state_does_not_gate_auto_labeling_prediction(
    window, tmp_path, monkeypatch, status
):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.set_target_presence(status)
    auto = widget.auto_labeling_widget
    predict = Mock()
    monkeypatch.setattr(
        auto.model_manager, "predict_shapes_threading", predict
    )

    auto.run_prediction()

    assert predict.call_count == 1


def test_segment_everything_without_image_is_a_noop(window):
    widget = window.labeling_widget.view
    auto = widget.auto_labeling_widget
    auto.model_manager.set_auto_labeling_marks = Mock()

    auto.on_segment_everything_clicked()

    auto.model_manager.set_auto_labeling_marks.assert_not_called()


def test_saving_keeps_unconfirmed_creation_entries_enabled(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)

    widget.set_annotation_checked(True)
    assert widget._target_presence() == "unconfirmed"
    assert widget.actions.create_rectangle_mode.isEnabled()
    assert widget.actions.digit_shortcut_0.isEnabled()

    widget._save_file(widget.get_label_file())

    assert widget.actions.create_rectangle_mode.isEnabled()


def test_absent_can_draw_after_saving_state(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)

    widget.set_target_presence("absent")
    widget._save_file(widget.get_label_file())

    assert widget.actions.create_rectangle_mode.isEnabled()


def _legacy_with_one_shape(image_path):
    label_path = os.path.splitext(image_path)[0] + ".json"
    with open(label_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "version": "4.0.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "person",
                        "points": [[5, 5], [30, 5], [30, 30], [5, 30]],
                        "group_id": None,
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": os.path.basename(image_path),
                "imageHeight": 64,
                "imageWidth": 64,
            },
            stream,
        )
    return label_path


def test_unconfirmed_allows_duplicate_and_paste(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    _legacy_with_one_shape(path)
    assert widget.load_file(path)
    assert len(widget.canvas.shapes) == 1
    widget.canvas.select_shapes([widget.canvas.shapes[0]])
    widget.shape_selection_changed([widget.canvas.shapes[0]])

    assert widget.actions.duplicate.isEnabled()
    widget.duplicate_selected_shape()
    assert len(widget.canvas.shapes) == 2

    widget._copied_shapes = [widget.canvas.shapes[0].copy()]
    widget.toggle_system_clipboard(False)
    assert widget.actions.paste.isEnabled()
    widget.paste_selected_shape()
    assert len(widget.canvas.shapes) == 3
    assert widget.actions.delete.isEnabled()


def test_duplicate_and_paste_keep_their_normal_preconditions(window, tmp_path):
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    _legacy_with_one_shape(path)
    assert widget.load_file(path)

    assert not widget.actions.duplicate.isEnabled()
    widget.duplicate_selected_shape()
    assert len(widget.canvas.shapes) == 1

    widget._copied_shapes = []
    widget.toggle_system_clipboard(False)
    assert not widget.actions.paste.isEnabled()
    widget.paste_selected_shape()
    assert len(widget.canvas.shapes) == 1


def test_returning_to_edit_keeps_duplicate_and_paste_preconditions(
    window, tmp_path
):
    """Re-entering edit mode must not enable actions that need a selection."""
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)
    widget.set_target_presence("confirmed")
    assert not widget.canvas.selected_shapes

    widget.toggle_draw_mode(edit=False, create_mode="rectangle")
    widget.toggle_draw_mode(edit=True)

    assert widget.actions.create_rectangle_mode.isEnabled()
    assert not widget.actions.duplicate.isEnabled()


def test_unconfirmed_keeps_navigation_and_editing_available(window, tmp_path):
    """Target metadata does not lock drawing, navigation or editing."""
    widget = window.labeling_widget.view
    path = str(tmp_path / "image.png")
    Image.new("RGB", (64, 64)).save(path)
    assert widget.load_file(path)

    for _ in range(3):
        widget.set_edit_mode()
        assert widget.canvas.editing()

    widget.set_target_presence("confirmed")
    widget.toggle_draw_mode(edit=False, create_mode="point")
    assert widget.canvas.drawing()

    widget.set_edit_mode()
    assert widget.canvas.editing()
    assert widget.actions.create_point_mode.isEnabled()

    widget.filename = None
    assert widget.load_file(path)
    assert widget.actions.create_point_mode.isEnabled()
