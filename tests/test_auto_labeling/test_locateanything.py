"""Tests for the LocateAnything grounding workflow in the AI panel."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets, uic

from anylabeling.views.labeling.widgets.auto_labeling.auto_labeling import (
    AutoLabelingWidget,
)

UI_PATH = (
    Path(__file__).resolve().parents[2]
    / "anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.ui"
)

GROUNDING_TASK = {
    "id": "grounding",
    "name": "Grounding",
    "active_widgets": {
        "edit_text": {"placeholder": "Enter a phrase"},
        "button_send": {},
        "toggle_preserve_existing_annotations": {},
    },
}

OTHER_TASKS = [
    {
        "id": "detection",
        "name": "Detection",
        "active_widgets": {"edit_text": {}, "button_send": {}},
    },
    GROUNDING_TASK,
    {
        "id": "pointing",
        "name": "Pointing",
        "active_widgets": {"edit_text": {}, "button_send": {}},
    },
    {
        "id": "text_detection",
        "name": "Text detection",
        "active_widgets": {"button_run": {}},
    },
]


_APP = None


def _app():
    """Keep one QApplication alive for the module's lifetime."""
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def _make_widget(current_model_id="locateanything", prompt=""):
    app = _app()
    widget = AutoLabelingWidget.__new__(AutoLabelingWidget)
    QtWidgets.QWidget.__init__(widget)
    uic.loadUi(str(UI_PATH), widget)

    manager = Mock()
    manager.get_remote_server_current_model_id.return_value = current_model_id
    widget.model_manager = manager
    widget.initial_preserve_annotations_state = False
    widget._locateanything_ui_active = False
    widget.edit_text.setText(prompt)
    widget.edit_text.setPlaceholderText("Enter text prompt")
    widget.parent = SimpleNamespace(
        filename="image.jpg",
        image=object(),
        new_shapes_from_auto_labeling=Mock(),
    )
    widget.model_status_label.setText("")
    # __init__ normally makes this checkable (auto_labeling.py:400); the
    # harness loads the .ui only, so mirror that one property here.
    widget.toggle_preserve_existing_annotations.setCheckable(True)
    app.processEvents()
    return widget


def test_grounding_is_the_only_task_for_locateanything():
    widget = _make_widget()

    AutoLabelingWidget.update_task_mode_ui(widget, list(OTHER_TASKS))

    assert widget.remote_task_select_combobox.isHidden()
    assert widget.model_manager.set_task.call_args.args == ("grounding",)
    assert not widget.edit_text.isHidden()
    assert not widget.button_send.isHidden()


def test_other_remote_models_keep_their_task_selection():
    widget = _make_widget(current_model_id="yolo")

    AutoLabelingWidget.update_task_mode_ui(widget, list(OTHER_TASKS))

    assert not widget.remote_task_select_combobox.isHidden()
    assert widget.remote_task_select_combobox.count() == 4
    assert widget.model_manager.set_task.call_args.args == ("detection",)


def test_locateanything_forces_preserve_mode_and_hides_the_toggle():
    widget = _make_widget()
    widget.toggle_preserve_existing_annotations.setChecked(False)

    AutoLabelingWidget.update_task_mode_ui(widget, list(OTHER_TASKS))

    assert widget.toggle_preserve_existing_annotations.isChecked()
    assert widget.toggle_preserve_existing_annotations.isHidden()
    widget.model_manager.set_auto_labeling_preserve_existing_annotations_state.assert_called_with(
        True
    )


@pytest.mark.parametrize("prompt", ["", "   ", " \n\t "])
def test_blank_grounding_prompt_does_not_predict(prompt):
    widget = _make_widget(prompt=prompt)

    AutoLabelingWidget.run_vl_prediction(widget)

    assert not widget.model_manager.predict_shapes_threading.called
    assert widget.model_status_label.text() == "Please enter a target description."


def test_grounding_prompt_is_forwarded_stripped():
    widget = _make_widget(prompt="  aircraft with red tail  ")

    AutoLabelingWidget.run_vl_prediction(widget)

    widget.model_manager.predict_shapes_threading.assert_called_once_with(
        widget.parent.image,
        "image.jpg",
        text_prompt="aircraft with red tail",
    )


def test_no_open_image_does_not_predict():
    widget = _make_widget(prompt="aircraft")
    widget.parent = SimpleNamespace(filename=None, image=None)

    AutoLabelingWidget.run_vl_prediction(widget)

    assert not widget.model_manager.predict_shapes_threading.called


def test_completion_status_reports_added_count():
    widget = _make_widget()
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    result = AutoLabelingResult([Mock(), Mock()], replace=False)

    AutoLabelingWidget.on_locateanything_result(widget, result)

    assert widget.model_status_label.text() == "Added 2 annotation(s)."


def test_completion_status_reports_no_match():
    widget = _make_widget()
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    AutoLabelingWidget.on_locateanything_result(
        widget, AutoLabelingResult([], replace=False)
    )

    assert widget.model_status_label.text() == "No matching objects found."


def test_completion_status_ignores_other_models():
    widget = _make_widget(current_model_id="yolo")
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    AutoLabelingWidget.on_locateanything_result(
        widget, AutoLabelingResult([Mock()], replace=False)
    )

    assert widget.model_status_label.text() == ""


def test_stale_result_is_not_reported_after_switching_models():
    """A run interrupted by a model switch must not report an old count."""
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    widget = _make_widget()
    old = AutoLabelingResult([Mock()], replace=False)
    AutoLabelingWidget._remember_locateanything_result(widget, old)

    # User switches to another remote model: completion must not fire, and
    # the remembered result must not survive the switch.
    widget.model_manager.get_remote_server_current_model_id.return_value = "yolo11n"
    AutoLabelingWidget._report_locateanything_completion(widget)

    assert getattr(widget, "_last_locateanything_result", None) is None


def test_failed_run_does_not_report_previous_count():
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    widget = _make_widget()
    AutoLabelingWidget._remember_locateanything_result(
        widget, AutoLabelingResult([Mock(), Mock()], replace=False)
    )
    AutoLabelingWidget._report_locateanything_completion(widget)
    assert widget.model_status_label.text() == "Added 2 annotation(s)."

    # Next run fails before producing a result: no new status, no stale count.
    widget.model_status_label.setText("Inferencing AI model. Please wait...")
    AutoLabelingWidget._report_locateanything_completion(widget)

    assert widget.model_status_label.text() == "Inferencing AI model. Please wait..."


def test_preserve_toggle_is_restored_when_switching_away():
    """Locking the toggle for LocateAnything must not leak into other models."""
    widget = _make_widget()
    widget.toggle_preserve_existing_annotations.blockSignals(False)

    AutoLabelingWidget.update_task_mode_ui(widget, list(OTHER_TASKS))
    assert widget.toggle_preserve_existing_annotations.isChecked()

    # Switch to a different remote model: the toggle must be visible again
    # and back to the user's own (unchecked = replace) preference.
    widget.model_manager.get_remote_server_current_model_id.return_value = "yolo11n"
    widget.model_manager.set_auto_labeling_preserve_existing_annotations_state.reset_mock()
    AutoLabelingWidget.update_task_mode_ui(widget, list(OTHER_TASKS))

    assert not widget.toggle_preserve_existing_annotations.isHidden()
    assert not widget.toggle_preserve_existing_annotations.isChecked()
    widget.model_manager.set_auto_labeling_preserve_existing_annotations_state.assert_called_with(
        False
    )


def test_missing_grounding_task_does_not_lock_the_ui():
    """A server without a grounding task must not hide the prompt widgets."""
    widget = _make_widget()
    tasks_without_grounding = [
        t for t in OTHER_TASKS if t["id"] != "grounding"
    ]

    AutoLabelingWidget.update_task_mode_ui(widget, tasks_without_grounding)

    assert not widget.remote_task_select_combobox.isHidden()
    assert widget.model_status_label.text() == (
        "Grounding task not advertised by the server."
    )
    assert not widget.edit_text.isHidden()


def test_failed_result_does_not_claim_no_match():
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    widget = _make_widget()
    widget.model_status_label.setText("Remote server error: refused")

    failed = AutoLabelingResult([], replace=False)
    failed.failed = True
    AutoLabelingWidget.on_locateanything_result(widget, failed)

    assert widget.model_status_label.text() == "Remote server error: refused"


def test_result_for_another_image_is_not_counted():
    from anylabeling.services.auto_labeling.types import AutoLabelingResult

    widget = _make_widget()
    widget.parent.filename = "current.jpg"
    other = AutoLabelingResult([Mock(), Mock()], replace=False)
    other.image_path = "other.jpg"

    AutoLabelingWidget._remember_locateanything_result(widget, other)
    AutoLabelingWidget._report_locateanything_completion(widget)

    assert widget.model_status_label.text() == ""
