"""Tests for the auto-labeling state store."""

import json

import pytest

from anylabeling.services.auto_labeling import state_store


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point the store at a temp directory."""
    monkeypatch.setattr(
        state_store, "state_path", lambda: str(tmp_path / "state.json")
    )
    return tmp_path / "state.json"


def _bind_slots(cls):
    """Attach the real slot implementations to a plain harness class."""
    from anylabeling.views.labeling.widgets.auto_labeling import (
        auto_labeling as al_module,
    )

    for name in (
        "on_conf_value_changed",
        "on_iou_value_changed",
        "on_min_area_value_changed",
        "_persist_params_debounced",
        "_flush_pending_params",
    ):
        setattr(cls, name, getattr(al_module.AutoLabelingWidget, name))
    return cls


def test_defaults_when_file_missing(isolated):
    state = state_store.load_state()

    assert state["params"] == state_store.DEFAULT_PARAMS
    assert state["last_model"] is None


def test_corrupt_json_falls_back_to_defaults(isolated):
    isolated.write_text("{not valid json", encoding="utf-8")

    state = state_store.load_state()

    assert state["params"] == state_store.DEFAULT_PARAMS
    assert state["last_model"] is None


def test_roundtrip_save_and_load(isolated):
    state = {
        "version": 1,
        "last_model": {"provider": "Custom", "name": "_custom_demo"},
        "params": {"conf": 0.5, "iou": 0.6, "min_area": 800.0},
    }

    assert state_store.save_state(state) is True
    assert state_store.load_state() == state


def test_non_numeric_param_falls_back_to_default(isolated):
    isolated.write_text(
        json.dumps({"params": {"conf": "abc", "iou": 0.6}}),
        encoding="utf-8",
    )

    state = state_store.load_state()

    assert state["params"]["conf"] == state_store.DEFAULT_PARAMS["conf"]
    assert state["params"]["iou"] == 0.6
    assert state["params"]["min_area"] == state_store.DEFAULT_PARAMS["min_area"]


def test_update_params_only_touches_given_keys(isolated):
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.5, "iou": 0.6, "min_area": 900.0},
        }
    )

    assert state_store.update_params(conf=0.2) is True

    state = state_store.load_state()
    assert state["params"]["conf"] == 0.2
    assert state["params"]["iou"] == 0.6
    assert state["params"]["min_area"] == 900.0


def test_update_last_model_preserves_params(isolated):
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.5, "iou": 0.6, "min_area": 900.0},
        }
    )

    assert state_store.update_last_model("Custom", "_custom_demo") is True

    state = state_store.load_state()
    assert state["last_model"] == {
        "provider": "Custom",
        "name": "_custom_demo",
    }
    assert state["params"]["conf"] == 0.5


def test_save_is_atomic_no_partial_file(isolated, monkeypatch):
    """A failure mid-write must leave no partial state file behind."""
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.5, "iou": 0.6, "min_area": 0.0},
        }
    )

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", boom)

    assert state_store.save_state({"version": 1, "params": {}}) is False
    # The previous good state is still readable.
    assert state_store.load_state()["params"]["conf"] == 0.5


def test_unwritable_directory_returns_false(tmp_path, monkeypatch):
    """A read-only target must not raise."""
    target = tmp_path / "missing" / "state.json"
    monkeypatch.setattr(state_store, "state_path", lambda: str(target))

    def deny(*args, **kwargs):
        raise OSError("denied")

    monkeypatch.setattr(state_store.os, "makedirs", deny)

    assert state_store.save_state({"version": 1}) is False


def test_slot_persists_changed_param(isolated, monkeypatch):
    """Changing a spin box must persist that parameter."""
    from anylabeling.views.labeling.widgets.auto_labeling import (
        auto_labeling as al_module,
    )

    pushed = []

    class _ManagerStub:
        def set_auto_labeling_conf(self, value):
            pushed.append(("conf", value))

        def set_auto_labeling_iou(self, value):
            pushed.append(("iou", value))

        def set_auto_labeling_min_area(self, value):
            pushed.append(("min_area", value))

    @_bind_slots
    class _Harness:
        model_manager = _ManagerStub()

    harness = _Harness()
    harness._pending_param_update = {}

    al_module.AutoLabelingWidget.on_conf_value_changed(harness, 0.55)
    assert pushed[-1] == ("conf", 0.55)

    al_module.AutoLabelingWidget.on_iou_value_changed(harness, 0.65)
    al_module.AutoLabelingWidget.on_min_area_value_changed(harness, 777.0)

    # Writes are debounced; flush the pending update synchronously.
    al_module.AutoLabelingWidget._flush_pending_params(harness)

    params = state_store.load_state()["params"]
    assert params["conf"] == 0.55
    assert params["iou"] == 0.65
    assert params["min_area"] == 777.0


def test_on_new_model_loaded_prefers_saved_values(isolated):
    """A model load must keep the user's saved params, not the yaml ones.

    Regression test: writing the yaml defaults through setValue used to
    emit valueChanged, which persisted them over the user's state, so the
    panel and the file both ended up with the model's defaults.
    """
    from PyQt6.QtWidgets import QApplication

    from anylabeling.views.labeling.widgets.auto_labeling import (
        auto_labeling as al_module,
    )

    app = QApplication.instance() or QApplication([])
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.70, "iou": 0.80, "min_area": 1234.0},
        }
    )

    written = []

    class _Spin:
        """Spin box double that records setValue and mimics valueChanged."""

        def __init__(self, on_change):
            self.value = 0.0
            self._on_change = on_change
            self._blocked = False

        def blockSignals(self, flag):
            self._blocked = flag

        def setValue(self, value):
            self.value = value
            if not self._blocked:
                self._on_change(value)

    class _ManagerStub:
        loaded_model_config = {
            "type": "yolo11",
            "conf_threshold": 0.50,
            "iou_threshold": 0.55,
            "min_area": 0,
        }
        model = object()

        def set_auto_labeling_conf(self, value):
            written.append(("conf", value))

        def set_auto_labeling_iou(self, value):
            written.append(("iou", value))

        def set_auto_labeling_min_area(self, value):
            written.append(("min_area", value))

    class _Button:
        def setEnabled(self, flag):
            pass

    @_bind_slots
    class _Harness:
        # The slots the spin boxes call back into, mirroring the real
        # widget's signal wiring.

        def __init__(self):
            self.model_manager = _ManagerStub()
            self.model_selection_button = _Button()
            self.initial_preserve_annotations_state = False
            self.edit_conf = _Spin(self.on_conf_value_changed)
            self.edit_iou = _Spin(self.on_iou_value_changed)
            self.edit_min_area = _Spin(self.on_min_area_value_changed)

        def tr(self, text):
            return text

        def on_reset_tracker(self):
            pass

        def on_preserve_existing_annotations_state_changed(self, state):
            pass

    harness = _Harness()
    al_module.AutoLabelingWidget.on_new_model_loaded(
        harness, {"type": "yolo11"}
    )

    assert harness.edit_conf.value == 0.70
    assert harness.edit_iou.value == 0.80
    assert harness.edit_min_area.value == 1234.0
    # The saved values survive on disk too.
    assert state_store.load_state()["params"] == {
        "conf": 0.70,
        "iou": 0.80,
        "min_area": 1234.0,
    }


def test_last_model_with_missing_name_is_dropped(isolated):
    isolated.write_text(
        json.dumps({"last_model": {"provider": "Custom"}}), encoding="utf-8"
    )

    assert state_store.load_state()["last_model"] is None


def test_restore_applies_saved_values_to_widgets(isolated):
    """_restore_last_session must push saved params into the spin boxes."""
    from PyQt6.QtWidgets import QApplication

    from anylabeling.views.labeling.widgets.auto_labeling import (
        auto_labeling as al_module,
    )

    app = QApplication.instance() or QApplication([])
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.42, "iou": 0.33, "min_area": 640.0},
        }
    )

    class _Spin:
        def __init__(self):
            self.value = None
            self.blocked = []

        def blockSignals(self, flag):
            self.blocked.append(flag)

        def setValue(self, value):
            self.value = value

    class _Harness:
        def __init__(self):
            self.edit_conf = _Spin()
            self.edit_iou = _Spin()
            self.edit_min_area = _Spin()
            self.model_info = {}

        def tr(self, text):
            return text

    harness = _Harness()
    al_module.AutoLabelingWidget._restore_last_session(harness)

    assert harness.edit_conf.value == 0.42
    assert harness.edit_iou.value == 0.33
    assert harness.edit_min_area.value == 640.0
    # Signals are blocked so restoring does not write back and loop.
    assert harness.edit_conf.blocked == [True, False]


def test_restore_warns_when_model_is_gone(isolated, monkeypatch):
    """A vanished model must surface a dialog, not fail silently."""
    from anylabeling.views.labeling.widgets.auto_labeling import (
        auto_labeling as al_module,
    )

    state_store.update_last_model("Custom", "_custom_deleted_model")
    seen = []

    monkeypatch.setattr(
        al_module.QMessageBox,
        "warning",
        lambda *args, **kwargs: seen.append(args),
    )

    class _Spin:
        def blockSignals(self, flag):
            pass

        def setValue(self, value):
            pass

    class _Harness:
        def __init__(self):
            self.edit_conf = _Spin()
            self.edit_iou = _Spin()
            self.edit_min_area = _Spin()
            self.model_info = {}   # the saved model is not registered

        def tr(self, text):
            return text

    al_module.AutoLabelingWidget._restore_last_session(_Harness())

    assert seen, "expected a warning dialog for the missing model"
    assert "_custom_deleted_model" in str(seen[0])


def test_huge_integer_does_not_escape_as_overflow(isolated):
    """JSON integers are unbounded; OverflowError is not a ValueError."""
    isolated.write_text(
        '{"params": {"conf": ' + "9" * 400 + "}}", encoding="utf-8"
    )

    state = state_store.load_state()

    assert state["params"]["conf"] == state_store.DEFAULT_PARAMS["conf"]


def test_non_finite_values_fall_back_to_defaults(isolated):
    """NaN and Infinity would be clamped by the spin box, not shown as-is."""
    isolated.write_text(
        '{"params": {"conf": NaN, "iou": Infinity, "min_area": -Infinity}}',
        encoding="utf-8",
    )

    params = state_store.load_state()["params"]

    assert params["conf"] == state_store.DEFAULT_PARAMS["conf"]
    assert params["iou"] == state_store.DEFAULT_PARAMS["iou"]
    assert params["min_area"] == state_store.DEFAULT_PARAMS["min_area"]


def test_update_params_rejects_overflow_without_raising(isolated):
    state_store.update_params(conf=0.5)

    assert state_store.update_params(conf=10**400, iou=0.7) is True

    params = state_store.load_state()["params"]
    assert params["conf"] == 0.5   # unchanged
    assert params["iou"] == 0.7
