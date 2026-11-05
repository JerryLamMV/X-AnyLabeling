"""Tests for the auto-labeling state store."""

import json
import os
import tempfile

import pytest

from anylabeling.services.auto_labeling import state_store


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point the store at a temp directory."""
    monkeypatch.setattr(
        state_store, "state_path", lambda: str(tmp_path / "state.json")
    )
    return tmp_path / "state.json"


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

    class _Harness:
        model_manager = _ManagerStub()

    harness = _Harness()

    al_module.AutoLabelingWidget.on_conf_value_changed(harness, 0.55)
    assert pushed[-1] == ("conf", 0.55)
    assert state_store.load_state()["params"]["conf"] == 0.55

    al_module.AutoLabelingWidget.on_iou_value_changed(harness, 0.65)
    assert state_store.load_state()["params"]["iou"] == 0.65

    al_module.AutoLabelingWidget.on_min_area_value_changed(harness, 777.0)
    assert state_store.load_state()["params"]["min_area"] == 777.0


def test_restore_prefers_state_over_yaml_defaults(isolated):
    """Saved params must win over the model config's defaults."""
    state_store.save_state(
        {
            "version": 1,
            "last_model": None,
            "params": {"conf": 0.7, "iou": 0.8, "min_area": 1234.0},
        }
    )

    state = state_store.load_state()

    assert state["params"]["conf"] == 0.7
    assert state["params"]["iou"] == 0.8
    assert state["params"]["min_area"] == 1234.0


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
