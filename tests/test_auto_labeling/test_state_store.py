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
