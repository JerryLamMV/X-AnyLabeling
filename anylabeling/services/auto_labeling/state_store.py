"""Persistence for the auto-labeling panel's user settings.

The file holds the last selected model and the conf / iou / min_area
values. Every entry point swallows its errors: a broken or unreadable
state file must never stop the application from starting.
"""

import json
import math
import os

from anylabeling.views.labeling.logger import logger

DEFAULT_PARAMS = {"conf": 0.25, "iou": 0.45, "min_area": 0.0}
_VERSION = 1

# JSON integers are unbounded, so a hand-edited file can hold a value
# too large for a float. OverflowError is not a ValueError subclass.
_COERCION_ERRORS = (TypeError, ValueError, OverflowError)


def _as_finite_float(value):
    """Return ``value`` as a finite float, or raise."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"not finite: {value!r}")
    return number


def state_path() -> str:
    """Return the path of the auto-labeling state file."""
    from anylabeling.config import get_work_directory

    return os.path.join(
        get_work_directory(),
        "xanylabeling_data",
        "auto_labeling_state.json",
    )


def _coerce_params(raw) -> dict:
    """Return a complete params dict, replacing unusable values."""
    params = dict(DEFAULT_PARAMS)
    if not isinstance(raw, dict):
        return params
    for key in DEFAULT_PARAMS:
        if key not in raw:
            continue
        try:
            params[key] = _as_finite_float(raw[key])
        except _COERCION_ERRORS:
            logger.warning(
                "Ignoring invalid auto-labeling state value "
                f"{key}={raw[key]!r}"
            )
    return params


def _coerce_last_model(raw):
    """Return a validated ``{"provider", "name"}`` dict, or None."""
    if not isinstance(raw, dict):
        return None
    provider = raw.get("provider")
    name = raw.get("name")
    if isinstance(provider, str) and isinstance(name, str) and name:
        return {"provider": provider, "name": name}
    return None


def load_state() -> dict:
    """Read the state file, falling back to defaults on any problem."""
    defaults = {
        "version": _VERSION,
        "last_model": None,
        "params": dict(DEFAULT_PARAMS),
    }
    try:
        with open(state_path(), "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        return defaults
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Could not read auto-labeling state: {exc}")
        return defaults

    if not isinstance(raw, dict):
        return defaults

    version = raw.get("version")
    return {
        "version": version if isinstance(version, int) else _VERSION,
        "last_model": _coerce_last_model(raw.get("last_model")),
        "params": _coerce_params(raw.get("params")),
    }


def save_state(state: dict) -> bool:
    """Write the state atomically. Returns False on failure.

    A partial write would leave the next startup with a truncated file,
    so the payload goes to a sibling ``.tmp`` first and is moved into
    place with ``os.replace``.
    """
    path = state_path()
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Could not save auto-labeling state: {exc}")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def update_params(**kwargs) -> bool:
    """Persist the given param keys, keeping the rest untouched."""
    state = load_state()
    for key, value in kwargs.items():
        if key not in state["params"]:
            continue
        try:
            state["params"][key] = _as_finite_float(value)
        except _COERCION_ERRORS:
            logger.warning(f"Ignoring invalid {key}={value!r}")
    return save_state(state)


def update_last_model(provider: str, name: str) -> bool:
    """Record which model was last loaded."""
    state = load_state()
    state["last_model"] = {"provider": provider, "name": name}
    return save_state(state)
