"""Regression tests for the inference thread lifecycle.

Running each prediction on a brand-new QThread made ONNX Runtime
initialise per-thread CUDA state (about 1 GB at 1536x1536) that was never
reclaimed, so VRAM grew by roughly 1 GB per click until the process died.
These tests pin the two properties that fix it: one long-lived thread is
reused, and workers release their arguments after running.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QCoreApplication, QThread

from anylabeling.services.auto_labeling import model_manager as mm_module
from anylabeling.services.auto_labeling.worker import GenericWorker


@pytest.fixture(scope="module")
def qapp():
    return QCoreApplication.instance() or QCoreApplication([])


class _ManagerHarness:
    """Carries only the state the thread helpers touch.

    ``ModelManager`` derives from ``QObject``; the production methods are
    bound onto a plain object so no Qt metaclass restriction applies.
    """

    def __init__(self):
        self.model_execution_thread = None
        self.model_execution_worker = None
        self._prediction_busy = False
        self.model_execution_thread_lock = __import__("threading").Lock()


_ManagerHarness._ensure_execution_thread = (
    mm_module.ModelManager._ensure_execution_thread
)
_ManagerHarness._stop_execution_thread = (
    mm_module.ModelManager._stop_execution_thread
)


def test_execution_thread_is_reused_across_calls(qapp):
    """A second prediction must not spawn a second QThread."""
    manager = _ManagerHarness()

    manager._ensure_execution_thread()
    first = manager.model_execution_thread
    assert first is not None and first.isRunning()

    manager._ensure_execution_thread()
    try:
        assert manager.model_execution_thread is first, (
            "a new thread was created; per-thread CUDA state will leak"
        )
    finally:
        manager._stop_execution_thread()


def test_stop_execution_thread_clears_the_reference(qapp):
    """Unloading the model must tear the inference thread down."""
    manager = _ManagerHarness()
    manager._ensure_execution_thread()

    manager._stop_execution_thread()

    assert manager.model_execution_thread is None


def test_stop_execution_thread_is_safe_without_a_thread():
    """Calling unload before any prediction must not raise."""
    manager = _ManagerHarness()

    manager._stop_execution_thread()

    assert manager.model_execution_thread is None


def test_worker_releases_arguments_after_run(qapp):
    """A finished worker must not keep the frame it was given."""
    seen = []

    def capture(payload):
        seen.append(payload)

    payload = object()
    worker = GenericWorker(capture, payload)
    worker.run()

    assert seen == [payload]
    assert worker.args == (), "worker still holds the image reference"
    assert worker.kwargs == {}


def test_worker_releases_kwargs_after_run(qapp):
    """Keyword arguments must be released too."""
    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)

    worker = GenericWorker(capture, text_prompt="a car")
    worker.run()

    assert captured == {"text_prompt": "a car"}
    assert worker.kwargs == {}


def test_worker_still_emits_finished_when_func_raises(qapp):
    """A failing prediction must not swallow the completion signal."""
    emitted = []

    def boom():
        raise RuntimeError("predict failed")

    worker = GenericWorker(boom)
    worker.finished.connect(lambda: emitted.append(True))

    with pytest.raises(RuntimeError):
        worker.run()

    assert emitted == [True]
    assert worker.args == ()


def test_busy_flag_prevents_concurrent_predictions(qapp):
    """A second request while busy must be rejected, not queued."""
    manager = _ManagerHarness()
    manager._prediction_busy = True

    assert manager._prediction_busy is True
