"""Tests for GPU provider selection and silent CPU fallback detection.

The CUDA execution provider can be reported as *available* by
``onnxruntime.get_available_providers()`` while still failing to load at
runtime (e.g. a missing ``cublasLt64_13.dll``).  These tests pin down the
behaviour that such a failure must never silently degrade to CPU without
a warning reaching the user.
"""

import sys
import types

import pytest

from anylabeling.services.auto_labeling.engines import build_onnx_engine
from anylabeling.views.common import device_manager as dm_module


class _RecordingLogger:
    """Minimal logger double capturing emitted records."""

    def __init__(self):
        self.records = []

    def _log(self, level, msg, *args, **kwargs):
        self.records.append((level, msg % args if args else msg))

    def debug(self, msg, *args, **kwargs):
        self._log("debug", msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        self._log("info", msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        self._log("warning", msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        self._log("error", msg, *args, **kwargs)

    def messages(self, level=None):
        return [
            msg
            for lvl, msg in self.records
            if level is None or lvl == level
        ]


class _FakeSession:
    """Fake ORT session that only really supports the CPU provider."""

    def __init__(self, model_path, providers=None, sess_options=None):
        self.requested_providers = list(providers or [])
        # Simulate CUDA EP failing to initialise: only CPU ends up active.
        self._active = ["CPUExecutionProvider"]
        if self.requested_providers:
            available = [p for p in self.requested_providers if p == "CPUExecutionProvider"]
            self._active = available or ["CPUExecutionProvider"]

    def get_providers(self):
        return list(self._active)


class _FakeOrt(types.ModuleType):
    def __init__(self, available, session_cls=_FakeSession):
        super().__init__("onnxruntime")
        self._available = list(available)
        self.InferenceSession = session_cls
        self.SessionOptions = _make_session_options()

    def get_available_providers(self):
        return list(self._available)


def _make_session_options():
    class _SessionOptions:
        def __init__(self):
            self.log_severity_level = 3
            self.inter_op_num_threads = 0
            self.intra_op_num_threads = 0

    return _SessionOptions


@pytest.fixture
def fake_ort(monkeypatch):
    """Install a fake onnxruntime reporting CUDA availability."""

    def _install(available, session_cls=_FakeSession):
        module = _FakeOrt(available, session_cls)
        monkeypatch.setitem(sys.modules, "onnxruntime", module)
        monkeypatch.setattr(build_onnx_engine, "ort", module, raising=False)
        return module

    return _install


@pytest.fixture
def recording_logger(monkeypatch):
    logger = _RecordingLogger()
    monkeypatch.setattr(build_onnx_engine, "logger", logger, raising=False)
    return logger


# ---------------------------------------------------------------------------
# OnnxBaseModel provider selection
# ---------------------------------------------------------------------------


def test_gpu_session_includes_cpu_fallback_provider(fake_ort):
    """A GPU session must request CPU as a fallback provider."""
    fake_ort(["CUDAExecutionProvider", "CPUExecutionProvider"])

    model = build_onnx_engine.OnnxBaseModel("dummy.onnx", device_type="gpu")

    assert model.providers == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert model.ort_session.requested_providers == model.providers


def test_cpu_session_requests_only_cpu(fake_ort):
    """A CPU session must not request the CUDA provider."""
    fake_ort(["CUDAExecutionProvider", "CPUExecutionProvider"])

    model = build_onnx_engine.OnnxBaseModel("dummy.onnx", device_type="cpu")

    assert model.providers == ["CPUExecutionProvider"]


def test_silent_cuda_failure_emits_warning(fake_ort, recording_logger):
    """When CUDA silently degrades to CPU a warning must be logged."""
    fake_ort(["CUDAExecutionProvider", "CPUExecutionProvider"])

    model = build_onnx_engine.OnnxBaseModel("dummy.onnx", device_type="gpu")

    # The fake session only activates CPU, which must be reported.
    assert model.active_providers == ["CPUExecutionProvider"]
    warnings = recording_logger.messages("warning")
    assert warnings, "expected a warning about CUDA falling back to CPU"
    assert any("CPU" in msg for msg in warnings)


def test_gpu_requested_but_unavailable_emits_warning(
    fake_ort, recording_logger
):
    """Requesting GPU on a CPU-only build must warn and not crash."""
    fake_ort(["CPUExecutionProvider"])

    model = build_onnx_engine.OnnxBaseModel("dummy.onnx", device_type="gpu")

    assert model.providers == ["CPUExecutionProvider"]
    warnings = recording_logger.messages("warning")
    assert warnings, "expected a warning that CUDA is unavailable"


def test_working_cuda_session_emits_no_fallback_warning(
    fake_ort, recording_logger
):
    """A healthy CUDA session must stay silent about fallbacks."""

    class _CudaSession(_FakeSession):
        def __init__(self, model_path, providers=None, sess_options=None):
            super().__init__(model_path, providers, sess_options)
            self._active = ["CUDAExecutionProvider"]

    fake_ort(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_cls=_CudaSession,
    )

    model = build_onnx_engine.OnnxBaseModel("dummy.onnx", device_type="gpu")

    assert model.active_providers == ["CUDAExecutionProvider"]
    assert recording_logger.messages("warning") == []


def test_active_providers_exposed_for_real_ort():
    """On the real ORT build active_providers reflects the live session."""
    pytest.importorskip("onnxruntime")
    import onnxruntime as real_ort

    if not real_ort.get_available_providers():
        pytest.skip("no onnxruntime providers available")

    model = build_onnx_engine.OnnxBaseModel(
        dm_module._provider_probe_model(), device_type="cpu"
    )

    assert model.active_providers == model.ort_session.get_providers()


# ---------------------------------------------------------------------------
# DeviceManager capability probe
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_device_manager(monkeypatch):
    """Build an isolated DeviceManager instance for each test."""

    def _make():
        manager = dm_module.DeviceManager.__new__(dm_module.DeviceManager)
        manager._initialized = True
        manager._preferred_device = None
        manager._available_providers = None
        manager._cuda_probe_result = None
        return manager

    return _make


def test_device_manager_rejects_cuda_that_cannot_load(
    fresh_device_manager, monkeypatch, tmp_path
):
    """A provider listed as available but failing to load must not count."""
    import onnxruntime

    provider = onnxruntime.get_available_providers()[0]

    class _LoadFailingSession:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("cublasLt64_13.dll is missing")

    fake = _FakeOrt([provider, "CUDAExecutionProvider"])
    fake.InferenceSession = _LoadFailingSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    manager = fresh_device_manager()
    assert manager._is_gpu_available() is False


def test_device_manager_probe_failure_is_cached(
    fresh_device_manager, monkeypatch
):
    """The expensive CUDA probe must run at most once."""
    calls = []

    class _LoadFailingSession:
        def __init__(self, *args, **kwargs):
            calls.append(1)
            raise RuntimeError("no cuda")

    fake = _FakeOrt(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_cls=_LoadFailingSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    manager = fresh_device_manager()
    assert manager._is_gpu_available() is False
    assert manager._is_gpu_available() is False
    assert len(calls) == 1


def test_device_manager_without_cuda_provider(
    fresh_device_manager, monkeypatch
):
    """A CPU-only build is rejected without attempting a session."""
    fake = _FakeOrt(["CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    manager = fresh_device_manager()
    assert manager._is_gpu_available() is False


def test_device_manager_autodetect_uses_probe(
    fresh_device_manager, monkeypatch, tmp_path
):
    """Auto-detection must honour the real probe result."""
    monkeypatch.setattr(
        dm_module.DeviceManager, "_load_from_config", lambda self: None
    )
    monkeypatch.delenv("X_ANYLABELING_DEVICE", raising=False)

    fake = _FakeOrt(["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    manager = fresh_device_manager()
    monkeypatch.setattr(
        manager, "_is_gpu_available", lambda: False
    )
    assert manager.get_device() == "CPU"
