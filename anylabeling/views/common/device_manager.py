import os
import logging
import tempfile
from typing import Literal, Optional

logger = logging.getLogger(__name__)

DeviceType = Literal["CPU", "GPU", "AUTO"]

_PROBE_MODEL_PATH = None


def _provider_probe_model() -> str:
    """Return the path of a minimal ONNX model used to probe providers.

    The graph is a single ``Identity`` on a 1-element tensor, so building
    it costs microseconds while still forcing onnxruntime to fully load
    the execution provider libraries.
    """
    global _PROBE_MODEL_PATH
    if _PROBE_MODEL_PATH and os.path.isfile(_PROBE_MODEL_PATH):
        return _PROBE_MODEL_PATH

    import onnx
    from onnx import TensorProto, helper

    tensor = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1]
    )
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1]
    )
    node = helper.make_node("Identity", ["input"], ["output"])
    graph = helper.make_graph([node], "provider_probe", [tensor], [output])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)]
    )
    model.ir_version = 9

    path = os.path.join(
        tempfile.gettempdir(), "xanylabeling_provider_probe.onnx"
    )
    onnx.save(model, path)
    _PROBE_MODEL_PATH = path
    return path


class DeviceManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._preferred_device = None
        self._available_providers = None
        self._cuda_probe_result = None

    def get_device(self) -> str:
        if self._preferred_device:
            return self._preferred_device

        env_device = os.getenv("X_ANYLABELING_DEVICE", "").upper()
        if env_device in ["CPU", "GPU"]:
            logger.info(f"Using device from environment: {env_device}")
            return self._validate_and_set(env_device)

        config_device = self._load_from_config()
        if config_device:
            logger.info(f"Using device from config: {config_device}")
            return self._validate_and_set(config_device)

        return self._auto_detect()

    def _validate_and_set(self, device: str) -> str:
        if device == "GPU" and not self._is_gpu_available():
            logger.warning(
                "GPU requested but not available. Falling back to CPU."
            )
            device = "CPU"

        self._preferred_device = device
        return device

    def _auto_detect(self) -> str:
        if self._is_gpu_available():
            logger.info("GPU detected and available, using GPU")
            self._preferred_device = "GPU"
            return "GPU"

        logger.info("GPU not available, using CPU")
        self._preferred_device = "CPU"
        return "CPU"

    def _is_gpu_available(self) -> bool:
        """Return whether CUDA inference can actually run.

        ``onnxruntime.get_available_providers()`` only reflects compile
        time registration: a build may list ``CUDAExecutionProvider``
        while the provider library fails to load at runtime (a missing
        ``cublasLt``/``cudnn`` DLL is the common cause).  Requesting GPU
        then silently degrades to CPU.  To avoid that, probe by really
        creating a session with the CUDA provider and checking which
        providers end up active.
        """
        if self._cuda_probe_result is None:
            self._cuda_probe_result = self._probe_cuda_provider()

        return self._cuda_probe_result

    def _probe_cuda_provider(self) -> bool:
        try:
            import onnxruntime as ort
        except Exception as e:
            logger.debug(f"Failed to import onnxruntime: {e}")
            return False

        try:
            available = ort.get_available_providers()
        except Exception as e:
            logger.debug(f"Failed to get ONNX providers: {e}")
            return False

        self._available_providers = available
        if "CUDAExecutionProvider" not in available:
            return False

        # Cheapest possible graph: a single Identity node on a tiny
        # tensor.  Loading this proves the provider DLLs resolve.
        try:
            session = ort.InferenceSession(
                _provider_probe_model(),
                providers=[
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
            )
        except Exception as e:
            logger.warning(
                "CUDA execution provider is listed by onnxruntime but "
                f"cannot be loaded ({e}). Falling back to CPU."
            )
            return False

        if "CUDAExecutionProvider" not in session.get_providers():
            logger.warning(
                "CUDA execution provider failed to initialise; "
                "inference will run on CPU. Check that your CUDA/cuDNN "
                "versions match this onnxruntime build."
            )
            return False

        return True

    def _load_from_config(self) -> Optional[str]:
        try:
            import yaml
            from anylabeling.config import get_work_directory

            config_path = os.path.join(get_work_directory(), ".xanylabelingrc")
            if os.path.exists(config_path):
                with open(config_path) as f:
                    config = yaml.safe_load(f)
                    if config:
                        device = str(config.get("device", "")).upper()
                        if device in ["CPU", "GPU"]:
                            return device
        except Exception as e:
            logger.debug(f"Failed to load config: {e}")

        return None

    def set_device(self, device: str):
        device = device.upper()
        if device not in ["CPU", "GPU"]:
            raise ValueError(f"Invalid device: {device}")

        self._preferred_device = device
        logger.info(f"Device manually set to: {device}")

    def reset_device_preference(self):
        self._preferred_device = None
        self._cuda_probe_result = None
        logger.info("Device preference reset to auto")

    def get_available_devices(self) -> list:
        devices = ["CPU"]
        if self._is_gpu_available():
            devices.append("GPU")
        return devices


device_manager = DeviceManager()


def get_preferred_device() -> str:
    return device_manager.get_device()
