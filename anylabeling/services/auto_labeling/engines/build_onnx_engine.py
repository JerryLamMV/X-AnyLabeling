import os
import onnx
import onnxruntime as ort

from anylabeling.views.labeling.logger import logger

CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"


class OnnxBaseModel:
    def __init__(
        self, model_path, device_type: str = "cpu", log_severity_level: int = 3
    ):
        self.sess_opts = ort.SessionOptions()
        self.sess_opts.log_severity_level = log_severity_level
        if "OMP_NUM_THREADS" in os.environ:
            self.sess_opts.inter_op_num_threads = int(
                os.environ["OMP_NUM_THREADS"]
            )

        self.providers = self._resolve_providers(device_type)

        self.ort_session = ort.InferenceSession(
            model_path,
            providers=self.providers,
            sess_options=self.sess_opts,
        )
        self.model_path = model_path
        self._check_active_providers(device_type)

    @staticmethod
    def _resolve_providers(device_type):
        """Return the provider list to request for ``device_type``.

        The CPU provider is always kept as a trailing fallback so that a
        CUDA provider which is registered but cannot initialise (for
        example a missing ``cublasLt64_13.dll``) degrades to a working
        session instead of raising.
        """
        wants_gpu = str(device_type).lower() == "gpu"
        if not wants_gpu:
            return [CPU_PROVIDER]

        available = ort.get_available_providers()
        if CUDA_PROVIDER not in available:
            logger.warning(
                "GPU was requested but the CUDA execution provider is not "
                "available in this onnxruntime build "
                f"({', '.join(available) or 'none'}). Falling back to CPU. "
                "Install onnxruntime-gpu matching your CUDA version."
            )
            return [CPU_PROVIDER]

        return [CUDA_PROVIDER, CPU_PROVIDER]

    def _check_active_providers(self, device_type):
        """Warn when a GPU request silently ended up on the CPU.

        ``onnxruntime`` reports a provider as available based on compile
        time registration only; loading the provider library at runtime
        can still fail, in which case it quietly falls back.  Surfacing
        that here turns a mysterious slowdown into an actionable warning.
        """
        active = self.active_providers
        if str(device_type).lower() != "gpu":
            return
        if CUDA_PROVIDER in active:
            return
        logger.warning(
            "CUDA execution provider failed to load for "
            f"{os.path.basename(str(self.model_path))}; inference is "
            "running on CPU and will be slow. Check your CUDA/cuDNN "
            "installation matches this onnxruntime build. Active "
            f"providers: {', '.join(active) or 'none'}"
        )

    @property
    def active_providers(self):
        """Providers actually active in the session.

        This differs from :attr:`providers`, which lists what was
        requested: ORT may drop a provider that failed to initialise.
        """
        try:
            return list(self.ort_session.get_providers())
        except AttributeError:
            return list(self.providers)

    def get_ort_inference(
        self, blob=None, inputs=None, extract=True, squeeze=False
    ):
        if inputs is None:
            inputs = self.get_input_name()
            outs = self.ort_session.run(None, {inputs: blob})
        else:
            outs = self.ort_session.run(None, inputs)
        if extract:
            outs = outs[0]
        if squeeze:
            outs = outs.squeeze(axis=0)
        return outs

    def get_input_name(self):
        return self.ort_session.get_inputs()[0].name

    def get_input_shape(self):
        return self.ort_session.get_inputs()[0].shape

    def get_output_name(self):
        return [out.name for out in self.ort_session.get_outputs()]

    def get_metadata_info(self, field):
        model = onnx.load(self.model_path)
        metadata = model.metadata_props
        for prop in metadata:
            if prop.key == field:
                return prop.value
        return None
