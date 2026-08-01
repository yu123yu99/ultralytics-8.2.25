"""TensorRT export and inference support."""

import logging
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Type

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)

logger = logging.getLogger(__name__)


def _validate_engine_for_runtime(engine_path: Path, config: Any) -> None:
    from yolov8.deployment.tensorrt_validation import (
        load_tensorrt_validation_settings,
        validate_tensorrt_engine,
    )

    validate_tensorrt_engine(
        engine_path,
        load_tensorrt_validation_settings(config),
    )


def _config_get(config: Any, key: str, default: Any) -> Any:
    try:
        return config.get(key, default=default)
    except TypeError:
        return config.get(key, default)
    except Exception:
        return default


class TensorRTExporter:
    """Compatibility TensorRT exporter with a bool return contract."""

    def __init__(self, config_manager: Optional[Any] = None, exporter_class: Optional[Type[Any]] = None) -> None:
        from yolov8.optimization.exporter import ModelExporter
        from yolov8.utils.config_manager import ConfigManager

        self.config = config_manager if config_manager is not None else ConfigManager()
        self.exporter_class = exporter_class or ModelExporter
        self.trt_available = self._check_tensorrt()

    def _check_tensorrt(self) -> bool:
        """Return whether TensorRT can be imported by the active runtime."""
        try:
            import tensorrt as trt

            logger.info("TensorRT version: %s", trt.__version__)
            return True
        except ImportError:
            logger.warning("TensorRT is not installed; TensorRT acceleration is unavailable")
            return False

    def _cfg_get(self, key: str, default: Any) -> Any:
        value = _config_get(self.config, key, default)
        return value if value is not None else default

    def export(
        self,
        model_path: str,
        output_path: str,
        precision: Optional[str] = None,
        workspace_gb: Optional[int] = None,
        batch_size: Optional[int] = None,
        img_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """
        Export a PyTorch model to TensorRT.

        Returns:
            bool: True only when the requested output_path exists.
        """
        precision = str(precision or self._cfg_get("prediction.tensorrt.precision", "fp16")).lower()
        workspace_gb = (
            workspace_gb if workspace_gb is not None else self._cfg_get("prediction.tensorrt.workspace_gb", 4)
        )
        if batch_size is None:
            batch_size = self._cfg_get("prediction.batch_size", 1)
        if img_size is None:
            imgsz = self._cfg_get("prediction.imgsz", 640)
        else:
            imgsz = img_size

        if not self.trt_available:
            logger.error("TensorRT is unavailable; export skipped")
            return False

        try:
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Exporting TensorRT model: %s -> %s", model_path, output)
            logger.info(
                "Config: precision=%s, workspace=%sGB, batch=%s",
                precision,
                workspace_gb,
                batch_size,
            )

            exporter = self.exporter_class(
                model_path,
                logger=logger,
                config_manager=self.config,
            )
            exported_path = Path(
                exporter.export_tensorrt(
                    imgsz=imgsz,
                    fp16=(precision == "fp16"),
                    workspace=workspace_gb,
                    int8=(precision == "int8"),
                )
            )

            if not exported_path.is_file():
                raise RuntimeError(f"TensorRT backend did not create a valid artifact: {exported_path}")

            if exported_path.resolve() != output.resolve():
                shutil.copy2(exported_path, output)

            if not output.is_file():
                raise RuntimeError(f"TensorRT requested output was not materialized: {output}")

            logger.info("TensorRT model export completed: %s", output)
            return True
        except Exception as exc:
            logger.error("TensorRT model export failed: %s", exc, exc_info=True)
            return False


class TensorRTPredictor:
    """TensorRT inference wrapper backed by the unified raw-result runtime."""

    def __init__(
        self,
        engine_path: str,
        config_manager: Optional[Any] = None,
        *,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ):
        self.engine_path = Path(engine_path)
        if config_manager is None:
            from yolov8.utils.config_manager import ConfigManager

            config_manager = ConfigManager()
        self.config = config_manager
        self.engine = None
        self.context = None
        self.model = None
        self._runtime_factory = runtime_factory
        self._load_engine()

    def _load_engine(self):
        """Load a validated TensorRT engine through the unified runtime."""
        try:
            _validate_engine_for_runtime(self.engine_path, self.config)
            self.model = load_raw_inference_runtime(
                str(self.engine_path),
                self.config,
                runtime_factory=self._runtime_factory,
            )
            logger.info("TensorRT engine loaded: %s", self.engine_path)
        except Exception as exc:
            logger.error("Failed to load TensorRT engine: %s", exc, exc_info=True)
            raise

    def predict(self, image_path: str, conf: Optional[float] = None, iou: Optional[float] = None):
        """Run inference with the TensorRT engine."""
        try:
            from yolov8.utils.config_manager import ConfigManager

            cfg = ConfigManager()
            if conf is None:
                conf = cfg.get("prediction.conf", 0.25)
            if iou is None:
                iou = cfg.get("prediction.iou", 0.7)

            if self.model is None:
                raise RuntimeError("TensorRT engine is not loaded")

            return self.model.predict(
                source=image_path,
                conf=conf,
                iou=iou,
                verbose=False,
            )
        except Exception as exc:
            logger.error("TensorRT inference failed: %s", exc, exc_info=True)
            return None

    def close(self) -> None:
        """Release the TensorRT inference runtime."""

        model = self.model
        self.model = None
        close = getattr(model, "close", None) or getattr(model, "release", None)
        if callable(close):
            close()

    release = close

    def __enter__(self) -> "TensorRTPredictor":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def auto_select_backend(model_path: str, config: Dict[str, Any]) -> str:
    """Select the best available inference backend for a model path."""
    tensorrt_enabled = _config_get(config, "prediction.tensorrt.enabled", False)

    if tensorrt_enabled:
        engine_path = Path(model_path).with_suffix(".engine")
        if engine_path.exists():
            try:
                _validate_engine_for_runtime(engine_path, config)
            except Exception as exc:
                logger.warning(
                    "Ignoring incompatible TensorRT engine %s: %s",
                    engine_path,
                    exc,
                )
            else:
                logger.info("Using TensorRT backend: %s", engine_path)
                return "tensorrt"

    onnx_path = Path(model_path).with_suffix(".onnx")
    if onnx_path.exists():
        logger.info("Using ONNX backend: %s", onnx_path)
        return "onnx"

    logger.info("Using PyTorch backend: %s", model_path)
    return "pytorch"
