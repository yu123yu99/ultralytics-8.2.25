"""Raw-result inference adapter for legacy production consumers."""

from __future__ import annotations

import logging
from typing import Any, Callable

from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.yolo_family_adapter import (
    infer_model_family,
    is_external_yolo_family,
    load_yolo_family_model,
)


logger = logging.getLogger(__name__)


class RawInferenceRuntime:
    """Expose raw Ultralytics results over the unified backend policy."""

    def __init__(
        self,
        config: Any = None,
        *,
        engine_factory: Callable[[Any], Any] = InferenceEngine,
        family_loader: Callable[[str], tuple[Any, Any]] = load_yolo_family_model,
    ) -> None:
        self.config = config
        self._engine_factory = engine_factory
        self._family_loader = family_loader
        self._engine: Any = None
        self._external_model: Any = None
        self._active_model_path: str | None = None
        self._active_backend: str | None = None
        self._active_device: str | None = None

    @property
    def model(self) -> Any:
        if self._engine is not None:
            return getattr(self._engine, "model", None)
        return self._external_model

    @property
    def names(self) -> Any:
        return getattr(self.model, "names", {})

    @property
    def active_model_path(self) -> str | None:
        return self._active_model_path

    @property
    def active_backend(self) -> str | None:
        return self._active_backend

    @property
    def active_device(self) -> str | None:
        return self._active_device

    @staticmethod
    def _normalize_model_path(model_path: str | None) -> str | None:
        if model_path is None:
            return None
        normalized = str(model_path).strip()
        if not normalized:
            raise ValueError("model_path must be a non-empty string or None")
        return normalized

    def load(
        self,
        model_path: str | None = None,
        *,
        device: str | None = None,
    ) -> None:
        """Load an explicit model or select the configured production backend."""

        normalized_path = self._normalize_model_path(model_path)
        normalized_device = None if device is None else str(device).strip()
        if device is not None and not normalized_device:
            raise ValueError("device must be a non-empty string or None")
        self.release()

        if normalized_path is not None and is_external_yolo_family(
            infer_model_family(normalized_path)
        ):
            model, profile = self._family_loader(normalized_path)
            if not bool(getattr(profile, "supports_predict", True)):
                self._close_external_model(model)
                raise RuntimeError(
                    f"{getattr(profile, 'version', normalized_path)} does not support prediction"
                )
            self._external_model = model
            self._active_model_path = normalized_path
            self._active_backend = "external"
            self._active_device = normalized_device
            return

        engine = self._engine_factory(self.config)
        try:
            if normalized_device is None:
                engine.load_model(normalized_path)
            else:
                engine.load_model(
                    normalized_path,
                    runtime_device=normalized_device,
                )
        except Exception:
            release = getattr(engine, "release", None)
            if callable(release):
                release()
            raise

        self._engine = engine
        self._active_model_path = (
            getattr(engine, "active_model_path", None) or normalized_path
        )
        self._active_backend = getattr(engine, "active_backend", None)
        self._active_device = getattr(engine, "active_backend_device", None)
        if not self._active_model_path:
            self.release()
            raise RuntimeError("inference runtime did not report an active model path")

    def predict(self, source: Any = None, **kwargs: Any) -> list[Any]:
        """Run inference while preserving the raw-result protocol."""

        if self._engine is not None:
            return self._engine.predict_raw(source=source, **kwargs)
        if self._external_model is not None:
            prediction_kwargs = dict(kwargs)
            if (
                prediction_kwargs.get("device") is None
                and self._active_device is not None
            ):
                prediction_kwargs["device"] = self._active_device
            return self._external_model.predict(source, **prediction_kwargs)
        raise RuntimeError("inference runtime is not loaded")

    def __call__(self, source: Any = None, **kwargs: Any) -> list[Any]:
        """Preserve the callable model protocol used by legacy consumers."""

        return self.predict(source=source, **kwargs)

    def release(self) -> None:
        """Release resources owned by the selected runtime."""

        engine = self._engine
        external_model = self._external_model
        self._engine = None
        self._external_model = None
        self._active_model_path = None
        self._active_backend = None
        self._active_device = None

        if engine is not None:
            release = getattr(engine, "release", None)
            if callable(release):
                release()
        elif external_model is not None:
            self._close_external_model(external_model)

    @staticmethod
    def _close_external_model(model: Any) -> None:
        close = getattr(model, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception as exc:
            logger.warning("External inference model cleanup failed: %s", exc)

    close = release

    def __enter__(self) -> "RawInferenceRuntime":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            return


def load_raw_inference_runtime(
    model_path: str | None,
    config: Any = None,
    *,
    device: str | None = None,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> RawInferenceRuntime:
    """Create and load a raw runtime with transactional failure cleanup."""

    runtime = runtime_factory(config)
    try:
        if device is None:
            runtime.load(model_path)
        else:
            runtime.load(model_path, device=device)
    except Exception:
        try:
            runtime.release()
        except Exception as cleanup_exc:
            logger.warning(
                "Raw inference runtime cleanup after load failure failed: %s",
                cleanup_exc,
                exc_info=True,
            )
        raise
    return runtime


__all__ = ["RawInferenceRuntime", "load_raw_inference_runtime"]
