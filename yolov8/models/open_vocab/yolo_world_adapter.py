"""Thread-safe YOLO-World adapter with deterministic local fallbacks."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from yolov8.models.open_vocab.yolo_world_adapter_config import OpenVocabSettings
from yolov8.models.open_vocab.yolo_world_adapter_results import (
    DetectionResult,
    match_prompt,
    parse_vlm_response,
    parse_yolo_results,
)
from yolov8.utils.common.runtime_paths import resolve_runtime_path


_STATISTIC_NAMES = (
    "total_detections",
    "successful_detections",
    "failed_detections",
    "backend_failures",
    "fallback_transitions",
)


def _load_world_model(weights: str) -> Any:
    from ultralytics import YOLOWorld

    return YOLOWorld(weights)


def _load_fallback_model(weights: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights)


def _create_vlm_router(config: Any) -> Any:
    from yolov8.vlm.vlm_router import VLMRouter

    return VLMRouter(config)


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite number between 0 and 1")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return normalized


class OpenVocabDetector:
    """Run prompt-driven detection with YOLO-World, YOLO, then VLM."""

    def __init__(
        self,
        cfg: Any = None,
        *,
        settings: OpenVocabSettings | None = None,
        logger: logging.Logger | None = None,
        world_model_factory: Callable[[str], Any] | None = None,
        fallback_model_factory: Callable[[str], Any] | None = None,
        vlm_router_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        if cfg is None:
            from yolov8.utils.config import get_config_manager

            cfg = get_config_manager()
        self._cfg = cfg
        self.settings = settings or OpenVocabSettings.from_config(cfg)
        self.logger = logging.getLogger(__name__) if logger is None else logger
        self._world_model_factory = world_model_factory or _load_world_model
        self._fallback_model_factory = (
            fallback_model_factory or _load_fallback_model
        )
        self._vlm_router_factory = vlm_router_factory or _create_vlm_router

        self._model: Any | None = None
        self._fallback_model: Any | None = None
        self._vlm_router: Any | None = None
        self._mode = "uninitialized"
        self._closed = False
        self._state_lock = threading.RLock()
        self._inference_lock = threading.RLock()
        self._statistics = dict.fromkeys(_STATISTIC_NAMES, 0)

        self._imgsz = self.settings.image_size
        self._conf = self.settings.confidence
        self._world_weights = str(self.settings.world_weights)
        self._base_weights = str(self.settings.fallback_weights)

    def detect(
        self,
        image: str | Path | np.ndarray,
        texts: Sequence[str],
        conf: float | None = None,
    ) -> list[DetectionResult]:
        """Detect configured prompts in one local image or BGR frame."""
        with self._state_lock:
            is_closed = self._closed
        if is_closed:
            raise RuntimeError("Open-vocabulary detector is closed")
        prompts = self._normalize_prompts(texts)
        if not prompts:
            return []
        source = self._validate_image(image)
        effective_confidence = _probability(
            self._conf if conf is None else conf,
            "conf",
        )

        with self._state_lock:
            self._statistics["total_detections"] += 1
        self._initialize()

        with self._inference_lock:
            while True:
                mode = self.get_mode()
                try:
                    if mode == "yolo_world":
                        results = self._detect_yolo_world(
                            source, prompts, effective_confidence
                        )
                    elif mode == "filter":
                        results = self._detect_filter(
                            source, prompts, effective_confidence
                        )
                    elif mode == "vlm":
                        results = self._detect_vlm(
                            source, prompts, effective_confidence
                        )
                    else:
                        raise RuntimeError(
                            "No open-vocabulary detection backend is available"
                        )
                except Exception as exc:
                    self.logger.error(
                        "Open-vocabulary %s inference failed: %s",
                        mode,
                        exc,
                    )
                    if self._transition_after_failure(mode):
                        continue
                    with self._state_lock:
                        self._statistics["failed_detections"] += 1
                    return []

                with self._state_lock:
                    self._statistics["successful_detections"] += 1
                return results

    def get_mode(self) -> str:
        """Return the initialized backend mode."""
        with self._state_lock:
            is_closed = self._closed
            mode = self._mode
        if is_closed:
            return mode
        self._initialize()
        with self._state_lock:
            return self._mode

    def _initialize(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Open-vocabulary detector is closed")
            if self._mode != "uninitialized":
                return
            if self._try_init_yolo_world():
                self._mode = "yolo_world"
                self.logger.info("Open-vocabulary mode: YOLO-World")
                return
            if self._try_init_fallback_yolo():
                self._mode = "filter"
                self.logger.warning(
                    "YOLO-World unavailable; using standard YOLO class filtering"
                )
                return
            if self.settings.allow_vlm_fallback:
                self._mode = "vlm"
                self.logger.warning(
                    "Local detection models unavailable; using VLM fallback"
                )
            else:
                self._mode = "unavailable"
                self.logger.error("No open-vocabulary backend is available")

    def _resolve_weight_file(self, configured: str | Path) -> Path | None:
        resolved = resolve_runtime_path(configured)
        return resolved if resolved.is_file() else None

    def _try_init_yolo_world(self) -> bool:
        weights = self._resolve_weight_file(self.settings.world_weights)
        if weights is None:
            self.logger.debug(
                "YOLO-World weights do not exist: %s",
                self.settings.world_weights,
            )
            return False
        try:
            self._model = self._world_model_factory(str(weights))
        except (ImportError, AttributeError) as exc:
            self.logger.debug("YOLO-World is unavailable: %s", exc)
            self._model = None
            return False
        except Exception as exc:
            self.logger.debug("YOLO-World loading failed: %s", exc)
            self._model = None
            return False
        return True

    def _try_init_fallback_yolo(self) -> bool:
        if self._fallback_model is not None:
            return True
        weights = self._resolve_weight_file(self.settings.fallback_weights)
        if weights is None:
            self.logger.debug(
                "Fallback YOLO weights do not exist: %s",
                self.settings.fallback_weights,
            )
            return False
        try:
            self._fallback_model = self._fallback_model_factory(str(weights))
        except Exception as exc:
            self.logger.debug("Fallback YOLO loading failed: %s", exc)
            self._fallback_model = None
            return False
        return True

    def _transition_after_failure(self, failed_mode: str) -> bool:
        with self._state_lock:
            self._statistics["backend_failures"] += 1
            if (
                failed_mode == "yolo_world"
                and self.settings.fallback_on_inference_error
                and self._try_init_fallback_yolo()
            ):
                self._mode = "filter"
                self._statistics["fallback_transitions"] += 1
                return True
            if (
                failed_mode in {"yolo_world", "filter"}
                and self.settings.allow_vlm_fallback
            ):
                self._mode = "vlm"
                self._statistics["fallback_transitions"] += 1
                return True
            self._mode = "unavailable"
            return False

    def _prediction_kwargs(self, confidence: float) -> dict[str, Any]:
        return {
            "conf": confidence,
            "iou": self.settings.iou,
            "imgsz": self.settings.image_size,
            "device": self.settings.device,
            "half": self.settings.half,
            "verbose": False,
        }

    def _detect_yolo_world(
        self,
        image: str | np.ndarray,
        texts: Sequence[str],
        conf: float,
    ) -> list[DetectionResult]:
        if self._model is None:
            raise RuntimeError("YOLO-World model is not initialized")
        self._model.set_classes(list(texts))
        raw = self._model.predict(image, **self._prediction_kwargs(conf))
        return self._parse_yolo_results(raw, texts)

    def _detect_filter(
        self,
        image: str | np.ndarray,
        texts: Sequence[str],
        conf: float,
    ) -> list[DetectionResult]:
        if self._fallback_model is None:
            raise RuntimeError("Fallback YOLO model is not initialized")
        raw = self._fallback_model.predict(
            image,
            **self._prediction_kwargs(conf),
        )
        detections = self._parse_yolo_results(raw, None)
        filtered: list[DetectionResult] = []
        for detection in detections:
            prompt = match_prompt(detection.class_name, texts)
            if prompt is not None:
                filtered.append(
                    replace(detection, prompt_matched=prompt)
                )
        return filtered

    def _detect_vlm(
        self,
        image: str | np.ndarray,
        texts: Sequence[str],
        conf: float,
    ) -> list[DetectionResult]:
        from yolov8.vlm.vlm_schema import VLMRequest

        if self._vlm_router is None:
            self._vlm_router = self._vlm_router_factory(self._cfg)
        targets = "、".join(texts)
        request = VLMRequest(
            prompt=(
                f"请判断图中是否出现以下目标：{targets}。\n"
                "每个出现的目标按“目标名称|置信度(0.0-1.0)”输出，"
                "每行一个；未出现的目标不要输出。"
            ),
            frame=image if isinstance(image, np.ndarray) else None,
            image_path=image if isinstance(image, str) else None,
            max_tokens=self.settings.vlm_max_tokens,
        )
        response = self._vlm_router.query(request)
        if not getattr(response, "success", False):
            raise RuntimeError(
                getattr(response, "error_message", "") or "VLM query failed"
            )
        return parse_vlm_response(
            response,
            texts,
            confidence_threshold=conf,
        )

    def _parse_yolo_results(
        self,
        raw_results: Any,
        texts: Sequence[str] | None,
    ) -> list[DetectionResult]:
        return parse_yolo_results(
            raw_results,
            texts,
            logger=self.logger,
        )

    def _normalize_prompts(self, texts: Sequence[str]) -> list[str]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of non-empty strings")
        if len(texts) > self.settings.max_prompts:
            raise ValueError(
                f"texts exceeds the configured limit of {self.settings.max_prompts}"
            )
        prompts: list[str] = []
        seen: set[str] = set()
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"texts[{index}] must be a non-empty string")
            normalized = text.strip()
            key = normalized.casefold()
            if key not in seen:
                prompts.append(normalized)
                seen.add(key)
        return prompts

    @staticmethod
    def _validate_image(image: str | Path | np.ndarray) -> str | np.ndarray:
        if isinstance(image, (str, Path)):
            if not str(image).strip():
                raise ValueError("image path must not be empty")
            path = Path(image).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"image file does not exist: {path}")
            return str(path)
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a file path or numpy array")
        if image.size == 0 or image.ndim not in {2, 3}:
            raise ValueError("image array must be a non-empty 2D or 3D frame")
        if image.ndim == 3 and image.shape[2] not in {1, 3, 4}:
            raise ValueError("image array must have 1, 3, or 4 channels")
        if not (
            np.issubdtype(image.dtype, np.integer)
            or np.issubdtype(image.dtype, np.floating)
        ):
            raise TypeError("image array must have an integer or floating dtype")
        if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
            raise ValueError("image array must contain only finite values")
        return image

    def _cfg_get(self, key: str, default: Any) -> Any:
        if self._cfg is None:
            return default
        if isinstance(self._cfg, Mapping):
            if key in self._cfg:
                return self._cfg[key]
            value: Any = self._cfg
            for part in key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    return default
                value = value[part]
            return value
        getter = getattr(self._cfg, "get", None)
        if not callable(getter):
            return default
        try:
            return getter(key, default)
        except TypeError:
            try:
                return getter(key, default=default)
            except (KeyError, TypeError, ValueError):
                return default
        except (KeyError, ValueError):
            return default

    def close(self) -> bool:
        """Release initialized backend resources and reject future inference."""
        with self._inference_lock, self._state_lock:
            if self._closed:
                return True
            success = True
            for backend in (self._model, self._fallback_model, self._vlm_router):
                close = getattr(backend, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        self.logger.warning(
                            "Open-vocabulary backend cleanup failed",
                            exc_info=True,
                        )
                        success = False
            self._model = None
            self._fallback_model = None
            self._vlm_router = None
            self._mode = "closed"
            self._closed = True
            return success

    def get_statistics(self) -> dict[str, int | float | str]:
        with self._state_lock:
            statistics: dict[str, int | float | str] = dict(self._statistics)
            statistics["mode"] = self._mode
        statistics["success_rate"] = (
            statistics["successful_detections"] / statistics["total_detections"]
            if statistics["total_detections"]
            else 0.0
        )
        return statistics

    def reset_statistics(self) -> None:
        with self._state_lock:
            self._statistics = dict.fromkeys(_STATISTIC_NAMES, 0)

    def __enter__(self) -> "OpenVocabDetector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = ["DetectionResult", "OpenVocabDetector"]
