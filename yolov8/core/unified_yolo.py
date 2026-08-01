#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified YOLO compatibility layer built on top of Ultralytics."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Iterable

from yolov8.utils.training_dataset_guard import (
    enforce_training_dataset_guard,
)

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - depends on optional runtime dependency
    YOLO = None

logger = logging.getLogger(__name__)

_KNOWN_MODEL_NAME_RE = re.compile(
    r"^(?:yolo[a-z0-9._-]+|rtdetr[a-z0-9._-]+|sam[a-z0-9._-]+|mobile_sam[a-z0-9._-]+|fastsam[a-z0-9._-]+)\.(?:pt|yaml|yml)$",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"yolo(?:v)?(\d+)", re.IGNORECASE)


def _guess_version_from_name(model_name: str | None, explicit_version: str | None) -> str:
    """Infer the YOLO family version from the provided model name."""
    if explicit_version:
        token = str(explicit_version).strip().lower()
        if token.startswith("v"):
            return token
        if token.isdigit():
            return f"v{token}"
        return token

    if not model_name:
        return "v8"

    match = _VERSION_RE.search(Path(model_name).stem)
    if match:
        return f"v{match.group(1)}"
    return "v8"


def _coerce_model_reference(model: str | Path | None = None, *, model_path: str | Path | None = None) -> str:
    resolved = model if model is not None else model_path
    if resolved is None:
        raise ValueError("A model path or model name is required.")
    return str(resolved)


def _is_known_model_name(model_ref: str) -> bool:
    return bool(_KNOWN_MODEL_NAME_RE.match(Path(model_ref).name))


def _validate_model_reference(model_ref: str) -> None:
    if Path(model_ref).exists() or _is_known_model_name(model_ref):
        return
    raise FileNotFoundError(f"Model file does not exist: {model_ref}")


def _build_yolo(model_ref: str, *, task: str | None = None, verbose: bool | None = None, **kwargs):
    if YOLO is None:
        raise ImportError("ultralytics.YOLO is unavailable in the current environment.")

    ctor_kwargs = dict(kwargs)
    if task is not None:
        ctor_kwargs["task"] = task
    if verbose is not None:
        ctor_kwargs["verbose"] = verbose

    try:
        return YOLO(model_ref, **ctor_kwargs)
    except TypeError:
        ctor_kwargs.pop("verbose", None)
        return YOLO(model_ref, **ctor_kwargs)


def _format_prediction_batch(results: Any) -> list[Any]:
    if results is None:
        return []

    if isinstance(results, list):
        formatted: list[Any] = []
        for item in results:
            if hasattr(item, "boxes"):
                boxes = getattr(item, "boxes", None)
                names = getattr(item, "names", {}) or {}
                xyxy = boxes.xyxy.tolist() if boxes is not None and getattr(boxes, "xyxy", None) is not None else []
                conf = boxes.conf.tolist() if boxes is not None and getattr(boxes, "conf", None) is not None else []
                cls = boxes.cls.tolist() if boxes is not None and getattr(boxes, "cls", None) is not None else []
                class_names = [names.get(int(index), str(int(index))) for index in cls]
                speed = getattr(item, "speed", {}) or {}
                formatted.append(
                    {
                        "boxes": xyxy,
                        "scores": conf,
                        "class_ids": [int(index) for index in cls],
                        "class_names": class_names,
                        "inference_time": float(speed.get("inference", 0.0)),
                        "raw": item,
                    }
                )
            else:
                formatted.append(item)
        return formatted

    return [results]


def load_model(
    model: str | Path | None = None,
    *,
    model_path: str | Path | None = None,
    task: str | None = None,
    verbose: bool | None = None,
    **kwargs,
):
    """Load a YOLO model through the unified compatibility layer."""
    model_ref = _coerce_model_reference(model, model_path=model_path)
    _validate_model_reference(model_ref)
    logger.info("UnifiedYOLO loading model from %s", model_ref)
    return _build_yolo(model_ref, task=task, verbose=verbose, **kwargs)


def predict(
    source: Any,
    *,
    model: str | Path | None = None,
    model_path: str | Path | None = None,
    task: str | None = None,
    verbose: bool | None = None,
    **kwargs,
):
    """Load a model and run prediction in one step."""
    loaded_model = load_model(model=model, model_path=model_path, task=task, verbose=verbose)
    return loaded_model.predict(source, **kwargs)


def train(
    *,
    data: str,
    model: str | Path | None = None,
    model_path: str | Path | None = None,
    task: str | None = None,
    verbose: bool | None = None,
    config_manager: Any = None,
    **kwargs,
):
    """Load a model and run training through the Ultralytics API."""
    if config_manager is None:
        from yolov8.utils.config import get_config_manager

        config_manager = get_config_manager()
    epochs = kwargs.get("epochs")
    enforce_training_dataset_guard(data, epochs, config_manager)
    loaded_model = load_model(model=model, model_path=model_path, task=task, verbose=verbose)
    return loaded_model.train(data=data, **kwargs)


class UnifiedYOLO:
    """Thin wrapper that preserves the historical UnifiedYOLO entrypoint."""

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        model_path: str | Path | None = None,
        config: Any = None,
        task: str | None = None,
        verbose: bool | None = None,
        **load_kwargs,
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.task = task
        self.verbose = self._config_get("model.verbose", verbose if verbose is not None else False)
        self._load_kwargs = dict(load_kwargs)
        self.model_path: str | None = None
        self.model = None
        self.version = _guess_version_from_name(str(model or model_path) if (model or model_path) else None, None)

        initial_model = model if model is not None else model_path
        if initial_model is not None:
            self.load(initial_model)

    @staticmethod
    def _config_get(key: str, default=None):
        try:
            from yolov8.utils.common.env_config import ConfigManager
        except Exception:
            return default

        try:
            return ConfigManager().get(key, default=default)
        except Exception:
            return default

    def load(self, model: str | Path | None = None, **kwargs):
        model_ref = _coerce_model_reference(model, model_path=self.model_path)
        params = dict(self._load_kwargs)
        params.update(kwargs)
        self.model = load_model(model=model_ref, task=self.task, verbose=self.verbose, **params)
        self.model_path = model_ref
        self.version = _guess_version_from_name(model_ref, params.get("version"))
        return self.model

    def predict(self, source: Any, **kwargs):
        self._ensure_loaded()
        results = self.model.predict(source, **kwargs)
        formatted = _format_prediction_batch(results)
        return formatted[0] if formatted else {}

    def predict_batch(self, sources: Iterable[Any], *, batch_size: int | None = None, **kwargs) -> list[Any]:
        self._ensure_loaded()
        if batch_size is not None and "batch" not in kwargs:
            kwargs["batch"] = batch_size
        results = self.model.predict(list(sources), **kwargs)
        return _format_prediction_batch(results)

    def train(self, *, data: str, **kwargs: Any) -> Any:
        """Run guarded training through the loaded compatibility model."""

        config_manager = self.config
        if config_manager is None:
            from yolov8.utils.config import get_config_manager

            config_manager = get_config_manager()
        epochs = kwargs.get("epochs")
        enforce_training_dataset_guard(data, epochs, config_manager)
        self._ensure_loaded()
        return self.model.train(data=data, **kwargs)

    def export(self, *args, **kwargs):
        self._ensure_loaded()
        return self.model.export(*args, **kwargs)

    def eval(self):
        self._ensure_loaded()
        inner_model = getattr(self.model, "model", None)
        if inner_model is not None and hasattr(inner_model, "eval"):
            inner_model.eval()
        return self

    def to(self, device: str):
        self._ensure_loaded()
        inner_model = getattr(self.model, "model", None)
        if inner_model is not None and hasattr(inner_model, "to"):
            inner_model.to(device)
        return self

    def _ensure_loaded(self) -> None:
        if self.model is None:
            if self.model_path is None:
                raise RuntimeError("No model has been loaded yet.")
            self.load(self.model_path)

    def __getattr__(self, item: str):
        if item == "model":
            raise AttributeError(item)
        self._ensure_loaded()
        return getattr(self.model, item)


__all__ = [
    "YOLO",
    "UnifiedYOLO",
    "_guess_version_from_name",
    "load_model",
    "predict",
    "train",
]
