"""Backward-compatible, validated model optimization entrypoint."""

from __future__ import annotations

from typing import Any

from ultralytics import YOLO

from yolov8.optimization.export_request import (
    ModelExportRequest,
    validate_export_artifact,
)
from yolov8.optimization.optimizer import ModelOptimizer


def optimize_model(
    model_path: str,
    *,
    format: str = "onnx",
    int8: bool = False,
    fp16: bool = False,
    **kwargs: Any,
) -> str:
    """Validate, export, and return an existing optimized model artifact."""
    request = ModelExportRequest.create(
        model_path,
        export_format=format,
        int8=int8,
        fp16=fp16,
    )
    optimizer = ModelOptimizer(str(request.model_path), yolo_class=YOLO)
    export_kwargs = request.optimizer_kwargs()
    export_kwargs.update(kwargs)
    result = optimizer.export(format=request.export_format, **export_kwargs)
    return str(validate_export_artifact(result))


__all__ = ["ModelOptimizer", "optimize_model", "YOLO"]
