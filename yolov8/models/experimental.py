"""Compatibility facade for experimental and legacy YOLO model helpers."""

from yolov8.models.experimental_layers import (
    CrossConv,
    Ensemble,
    MixConv2d,
    Sum,
)
from yolov8.models.experimental_loading import (
    LegacyDependencyError,
    attempt_load,
    attempt_load_YOLOv5,
    attempt_load_YOLOv7,
    attempt_load_YOLOv9,
    resolve_model_family,
)
from yolov8.models.experimental_nms import (
    End2End,
    ONNX_ORT,
    ONNX_TRT,
    ORT_NMS,
    TRT_NMS,
)


yolo_name = resolve_model_family()
attempt_load_YOLOV9 = attempt_load_YOLOv9


__all__ = [
    "CrossConv",
    "End2End",
    "Ensemble",
    "LegacyDependencyError",
    "MixConv2d",
    "ONNX_ORT",
    "ONNX_TRT",
    "ORT_NMS",
    "Sum",
    "TRT_NMS",
    "attempt_load",
    "attempt_load_YOLOV9",
    "attempt_load_YOLOv5",
    "attempt_load_YOLOv7",
    "attempt_load_YOLOv9",
    "resolve_model_family",
    "yolo_name",
]
