#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO support matrix model specifications."""
from __future__ import annotations

_BASE_SUPPORT_MATRIX_MODEL_SPECS = (
    ("yolo26", "detect", "yolo26n.pt"),
    ("yolo26", "segment", "yolo26n-seg.pt"),
    ("yolo26", "classify", "yolo26n-cls.pt"),
    ("yolo26", "pose", "yolo26n-pose.pt"),
    ("yolo26", "obb", "yolo26n-obb.pt"),
    ("yolo12", "detect", "yolo12n.pt"),
    ("yolo12", "segment", "yolo12n-seg.pt"),
    ("yolo12", "classify", "yolo12n-cls.pt"),
    ("yolo12", "pose", "yolo12n-pose.pt"),
    ("yolo12", "obb", "yolo12n-obb.pt"),
    ("yolo11", "detect", "yolo11n.pt"),
    ("yolo11", "segment", "yolo11n-seg.pt"),
    ("yolo11", "classify", "yolo11n-cls.pt"),
    ("yolo11", "pose", "yolo11n-pose.pt"),
    ("yolo11", "obb", "yolo11n-obb.pt"),
    ("yolo10", "detect", "yolo10n.pt"),
    ("yolov9", "detect", "yolov9c.pt"),
    ("yolov8", "detect", "yolov8n.pt"),
    ("yolov8", "segment", "yolov8n-seg.pt"),
    ("yolov8", "classify", "yolov8n-cls.pt"),
    ("yolov8", "pose", "yolov8n-pose.pt"),
    ("yolov8", "obb", "yolov8n-obb.pt"),
    ("yolov7", "detect", "yolov7.pt"),
    ("yolov6", "detect", "yolov6s.pt"),
    ("yolov5", "detect", "yolov5s.pt"),
    ("yolov4", "detect", "yolov4-tiny.weights"),
    ("yolov3", "detect", "yolov3-tiny.weights"),
    ("yolox", "detect", "yolox_nano.pth"),
    ("yolor", "detect", "yolor_csp.pt"),
    ("yolo_nas", "detect", "yolo_nas_s.pth"),
    ("ppyoloe", "detect", "ppyoloe_plus_crn_s_80e_coco.pdparams"),
    ("rtdetr", "detect", "rtdetr-l.pt"),
    ("yolo_world", "detect", "yolov8s-world.pt"),
    ("fastsam", "segment", "FastSAM-s.pt"),
    ("sam", "segment", "sam_b.pt"),
)


_LEGACY_MULTITASK_SUPPORT_MATRIX_SPECS = (
    ("yolov5", "classify", "yolov5n-cls.pt"),
    ("yolov5", "segment", "yolov5n-seg.pt"),
    ("yolov6", "classify", "yolov6s-cls.pt"),
    ("yolov6", "segment", "yolov6s-seg.pt"),
    ("yolov7", "classify", "yolov7-cls.pt"),
    ("yolov7", "segment", "yolov7-seg.pt"),
    ("yolov9", "classify", "yolov9c-cls.pt"),
    ("yolov9", "segment", "yolov9c-seg.pt"),
)

SUPPORT_MATRIX_MODEL_SPECS = _BASE_SUPPORT_MATRIX_MODEL_SPECS + tuple(
    spec
    for spec in _LEGACY_MULTITASK_SUPPORT_MATRIX_SPECS
    if spec not in _BASE_SUPPORT_MATRIX_MODEL_SPECS
)



def support_matrix_model_specs() -> tuple[tuple[str, str, str], ...]:
    return SUPPORT_MATRIX_MODEL_SPECS


__all__ = [
    "SUPPORT_MATRIX_MODEL_SPECS",
    "_BASE_SUPPORT_MATRIX_MODEL_SPECS",
    "_LEGACY_MULTITASK_SUPPORT_MATRIX_SPECS",
    "support_matrix_model_specs",
]
