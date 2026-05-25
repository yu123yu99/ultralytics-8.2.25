#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constants for legacy YOLO runtime bridges."""
from __future__ import annotations


LEGACY_YOLO_FAMILIES = ("yolov5", "yolov6", "yolov7", "yolov9")

_ENV_KEY_MAP = {
    "yolov5": "YOLOV5_RUNTIME_DIR",
    "yolov6": "YOLOV6_RUNTIME_DIR",
    "yolov7": "YOLOV7_RUNTIME_DIR",
    "yolov9": "YOLOV9_RUNTIME_DIR",
}

_CONFIG_KEY_MAP = {family: f"legacy_runtime.{family}.root" for family in LEGACY_YOLO_FAMILIES}

_DISPLAY_NAME_MAP = {
    "yolov5": "YOLOv5",
    "yolov6": "YOLOv6",
    "yolov7": "YOLOv7",
    "yolov9": "YOLOv9",
}

_REPO_URL_MAP = {
    "yolov5": "https://github.com/ultralytics/yolov5.git",
    "yolov6": "https://github.com/meituan/YOLOv6.git",
    "yolov7": "https://github.com/WongKinYiu/yolov7.git",
    "yolov9": "https://github.com/WongKinYiu/yolov9.git",
}

_SCRIPT_CANDIDATES = {
    "yolov5": {
        "train": ("train.py",),
        "val": ("val.py",),
    },
    "yolov6": {
        "train": ("tools/train.py", "train.py"),
        "val": ("tools/eval.py", "tools/val.py", "val.py"),
    },
    "yolov7": {
        "train": ("train.py",),
        "val": ("test.py", "val.py"),
    },
    "yolov9": {
        "train": ("train.py",),
        "val": ("val.py",),
    },
}

_TASK_SCRIPT_OVERRIDES = {
    "yolov5": {
        "classify": {
            "train": ("classify/train.py",),
            "val": ("classify/val.py",),
        },
        "segment": {
            "train": ("segment/train.py",),
            "val": ("segment/val.py",),
        },
    },
    "yolov9": {
        "classify": {
            "train": ("classify/train.py",),
            "val": ("classify/val.py",),
        },
        "segment": {
            "train": ("segment/train.py",),
            "val": ("segment/val.py",),
        },
    },
}

_LEGACY_TASK_LABELS = {
    "detect": "目标检测",
    "classify": "图像分类",
    "segment": "实例分割",
}

_YOLOV6_SEGMENT_MARKERS = (
    "configs/yolov6n_seg.py",
    "configs/yolov6s_seg.py",
    "configs/yolov6m_seg.py",
    "configs/yolov6l_seg.py",
    "configs/yolov6x_seg.py",
    "seg/configs/yolov6n_seg.py",
    "seg/configs/yolov6s_seg.py",
    "seg/configs/yolov6m_seg.py",
    "seg/configs/yolov6l_seg.py",
    "seg/configs/yolov6x_seg.py",
    "seg/tools/train.py",
    "seg/tools/eval.py",
    "seg/tools/infer.py",
    "segment/train.py",
    "segment/val.py",
    "segment/predict.py",
    "segment/export.py",
    "yolov6/models/effidehead_seg.py",
    "yolov6/models/heads/effidehead_fuseab_seg.py",
)

_YOLOV6_CLASSIFY_MARKERS = (
    "cls/train.py",
    "cls/val.py",
    "cls/predict.py",
    "cls/export.py",
    "cls/models/yolov6n.py",
    "cls/models/yolov6s.py",
    "cls/models/yolov6m.py",
    "cls/models/yolov6l.py",
    "classify/train.py",
    "classify/val.py",
    "classify/predict.py",
    "classify/export.py",
    "classification/train.py",
    "classification/val.py",
    "classification/predict.py",
    "classification/export.py",
    "classification/models/yolov6n.py",
    "classification/models/yolov6s.py",
    "classification/models/yolov6m.py",
    "classification/models/yolov6l.py",
)

_YOLOV7_SEGMENT_MARKERS = (
    "cfg/yolov7-mask.yaml",
    "data/hyp.scratch.mask.yaml",
    "mask/train.py",
    "mask/val.py",
    "mask/detect.py",
)

_YOLOV7_U7_SEGMENT_MARKERS = (
    "seg/segment/train.py",
    "seg/segment/val.py",
    "seg/segment/predict.py",
    "seg/export.py",
    "seg/models/segment/yolov7-seg.yaml",
    "u7/seg/segment/train.py",
    "u7/seg/segment/val.py",
    "u7/seg/segment/predict.py",
    "u7/seg/export.py",
    "u7/seg/models/segment/yolov7-seg.yaml",
)

_YOLOV7_CLASSIFY_MARKERS = (
    "cls/train.py",
    "cls/val.py",
    "cls/detect.py",
    "cls/export.py",
    "cls/models/yolov7.yaml",
    "cls/data/hyps/hyp.scratch-low.yaml",
    "u7/cls/train.py",
    "u7/cls/val.py",
    "u7/cls/detect.py",
    "u7/cls/export.py",
    "u7/cls/models/yolov7.yaml",
    "u7/cls/data/hyps/hyp.scratch-low.yaml",
    "classification/train.py",
    "classification/val.py",
    "classification/detect.py",
    "classification/export.py",
)

_LEGACY_PREDICT_SCRIPT_OVERRIDES = {
    "yolov5": {
        "classify": ("classify/predict.py",),
        "segment": ("segment/predict.py",),
    },
    "yolov9": {
        "classify": ("classify/predict.py",),
        "segment": ("segment/predict.py",),
    },
}

_LEGACY_PREDICTABLE_FAMILIES = frozenset(_LEGACY_PREDICT_SCRIPT_OVERRIDES.keys())

_LEGACY_EXPORT_SCRIPT_OVERRIDES = {
    "yolov5": {
        "detect": ("export.py",),
        "classify": ("export.py", "classify/export.py"),
        "segment": ("export.py", "segment/export.py"),
    },
    "yolov9": {
        "detect": ("export.py",),
        "classify": ("export.py", "classify/export.py"),
        "segment": ("export.py", "segment/export.py"),
    },
}

_LEGACY_EXPORTABLE_FAMILIES = frozenset(_LEGACY_EXPORT_SCRIPT_OVERRIDES.keys())

_LEGACY_EXPORT_FORMATS = frozenset({"onnx", "torchscript"})

_LEGACY_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
