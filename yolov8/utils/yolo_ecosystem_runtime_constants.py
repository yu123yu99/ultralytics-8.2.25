#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constants for external YOLO ecosystem runtime discovery and installation."""
from __future__ import annotations

EXTERNAL_YOLO_FAMILIES = ("yolov3", "yolov4", "yolox", "yolor", "yolo_nas", "ppyoloe")

_ENV_KEY_MAP = {
    "yolov3": "YOLOV3_RUNTIME_DIR",
    "yolov4": "YOLOV4_RUNTIME_DIR",
    "yolox": "YOLOX_RUNTIME_DIR",
    "yolor": "YOLOR_RUNTIME_DIR",
    "yolo_nas": "YOLONAS_RUNTIME_DIR",
    "ppyoloe": "PPYOLOE_RUNTIME_DIR",
}
_CONFIG_KEY_MAP = {family: f"ecosystem_runtime.{family}.root" for family in EXTERNAL_YOLO_FAMILIES}
_EXPORT_PYTHON_ENV_KEY_MAP = {
    "ppyoloe": "PPYOLOE_EXPORT_PYTHON",
}
_EXPORT_PYTHON_CONFIG_KEY_MAP = {
    "ppyoloe": "ecosystem_runtime.ppyoloe.export_python",
}
_RUNTIME_PYTHON_ENV_KEY_MAP = {
    "yolo_nas": "YOLONAS_PYTHON",
}
_RUNTIME_PYTHON_CONFIG_KEY_MAP = {
    "yolo_nas": "ecosystem_runtime.yolo_nas.python_executable",
}
_RUNTIME_PYTHON_PROBE_TIMEOUT_ENV_KEY_MAP = {
    "yolo_nas": "YOLONAS_PYTHON_PROBE_TIMEOUT_SEC",
}
_RUNTIME_PYTHON_PROBE_TIMEOUT_CONFIG_KEY_MAP = {
    "yolo_nas": "ecosystem_runtime.yolo_nas.probe_timeout_sec",
}
_DISPLAY_NAME_MAP = {
    "yolov3": "YOLOv3/Darknet",
    "yolov4": "YOLOv4/Darknet",
    "yolox": "YOLOX",
    "yolor": "YOLOR",
    "yolo_nas": "YOLO-NAS",
    "ppyoloe": "PP-YOLOE",
}
_REPO_URL_MAP = {
    "yolov3": "https://github.com/AlexeyAB/darknet.git",
    "yolov4": "https://github.com/AlexeyAB/darknet.git",
    "yolox": "https://github.com/Megvii-BaseDetection/YOLOX.git",
    "yolor": "https://github.com/WongKinYiu/yolor.git",
    "yolo_nas": "https://github.com/Deci-AI/super-gradients.git",
    "ppyoloe": "https://github.com/PaddlePaddle/PaddleDetection.git",
}
_SCRIPT_CANDIDATES = {
    "yolov3": {
        "train": (
            "darknet.exe",
            "darknet_no_gpu.exe",
            "darknet",
            "build/darknet/x64/darknet.exe",
            "build/darknet/x64/darknet_no_gpu.exe",
        ),
        "val": (
            "darknet.exe",
            "darknet_no_gpu.exe",
            "darknet",
            "build/darknet/x64/darknet.exe",
            "build/darknet/x64/darknet_no_gpu.exe",
        ),
    },
    "yolov4": {
        "train": (
            "darknet.exe",
            "darknet_no_gpu.exe",
            "darknet",
            "build/darknet/x64/darknet.exe",
            "build/darknet/x64/darknet_no_gpu.exe",
        ),
        "val": (
            "darknet.exe",
            "darknet_no_gpu.exe",
            "darknet",
            "build/darknet/x64/darknet.exe",
            "build/darknet/x64/darknet_no_gpu.exe",
        ),
    },
    "yolox": {
        "train": ("tools/train.py", "yolox/tools/train.py"),
        "val": ("tools/eval.py", "yolox/tools/eval.py"),
    },
    "yolor": {
        "train": ("train.py",),
        "val": ("test.py", "val.py"),
    },
    "yolo_nas": {
        "train": (),
        "val": (),
    },
    "ppyoloe": {
        "train": ("tools/train.py",),
        "val": ("tools/eval.py",),
    },
}

_PPYOLOE_REQUIREMENT_PACKAGES = (
    "paddlepaddle",
    "pyyaml",
    "opencv-python",
    "tqdm",
)
_PPYOLOE_MODULE_CHECKS = {
    "paddlepaddle": "paddle",
    "pyyaml": "yaml",
    "opencv-python": "cv2",
    "tqdm": "tqdm",
}
_YOLONAS_PYTHON_ENTRIES = {
    "train": "super_gradients.train_from_recipe",
    "val": "super_gradients.evaluate_checkpoint",
}
_DARKNET_MSBUILD_PATHS_ENV = "YOLO_DARKNET_MSBUILD_PATHS"
_DARKNET_VSWHERE_ENV = "YOLO_VSWHERE_EXE"
_WINDOWS_SDK_INCLUDE_ROOTS_ENV = "YOLO_WINDOWS_SDK_INCLUDE_ROOTS"


__all__ = [
    "EXTERNAL_YOLO_FAMILIES",
    "_CONFIG_KEY_MAP",
    "_DARKNET_MSBUILD_PATHS_ENV",
    "_DARKNET_VSWHERE_ENV",
    "_DISPLAY_NAME_MAP",
    "_ENV_KEY_MAP",
    "_EXPORT_PYTHON_CONFIG_KEY_MAP",
    "_EXPORT_PYTHON_ENV_KEY_MAP",
    "_PPYOLOE_MODULE_CHECKS",
    "_PPYOLOE_REQUIREMENT_PACKAGES",
    "_REPO_URL_MAP",
    "_RUNTIME_PYTHON_CONFIG_KEY_MAP",
    "_RUNTIME_PYTHON_ENV_KEY_MAP",
    "_RUNTIME_PYTHON_PROBE_TIMEOUT_CONFIG_KEY_MAP",
    "_RUNTIME_PYTHON_PROBE_TIMEOUT_ENV_KEY_MAP",
    "_SCRIPT_CANDIDATES",
    "_WINDOWS_SDK_INCLUDE_ROOTS_ENV",
    "_YOLONAS_PYTHON_ENTRIES",
]
