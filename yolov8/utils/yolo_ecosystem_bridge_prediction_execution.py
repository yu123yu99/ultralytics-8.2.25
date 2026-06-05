# -*- coding: utf-8 -*-
"""
向后兼容代理垫 (Proxy Shim)
"""
import sys
import yolov8.adapters.yolo_ecosystem_bridge_prediction_execution as _mod
globals().update({k: v for k, v in _mod.__dict__.items() if not k.startswith('__')})
if hasattr(_mod, "__all__"):
    __all__ = _mod.__all__
