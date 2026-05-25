#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — predict_export
将 yolov8.core.predict_export 转发到 yolov8.core.experimental.predict_export
由架构师智能体维护 (2026-02-22)
"""

from yolov8.core.experimental.predict_export import (
    export_results,
    export_to_json,
    export_to_csv,
    export_to_xml,
    export_to_excel,
    export_to_yolo
)

__all__ = [
    "export_results", "export_to_json", "export_to_csv", 
    "export_to_xml", "export_to_excel", "export_to_yolo"
]
