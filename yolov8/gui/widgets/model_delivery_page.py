#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified model delivery center page."""
from __future__ import annotations

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage


class ModelDeliveryCenterPage(LazyTabCenterPage):
    """Container for model delivery and optimization workflows."""

    TITLE = "模型交付中心"
    SUBTITLE = "集中处理模型导出、剪枝、量化、压缩与边缘部署，避免在左侧导航中反复切换。"
    CONTEXT_KEYS = ("delivery_tab", "target_tab", "page_id")
    SUMMARY_ITEMS = (
        ("\u4ea4\u4ed8\u94fe\u8def", "\u5bfc\u51fa -> \u4f18\u5316 -> \u90e8\u7f72", "\u6309\u4ea4\u4ed8\u987a\u5e8f\u7ec4\u7ec7\u5b50\u529f\u80fd"),
    )
    TAB_DEFS = (
        ("export", "模型导出", "yolov8.gui.widgets.export_page", "ExportPage"),
        ("prune", "模型剪枝", "yolov8.gui.widgets.prune_page", "PrunePage"),
        ("quantize", "模型量化", "yolov8.gui.widgets.quantize_page", "QuantizePage"),
        ("compress", "联合压缩", "yolov8.gui.widgets.compression_page", "CompressionPage"),
        ("deploy", "边缘部署", "yolov8.gui.widgets.deploy_page", "DeployPage"),
    )


__all__ = ["ModelDeliveryCenterPage"]
