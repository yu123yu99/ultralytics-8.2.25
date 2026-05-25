#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified industrial perception and access center page."""
from __future__ import annotations

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage


class IndustrialAccessCenterPage(LazyTabCenterPage):
    """Container for camera, stream, calibration, radar, map, and protocol pages."""

    TITLE = "\u611f\u77e5\u63a5\u5165\u4e2d\u5fc3"
    SUBTITLE = (
        "\u96c6\u4e2d\u7ba1\u7406\u591a\u8def\u6444\u50cf\u5934\u3001RTSP \u6d41\u8c03\u5ea6\u3001"
        "\u76f8\u673a\u6807\u5b9a\u30013D \u96f7\u8fbe\u3001CAD \u5730\u56fe\u878d\u5408\u4e0e"
        "\u5de5\u4e1a\u534f\u8bae\u63a5\u5165\u3002"
    )
    CONTEXT_KEYS = ("industrial_access_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("\u63a5\u5165\u94fe\u8def", "\u76f8\u673a / RTSP / \u534f\u8bae", "\u4ece\u89c6\u9891\u6d41\u5230\u591a\u4f20\u611f\u878d\u5408\u7684\u5165\u53e3\u96c6\u4e2d"),
    )
    TAB_DEFS = (
        ("multicam", "\u591a\u8def\u6444\u50cf\u5934", "yolov8.gui.widgets.multi_cam_page", "MultiCamPage"),
        ("rtsp_manager", "RTSP \u6d41\u8c03\u5ea6", "yolov8.gui.widgets.rtsp_manager_page", "RTSPManagerPage"),
        ("calibration", "\u76f8\u673a\u6807\u5b9a", "yolov8.gui.widgets.calibration_page", "CalibrationPage"),
        ("radar_3d", "3D \u96f7\u8fbe\u770b\u677f", "yolov8.gui.widgets.radar_3d_page", "Radar3DPage"),
        ("map_fusion", "CAD \u5730\u56fe\u878d\u5408", "yolov8.gui.widgets.map_fusion_page", "MapFusionPage"),
        ("protocol_hub", "\u5de5\u4e1a\u534f\u8bae\u4e2d\u67a2", "yolov8.gui.widgets.protocol_hub_page", "ProtocolHubPage"),
    )


__all__ = ["IndustrialAccessCenterPage"]
