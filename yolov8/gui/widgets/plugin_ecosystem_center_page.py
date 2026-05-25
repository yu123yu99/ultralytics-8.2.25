#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified plugin ecosystem center page."""
from __future__ import annotations

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage


class PluginEcosystemCenterPage(LazyTabCenterPage):
    """Container for installed plugins and marketplace browsing."""

    TITLE = "\u63d2\u4ef6\u751f\u6001\u4e2d\u5fc3"
    SUBTITLE = "\u7edf\u4e00\u7ba1\u7406\u5df2\u5b89\u88c5\u63d2\u4ef6\u548c\u63d2\u4ef6\u5e02\u573a\u5165\u53e3\u3002"
    CONTEXT_KEYS = ("plugin_ecosystem_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("\u5165\u53e3\u533a\u5206", "\u63d2\u4ef6\u7ba1\u7406 / \u63d2\u4ef6\u5e02\u573a", "\u907f\u514d\u4e0e\u6a21\u578b\u5e02\u573a\u6982\u5ff5\u6df7\u7528"),
    )
    TAB_DEFS = (
        ("plugins", "\u63d2\u4ef6\u7ba1\u7406", "yolov8.gui.widgets.plugin_panel", "PluginPanel"),
        ("market", "\u63d2\u4ef6\u5e02\u573a", "yolov8.gui.widgets.market_page", "MarketPage"),
    )


__all__ = ["PluginEcosystemCenterPage"]
