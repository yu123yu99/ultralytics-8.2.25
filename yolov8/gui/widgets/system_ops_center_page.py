#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified system operations center page."""
from __future__ import annotations

from typing import Any

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage
from yolov8.utils.ops_feature_hub import list_multi_site_registry_sites
from yolov8.utils.system.runtime_defaults import resolve_api_port


class SystemOpsCenterPage(LazyTabCenterPage):
    """Container for service, MLOps, cluster, and acceptance operations."""

    TITLE = "\u7cfb\u7edf\u8fd0\u7ef4\u4e2d\u5fc3"
    SUBTITLE = (
        "\u805a\u5408 API \u670d\u52a1\u3001\u81ea\u6cbb MLOps\u3001\u96c6\u7fa4"
        "\u7ba1\u7406\u548c\u9a8c\u6536\u62a5\u544a\uff0c\u51cf\u5c11\u7cfb\u7edf\u7c7b"
        "\u5165\u53e3\u5206\u6563\u3002"
    )
    CONTEXT_KEYS = ("system_ops_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("API / MLOps / \u96c6\u7fa4", "\u7edf\u4e00\u8fd0\u7ef4", "\u670d\u52a1\u3001\u8bad\u7ec3\u6d41\u6c34\u7ebf\u548c\u96c6\u7fa4\u72b6\u6001\u96c6\u4e2d\u67e5\u770b"),
    )
    TAB_DEFS = (
        ("api", "API \u670d\u52a1\u5668", "yolov8.gui.widgets.api_server_page", "ApiServerPage"),
        ("mlops", "\u81ea\u6cbb MLOps", "yolov8.gui.widgets.mlops_page", "MLOpsPage"),
        ("cluster", "\u96c6\u7fa4\u7ba1\u7406", "yolov8.gui.widgets.cluster_page", "ClusterPage"),
        ("acceptance_report_center", "\u9a8c\u6536\u62a5\u544a", "yolov8.gui.widgets.acceptance_report_center_page", "AcceptanceReportCenterPage"),
    )

    def __init__(self, parent=None, project_root=None) -> None:
        self._project_root = project_root
        super().__init__(parent=parent)

    def _page_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"parent": self}
        if self._project_root is not None:
            kwargs["project_root"] = self._project_root
        return kwargs

    def _overview_status_items(self):
        items = list(super()._overview_status_items())
        try:
            config = GUIConfigManager()
            host = str(config.get("api.host", "0.0.0.0"))  # noqa: S104 - display fallback only
            port = str(resolve_api_port(config))
            api_value = f"{host}:{port}"
        except Exception:
            api_value = "配置读取失败"
        try:
            sites = list_multi_site_registry_sites(project_root=self._project_root)
        except Exception:
            sites = []
        enabled_count = sum(1 for site in sites if getattr(site, "enabled", False))
        items.extend(
            (
                ("API 端点", api_value, "来自统一配置层 api.host / api.port"),
                ("集群站点", f"{enabled_count}/{len(sites)}", "已启用站点 / 注册站点"),
            )
        )
        return tuple(items)


__all__ = ["SystemOpsCenterPage"]
