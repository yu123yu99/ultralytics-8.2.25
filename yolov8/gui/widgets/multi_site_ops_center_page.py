#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified multi-site operations center page."""
from __future__ import annotations

from typing import Any

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage
from yolov8.utils.ops_feature_hub import list_multi_site_ops_overview, list_multi_site_registry_sites


class MultiSiteOpsCenterPage(LazyTabCenterPage):
    """Container for multi-site operations workflows."""

    TITLE = "多站点运维中心"
    SUBTITLE = "集中管理站点注册、批量任务、报告汇总、健康趋势、拓扑、效果对比、摄像头健康与验收评分。"
    CONTEXT_KEYS = ("multi_site_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("\u7ad9\u70b9\u89c6\u89d2", "\u5065\u5eb7 / \u62d3\u6251 / \u9a8c\u6536", "\u591a\u7ad9\u70b9\u98ce\u9669\u53ef\u4ece\u5065\u5eb7\u8d8b\u52bf\u548c\u9a8c\u6536\u8bc4\u5206\u8ffd\u8e2a"),
    )
    TAB_DEFS = (
        ("multi_site_registry", "站点协同", "yolov8.gui.widgets.multi_site_registry_page", "MultiSiteRegistryPage"),
        ("multi_site_batch", "批量任务", "yolov8.gui.widgets.multi_site_batch_tasks_page", "MultiSiteBatchTasksPage"),
        ("multi_site_batch_report", "批量报告", "yolov8.gui.widgets.multi_site_batch_report_page", "MultiSiteBatchReportPage"),
        ("multi_site_health", "健康趋势", "yolov8.gui.widgets.multi_site_health_trend_page", "MultiSiteHealthTrendPage"),
        ("multi_site_topology", "运维拓扑", "yolov8.gui.widgets.multi_site_topology_page", "MultiSiteTopologyPage"),
        ("multi_site_effect_compare", "效果对比", "yolov8.gui.widgets.multi_site_effect_compare_page", "MultiSiteEffectComparePage"),
        ("camera_health_history", "摄像头健康", "yolov8.gui.widgets.camera_health_history_page", "CameraHealthHistoryPage"),
        ("field_acceptance_score", "验收评分", "yolov8.gui.widgets.field_acceptance_score_page", "FieldAcceptanceScorePage"),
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
            sites = list_multi_site_registry_sites(project_root=self._project_root)
        except Exception:
            sites = []
        try:
            snapshots = list_multi_site_ops_overview(project_root=self._project_root, limit=100)
        except Exception:
            snapshots = []
        enabled_count = sum(1 for site in sites if getattr(site, "enabled", False))
        risk_sites = sum(
            1
            for snapshot in snapshots
            if str(getattr(snapshot, "risk_level", "")) not in ("", "低")
            or float(getattr(snapshot, "risk_score", 0.0) or 0.0) >= 60.0
        )
        open_tickets = sum(int(getattr(snapshot, "open_ticket_total", 0) or 0) for snapshot in snapshots)
        items.extend(
            (
                ("启用站点", f"{enabled_count}/{len(sites)}", "来自多站点注册表"),
                ("风险站点", str(risk_sites), "按最近多站点运维快照统计"),
                ("未结工单", str(open_tickets), "最近快照中的 open_ticket_total 汇总"),
            )
        )
        return tuple(items)


__all__ = ["MultiSiteOpsCenterPage"]
