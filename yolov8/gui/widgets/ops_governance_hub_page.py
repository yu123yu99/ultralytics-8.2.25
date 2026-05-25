#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified operations governance hub page."""
from __future__ import annotations

from typing import Any

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage


class OpsGovernanceHubPage(LazyTabCenterPage):
    """Container for operations governance and policy workflows."""

    TITLE = "运维治理中心"
    SUBTITLE = "集中处理运维闭环、治理总控、配置审批、消息收件箱、策略编排、策略运营与周报月报。"
    CONTEXT_KEYS = ("ops_governance_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("\u6cbb\u7406\u95ed\u73af", "\u5de5\u5355 / \u5ba1\u6279 / \u7b56\u7565", "\u4ece\u95ee\u9898\u6536\u96c6\u5230\u7b56\u7565\u6295\u9012\u7684\u8fd0\u7ef4\u94fe\u8def"),
    )
    TAB_DEFS = (
        ("ops_governance_center", "治理总控", "yolov8.gui.widgets.ops_governance_center_page", "OpsGovernanceCenterPage"),
        ("ops_closed_loop", "运维闭环", "yolov8.gui.widgets.ops_closed_loop_page", "OpsClosedLoopPage"),
        ("ops_config_approval", "配置审批", "yolov8.gui.widgets.ops_config_approval_page", "OpsConfigApprovalPage"),
        ("ops_inbox", "消息收件箱", "yolov8.gui.widgets.ops_inbox_page", "OpsInboxPage"),
        ("ops_policy_orchestration", "策略编排", "yolov8.gui.widgets.ops_policy_orchestration_page", "OpsPolicyOrchestrationPage"),
        ("ops_policy_delivery_center", "策略运营", "yolov8.gui.widgets.ops_policy_delivery_center_page", "OpsPolicyDeliveryCenterPage"),
        ("ops_periodic_report_center", "周报月报", "yolov8.gui.widgets.ops_periodic_report_center_page", "OpsPeriodicReportCenterPage"),
    )

    def __init__(self, parent=None, project_root=None) -> None:
        self._project_root = project_root
        super().__init__(parent=parent)

    def _page_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"parent": self}
        if self._project_root is not None:
            kwargs["project_root"] = self._project_root
        return kwargs


__all__ = ["OpsGovernanceHubPage"]
