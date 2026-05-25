#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified safety and audit center page."""
from __future__ import annotations

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage
from yolov8.utils.ops_feature_hub import list_alert_tickets, list_runtime_guard_alert_events


class SafetyAuditCenterPage(LazyTabCenterPage):
    """Container for safety, security, audit, alerting, and notification pages."""

    TITLE = "\u5b89\u5168\u5ba1\u8ba1\u4e2d\u5fc3"
    SUBTITLE = (
        "\u96c6\u4e2d\u627f\u8f7d\u5de5\u4e1a\u5b89\u5168\u3001\u5b89\u5168\u5ba1\u8ba1\u3001"
        "\u5de1\u68c0\u65e5\u5fd7\u3001\u62a5\u8b66\u8054\u52a8\u548c\u6d88\u606f\u63a8\u9001\u3002"
    )
    CONTEXT_KEYS = ("safety_audit_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("\u5ba1\u8ba1\u94fe\u8def", "\u5b89\u5168 / \u65e5\u5fd7 / \u544a\u8b66", "\u628a\u98ce\u9669\u68c0\u67e5\u3001\u8ffd\u6eaf\u548c\u901a\u77e5\u6536\u675f\u5230\u540c\u4e00\u4e2d\u5fc3"),
    )
    TAB_DEFS = (
        ("industrial_safety", "\u5de5\u4e1a\u5b89\u5168", "yolov8.gui.widgets.industrial_safety_page", "IndustrialSafetyPage"),
        ("security_hub", "\u5b89\u5168\u5ba1\u8ba1", "yolov8.gui.widgets.security_hub_page", "SecurityHubPage"),
        ("audit_log", "\u5de1\u68c0\u65e5\u5fd7", "yolov8.gui.widgets.audit_log_page", "AuditLogPage"),
        ("alert_rule", "\u62a5\u8b66\u8054\u52a8", "yolov8.gui.widgets.alert_rule_page", "AlertRulePage"),
        ("notification_hub", "\u6d88\u606f\u63a8\u9001", "yolov8.gui.widgets.notification_hub_page", "NotificationHubPage"),
    )

    def _overview_status_items(self):
        items = list(super()._overview_status_items())
        try:
            tickets = list_alert_tickets()
        except Exception:
            tickets = []
        try:
            events = list_runtime_guard_alert_events(limit=50)
        except Exception:
            events = []
        open_statuses = {"待处理", "处理中", "待复核", "open", "pending", "processing"}
        open_tickets = sum(1 for ticket in tickets if str(getattr(ticket, "status", "")) in open_statuses)
        high_events = sum(
            1
            for event in events
            if str(getattr(event, "severity", "")).lower() in {"高", "严重", "critical", "high"}
        )
        items.extend(
            (
                ("未处理告警", str(open_tickets), "来自告警处置工单"),
                ("高危事件", str(high_events), "最近 50 条运行守护事件"),
            )
        )
        return tuple(items)


__all__ = ["SafetyAuditCenterPage"]
