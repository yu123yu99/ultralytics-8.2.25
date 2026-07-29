#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/alert_popup_bridge.py — 告警弹屏信号桥（单例）

设计目标：
  - 解耦 AlertRuleEngine（纯业务）与 GUI 弹窗（纯表示层）
  - AlertRulePage 在收到 AlertEvent 后调用 AlertPopupBridge.instance().trigger()
  - MultiCamPage 注册监听器，收到信号后弹出全屏告警窗口

线程安全：signal emit 走 Qt 事件队列，天然安全。
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from typing import Optional

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


class AlertPopupBridge(QObject):
    """
    全局单例信号桥。

    使用示例::

        # 在 AlertRulePage 里：
        AlertPopupBridge.instance().trigger(event_dict)

        # 在 MultiCamPage 里：
        AlertPopupBridge.instance().alert_triggered.connect(self._on_popup)
    """

    # 信号：dict 包含 rule_name / cam_id / timestamp / matched_classes
    alert_triggered = Signal(dict)

    _inst: Optional["AlertPopupBridge"] = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def instance(cls) -> "AlertPopupBridge":
        """获取单例（首次调用时创建）。"""
        with cls._instance_lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    def trigger(self, payload: Mapping) -> None:
        """
        发射告警信号。

        Args:
            payload: 包含以下字段（全部可选，缺省则填空）
                - rule_name:       规则名称
                - cam_id:          摄像头 ID（int）
                - timestamp:       float unix time
                - matched_classes: 匹配类名列表
                - frame:           最新帧 QPixmap（可选）
        """
        if not isinstance(payload, Mapping):
            raise TypeError("alert payload must be a mapping")
        snapshot = dict(payload)
        matched_classes = snapshot.get("matched_classes")
        if isinstance(matched_classes, (list, tuple, set)):
            snapshot["matched_classes"] = list(matched_classes)
        logger.debug(
            "[AlertPopupBridge] trigger: %s",
            snapshot.get("rule_name"),
        )
        self.alert_triggered.emit(snapshot)


__all__ = ["AlertPopupBridge"]
