#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BI 看板页面：实时趋势与告警分析。"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Dict

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.bi_dashboard_page_sections import (
    install_bi_dashboard_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class BIDashboardPage(QWidget):
    """实时 BI 看板页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._refresh_interval = 5000
        self._time_window = 60
        self._build_ui()
        self._setup_timer()

    def _setup_timer(self) -> None:
        self._timer = QTimer(self)
        self._timer.setInterval(self._refresh_interval)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()
        QTimer.singleShot(200, self._refresh)

    def _on_window_changed(self, index: int) -> None:
        minutes_map = [30, 60, 240, 1440]
        self._time_window = minutes_map[index]
        self._refresh()

    def _refresh(self) -> None:
        try:
            from yolov8.core.bi_stats_recorder import BIStatsRecorder

            recorder = BIStatsRecorder.instance()
            minutes = self._time_window
            granularity = "minute" if minutes <= 240 else "hour"
            rows = recorder.query_detections(minutes=minutes, granularity=granularity)

            buckets_set: set = set()
            series_raw: dict = defaultdict(dict)
            for row in rows:
                buckets_set.add(row["bucket"])
                series_raw[row["class_name"]][row["bucket"]] = (
                    series_raw[row["class_name"]].get(row["bucket"], 0) + row["total"]
                )

            buckets = sorted(buckets_set)
            series: Dict[str, list[float]] = {}
            for cls_name, bucket_vals in series_raw.items():
                series[cls_name] = [float(bucket_vals.get(bucket, 0)) for bucket in buckets]

            self._line_chart.set_data(series, buckets)

            summary = recorder.get_class_summary(minutes=minutes)
            self._bar_chart.set_data(summary)

            alert_rows = recorder.query_alerts(minutes=1440, granularity="hour")
            self._heatmap.set_data(alert_rows)

            ts = time.strftime("%H:%M:%S")
            total_records = sum(sum(values) for values in series.values())
            self._status_lbl.setText(
                f"已更新 {ts} | 窗口: {minutes} 分钟 | 检测总数: {int(total_records):,} | 类别数: {len(series)}"
            )
        except Exception as exc:
            logger.error("[BIDashboard] refresh failed: %s", exc)
            self._status_lbl.setText(f"刷新失败: {exc}")

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 BI 数据",
            "bi_export.csv",
            "CSV 文件 (*.csv)",
        )
        if not path:
            return

        try:
            from yolov8.core.bi_stats_recorder import BIStatsRecorder

            ok = BIStatsRecorder.instance().export_csv(path, minutes=self._time_window)
            if ok:
                ToastNotification.show_message(f"已导出 {path}", level="OK")
            else:
                ToastNotification.show_message("导出失败", level="ERROR")
        except Exception as exc:
            ToastNotification.show_message(f"导出异常: {exc}", level="ERROR")

    def feed_stats(self, stats: dict, cam_id: int = 0) -> None:
        try:
            class_counts = stats.get("class_counts", {})
            if class_counts:
                from yolov8.core.bi_stats_recorder import BIStatsRecorder

                BIStatsRecorder.instance().record_stats(
                    cam_id=cam_id,
                    class_counts=class_counts,
                )
        except Exception as exc:
            logger.debug("[BIDashboard] feed_stats failed: %s", exc)


    def closeEvent(self, event) -> None:
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        super().closeEvent(event)


install_bi_dashboard_page_sections(BIDashboardPage)


__all__ = ["BIDashboardPage"]
