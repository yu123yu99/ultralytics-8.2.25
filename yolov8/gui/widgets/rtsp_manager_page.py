#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RTSPManagerPage：多路 RTSP 流管理界面。"""
from __future__ import annotations

import logging
from typing import Dict, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QTableWidgetItem, QWidget

from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.rtsp_manager_page_helpers import _AddChannelDialog, _StreamView
from yolov8.gui.widgets.rtsp_manager_page_sections import (
    install_rtsp_manager_page_sections,
)
from yolov8.utils.ops_feature_hub import (
    build_camera_policy_summary,
    get_camera_inference_policy,
    run_operation_gate_check,
    save_camera_inference_policy_batch,
    save_camera_inference_policy,
)

logger = logging.getLogger(__name__)

_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_TEXT_DIM = "#374151"


class RTSPManagerPage(QWidget):
    """RTSP 多路流调度与监控页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._manager = None
        self._stream_views: Dict[str, _StreamView] = {}
        self._navigation_context: dict = {}

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(get_gui_int_default("rtsp_manager.frame_refresh_interval_ms"))
        self._refresh_timer.timeout.connect(self._refresh_frames)

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(get_gui_int_default("rtsp_manager.status_refresh_interval_ms"))
        self._status_timer.timeout.connect(self._refresh_status_table)

        self._setup_ui()
        QTimer.singleShot(300, self._init_manager)

    def apply_navigation_context(self, context: dict | None) -> None:
        """接收来自其他页面的深链上下文，并尽量定位到目标摄像头/站点。"""
        self._navigation_context = dict(context or {})
        if self._try_apply_navigation_context():
            return
        target = (
            self._navigation_context.get("camera_label")
            or self._navigation_context.get("site_name")
            or self._navigation_context.get("source_label")
            or "目标摄像头"
        )
        self._status.setText(f"已接收定位请求：{target}。等待通道状态刷新后自动匹配。")
        self._status.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )

    def _score_row_for_context(self, row: int, context: dict) -> int:
        channel_id = (self._status_table.item(row, 0).text() if self._status_table.item(row, 0) else "").strip()
        label = (self._status_table.item(row, 1).text() if self._status_table.item(row, 1) else "").strip()
        source = (self._status_table.item(row, 2).text() if self._status_table.item(row, 2) else "").strip()
        haystack = " | ".join([channel_id, label, source]).lower()
        score = 0

        for key, bonus in (("camera_id", 120), ("channel_id", 120), ("camera_label", 100), ("site_name", 80), ("site_id", 70), ("source_label", 60), ("group_name", 40)):
            needle = str(context.get(key, "") or "").strip()
            if not needle:
                continue
            needle_lower = needle.lower()
            if channel_id.lower() == needle_lower or label.lower() == needle_lower:
                score = max(score, bonus + 20)
            elif needle_lower in haystack:
                score = max(score, bonus)
        return score

    def _try_apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context or self._status_table.rowCount() <= 0:
            return False
        best_row = -1
        best_score = 0
        for row in range(self._status_table.rowCount()):
            score = self._score_row_for_context(row, context)
            if score > best_score:
                best_score = score
                best_row = row
        if best_row < 0 or best_score <= 0:
            return False
        self._status_table.selectRow(best_row)
        selected = self._selected_channel_context() or {}
        target_name = selected.get("label") or selected.get("channel_id") or "目标通道"
        self._status.setText(f"已根据深链上下文定位到通道：{target_name}")
        self._status.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )
        return True

    def _init_manager(self) -> None:
        try:
            from yolov8.core.rtsp_stream_manager import RTSPStreamManager

            self._manager = RTSPStreamManager()
            self._status.setText("RTSP 管理器已就绪，请添加通道开始使用。")
            self._status.setStyleSheet(
                f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
            )
        except Exception as exc:
            self._status.setText(f"管理器初始化失败: {exc}")
            self._status.setStyleSheet(
                f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;"
            )

    def _on_add_channel(self) -> None:
        dialog = _AddChannelDialog(parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not self._manager:
            return
        params = dialog.get_params()
        try:
            self._manager.add_stream(**params)
        except Exception as exc:
            self._status.setText(f"添加通道失败：{exc}")
            self._status.setStyleSheet(
                f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;"
            )
            return
        self._rebuild_preview_grid()
        self._refresh_status_table()

    def _on_remove_channel(self) -> None:
        channel_id = self._selected_channel_id()
        if not channel_id or not self._manager:
            return
        self._manager.remove_stream(channel_id)
        self._rebuild_preview_grid()
        self._refresh_status_table()

    def _on_start_all(self) -> None:
        if not self._manager:
            return
        self._manager.start_all()
        self._refresh_timer.start()
        self._status_timer.start()
        self._status.setText("所有通道已启动。")
        self._status.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )

    def _on_stop_all(self) -> None:
        if not self._manager:
            return
        self._manager.stop_all()
        self._refresh_timer.stop()
        self._status.setText("所有通道已停止。")
        self._status.setStyleSheet(
            f"color: {_WARN}; font-size: 10px; padding: 4px 8px;"
        )
        for stream_view in self._stream_views.values():
            stream_view.set_offline()

    def _on_start_selected(self) -> None:
        channel_id = self._selected_channel_id()
        if channel_id and self._manager:
            self._manager.start_stream(channel_id)
            self._refresh_timer.start()
            self._status_timer.start()

    def _on_stop_selected(self) -> None:
        channel_id = self._selected_channel_id()
        if channel_id and self._manager:
            self._manager.stop_stream(channel_id)
            stream_view = self._stream_views.get(channel_id)
            if stream_view:
                stream_view.set_offline()

    def _selected_channel_id(self) -> Optional[str]:
        items = self._status_table.selectedItems()
        if not items:
            return None
        row = items[0].row()
        item = self._status_table.item(row, 0)
        return item.text() if item else None

    def _selected_channel_context(self) -> Optional[dict]:
        items = self._status_table.selectedItems()
        if not items:
            return None
        row = items[0].row()
        values = {}
        for column, key in ((0, "channel_id"), (1, "label"), (2, "source")):
            item = self._status_table.item(row, column)
            values[key] = item.text() if item is not None else ""
        return values

    def _selected_channel_contexts(self) -> list[dict]:
        items = self._status_table.selectedItems()
        if not items:
            return []
        rows = sorted({item.row() for item in items})
        contexts: list[dict] = []
        for row in rows:
            values = {}
            for column, key in ((0, "channel_id"), (1, "label"), (2, "source")):
                item = self._status_table.item(row, column)
                values[key] = item.text() if item is not None else ""
            contexts.append(values)
        return contexts

    def _on_channel_selection_changed(self) -> None:
        context = self._selected_channel_context()
        if not context:
            return
        self._load_policy_for_channel(
            context.get("channel_id", ""),
            context.get("label", ""),
            context.get("source", ""),
        )

    def _load_policy_for_channel(self, channel_id: str, label: str, source: str) -> None:
        if not channel_id:
            return
        policy = get_camera_inference_policy(channel_id)
        self._policy_model_edit.setText(policy.model_path if policy else "")
        self._policy_conf_spin.setValue(policy.confidence if policy else 0.25)
        self._policy_roi_edit.setText(policy.roi if policy else "")
        self._policy_alert_rule_edit.setText(policy.alert_rule if policy else "")
        self._policy_enabled_chk.setChecked(policy.enabled if policy else True)
        if policy is not None:
            self._policy_summary_lbl.setText(build_camera_policy_summary(policy))
        else:
            self._policy_summary_lbl.setText(
                f"当前通道：{label or channel_id}。尚未配置专属策略，保存后会绑定默认模型、置信度、ROI 和告警规则。"
            )

    def _on_save_camera_policy(self) -> None:
        context = self._selected_channel_context()
        if not context:
            self._status.setText("请先在通道列表中选择一个摄像头，再保存摄像头级推理策略。")
            self._status.setStyleSheet(
                f"color: {_WARN}; font-size: 10px; padding: 4px 8px;"
            )
            return
        if self._policy_enabled_chk.isChecked():
            gate = run_operation_gate_check(
                "camera_enable",
                camera_id=context.get("channel_id", ""),
                camera_label=context.get("label", ""),
                source=context.get("source", ""),
                model_path=self._policy_model_edit.text().strip(),
                alert_rule=self._policy_alert_rule_edit.text().strip(),
                enabled=True,
            )
            if not gate.allowed:
                self._policy_summary_lbl.setText(
                    "\n".join(
                        [
                            "摄像头启用门禁未通过",
                            *[f"- {item}" for item in gate.issues],
                        ]
                    )
                )
                self._status.setText("摄像头启用门禁未通过，请先修复源地址、模型或环境问题。")
                self._status.setStyleSheet(
                    f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;"
                )
                return
        policy = save_camera_inference_policy(
            context.get("channel_id", ""),
            context.get("label", ""),
            source=context.get("source", ""),
            model_path=self._policy_model_edit.text().strip(),
            confidence=self._policy_conf_spin.value(),
            roi=self._policy_roi_edit.text().strip(),
            alert_rule=self._policy_alert_rule_edit.text().strip(),
            enabled=self._policy_enabled_chk.isChecked(),
        )
        self._policy_summary_lbl.setText(build_camera_policy_summary(policy))
        self._status.setText(f"已保存通道 {context.get('label') or context.get('channel_id')} 的专属推理策略。")
        self._status.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )

    def _on_batch_enable_camera_policies(self) -> None:
        contexts = self._selected_channel_contexts()
        if not contexts:
            self._status.setText("请先在通道列表中勾选需要批量启用策略的摄像头。")
            self._status.setStyleSheet(f"color: {_WARN}; font-size: 10px; padding: 4px 8px;")
            return
        camera_items = []
        for context in contexts:
            policy = get_camera_inference_policy(context.get("channel_id", ""))
            camera_items.append(
                {
                    "camera_id": context.get("channel_id", ""),
                    "camera_label": context.get("label", ""),
                    "source": context.get("source", ""),
                    "model_path": getattr(policy, "model_path", ""),
                    "confidence": getattr(policy, "confidence", 0.25),
                    "roi": getattr(policy, "roi", ""),
                    "alert_rule": getattr(policy, "alert_rule", ""),
                }
            )
        gate = run_operation_gate_check("camera_batch_enable", camera_items=camera_items)
        if not gate.allowed:
            self._policy_summary_lbl.setText("\n".join(["批量启用门禁未通过", *[f"- {item}" for item in gate.issues]]))
            self._status.setText("批量启用摄像头策略门禁未通过，请先修复提示项。")
            self._status.setStyleSheet(f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;")
            return
        updated = save_camera_inference_policy_batch(camera_items, enabled=True)
        self._policy_summary_lbl.setText(f"已批量启用 {len(updated)} 路摄像头策略。")
        self._status.setText(f"已批量启用 {len(updated)} 路摄像头策略。")
        self._status.setStyleSheet(f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;")

    def _on_batch_disable_camera_policies(self) -> None:
        contexts = self._selected_channel_contexts()
        if not contexts:
            self._status.setText("请先在通道列表中勾选需要批量停用策略的摄像头。")
            self._status.setStyleSheet(f"color: {_WARN}; font-size: 10px; padding: 4px 8px;")
            return
        camera_items = [
            {
                "camera_id": context.get("channel_id", ""),
                "camera_label": context.get("label", ""),
                "source": context.get("source", ""),
            }
            for context in contexts
        ]
        gate = run_operation_gate_check("camera_batch_disable", camera_items=camera_items)
        if gate.issues:
            self._policy_summary_lbl.setText("\n".join(["批量停用提示", *[f"- {item}" for item in gate.issues]]))
        updated = save_camera_inference_policy_batch(camera_items, enabled=False)
        self._status.setText(f"已批量停用 {len(updated)} 路摄像头策略。")
        self._status.setStyleSheet(f"color: {_WARN}; font-size: 10px; padding: 4px 8px;")

    def _rebuild_preview_grid(self) -> None:
        if not self._manager:
            return

        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._stream_views.clear()

        channels = list(self._manager.get_all_channels().values())
        for idx, info in enumerate(channels[:4]):
            stream_view = _StreamView(info.channel_id, info.label)
            self._stream_views[info.channel_id] = stream_view
            self._grid.addWidget(stream_view, idx // 2, idx % 2)

        for idx in range(len(channels), 4):
            placeholder = _StreamView(f"ch{idx + 1}", f"空闲通道 {idx + 1}")
            self._grid.addWidget(placeholder, idx // 2, idx % 2)

    def _refresh_frames(self) -> None:
        if not self._manager:
            return

        statuses = {status["channel_id"]: status for status in self._manager.get_status()}
        for channel_id, stream_view in self._stream_views.items():
            status = statuses.get(channel_id, {})
            if status.get("is_reconnecting"):
                stream_view.set_reconnecting(
                    attempt=status.get("reconnect_count", 0),
                    wait_sec=status.get("retry_in_sec", 0),
                )
                continue
            frame = self._manager.get_frame(channel_id)
            fps = status.get("actual_fps", 0)
            if frame is not None:
                stream_view.update_frame(frame, fps)

    def _refresh_status_table(self) -> None:
        if not self._manager:
            return

        statuses = self._manager.get_status()
        self._status_table.setRowCount(0)
        for status in statuses:
            row = self._status_table.rowCount()
            self._status_table.insertRow(row)

            running = status.get("is_running", False)
            reconnecting = status.get("is_reconnecting", False)
            if reconnecting:
                status_text = f"重连中 ({status.get('retry_in_sec', 0):.0f}s)"
                status_color = Qt.GlobalColor.yellow
            elif running:
                status_text = "在线"
                status_color = Qt.GlobalColor.green
            else:
                status_text = "离线"
                status_color = Qt.GlobalColor.red

            self._status_table.setItem(row, 0, QTableWidgetItem(status["channel_id"]))
            self._status_table.setItem(row, 1, QTableWidgetItem(status["label"]))
            self._status_table.setItem(row, 2, QTableWidgetItem(status["source"]))
            status_item = QTableWidgetItem(status_text)
            status_item.setForeground(status_color)
            self._status_table.setItem(row, 3, status_item)
            self._status_table.setItem(
                row, 4, QTableWidgetItem(f"{status['actual_fps']:.1f}")
            )
            self._status_table.setItem(row, 5, QTableWidgetItem(str(status["drop_count"])))
            self._status_table.setItem(
                row, 6, QTableWidgetItem(str(status.get("reconnect_count", 0)))
            )
            retry = status.get("retry_in_sec", 0)
            self._status_table.setItem(
                row,
                7,
                QTableWidgetItem(f"{retry:.0f}s" if reconnecting else "-"),
            )
        if self._status_table.rowCount() > 0 and self._status_table.currentRow() < 0:
            self._status_table.selectRow(0)
        self._try_apply_navigation_context()


    def closeEvent(self, event) -> None:
        self._refresh_timer.stop()
        self._status_timer.stop()
        try:
            self._on_stop_all()
        except Exception:
            logger.debug("RTSP 管理页面关闭时停止流失败", exc_info=True)
        super().closeEvent(event)


install_rtsp_manager_page_sections(RTSPManagerPage)


__all__ = ["RTSPManagerPage"]
