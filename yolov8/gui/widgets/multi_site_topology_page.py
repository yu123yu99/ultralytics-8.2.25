#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多站点运维地图/拓扑页。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFrame,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import build_multi_site_topology_snapshot
from yolov8.utils.yolo_family_adapter import build_model_profile


logger = logging.getLogger(__name__)


def _value(obj, name: str, default=""):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _risk_value(node) -> float:
    return float(_value(node, "risk_score", 0.0) or 0.0)


class _TopologyCanvas(QWidget):
    """轻量拓扑画布，支持节点点击。"""

    node_clicked = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._nodes = []
        self._edges = []
        self._node_rects: list[tuple[str, QRectF]] = []
        self._selected_node_id = ""
        self.setMinimumHeight(320)

    def set_topology(self, nodes, edges, *, selected_node_id: str = "") -> None:
        self._nodes = list(nodes or [])
        self._edges = list(edges or [])
        self._selected_node_id = str(selected_node_id or "")
        self._node_rects = []
        self.update()

    def set_selected_node(self, node_id: str) -> None:
        self._selected_node_id = str(node_id or "")
        self.update()

    def mousePressEvent(self, event) -> None:
        point = event.position()
        for node_id, rect in reversed(self._node_rects):
            if rect.contains(point):
                self.node_clicked.emit(node_id)
                break
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0B1020"))

        if not self._nodes:
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无拓扑数据，请先生成快照")
            return

        max_x = max(float(_value(node, "x", 0.0) or 0.0) for node in self._nodes) + 190
        max_y = max(float(_value(node, "y", 0.0) or 0.0) for node in self._nodes) + 120
        scale_x = max((self.width() - 40) / max(max_x, 1.0), 0.2)
        scale_y = max((self.height() - 40) / max(max_y, 1.0), 0.2)
        scale = min(scale_x, scale_y)

        positions: dict[str, tuple[float, float]] = {}
        for node in self._nodes:
            x = 20 + float(_value(node, "x", 0.0) or 0.0) * scale
            y = 20 + float(_value(node, "y", 0.0) or 0.0) * scale
            positions[str(_value(node, "node_id", ""))] = (x, y)

        painter.setPen(QPen(QColor("#334155"), 1.2))
        for edge in self._edges:
            start = positions.get(str(_value(edge, "source_id", "")))
            end = positions.get(str(_value(edge, "target_id", "")))
            if not start or not end:
                continue
            painter.drawLine(int(start[0]), int(start[1]), int(end[0]), int(end[1]))

        self._node_rects = []
        for node in self._nodes:
            node_id = str(_value(node, "node_id", ""))
            node_type = str(_value(node, "node_type", "站点"))
            risk_score = _risk_value(node)
            x, y = positions.get(node_id, (20.0, 20.0))
            width = 150 if node_type == "区域" else 165
            height = 52
            fill = QColor("#164E63") if node_type == "区域" else QColor("#14532D")
            border = QColor("#38BDF8" if node_type == "区域" else "#22C55E")
            if risk_score >= 70:
                fill = QColor("#7F1D1D")
                border = QColor("#FCA5A5")
            elif risk_score >= 45:
                fill = QColor("#78350F")
                border = QColor("#FCD34D")
            rect = QRectF(x, y, width, height)
            self._node_rects.append((node_id, rect))
            painter.setBrush(fill)
            painter.setPen(QPen(border, 2.8 if node_id == self._selected_node_id else 1.5))
            painter.drawRoundedRect(rect, 10, 10)
            painter.setPen(QColor("#E5E7EB"))
            painter.drawText(
                rect.adjusted(8, 4, -8, -24),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                str(_value(node, "label", "-"))[:20],
            )
            painter.setPen(QColor("#CBD5E1"))
            painter.drawText(
                rect.adjusted(8, 25, -8, -4),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{_value(node, 'status', '-')} / 风险 {risk_score:.0f}",
            )


class MultiSiteTopologyPage(QWidget):
    """按区域、站点、摄像头和模型版本展示多站点运行状态。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._project_root = Path(project_root).resolve() if project_root else None
        self._snapshot = None
        self._all_nodes = []
        self._visible_nodes = []
        self._visible_edges = []
        self._node_map = {}
        self._selected_node_id = ""
        self._last_open_path = ""
        self._build_ui()
        self._refresh_page()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title = QLabel("多站点运维地图/拓扑页")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("按区域、站点、摄像头组和模型版本展示整体运行状态，支持点选联动、风险筛选和快速跳转。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        root.addLayout(title_box)
        header = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

        self._group_combo = QComboBox()
        self._group_combo.currentIndexChanged.connect(self._apply_filters)
        header.addWidget(self._group_combo)

        self._risk_combo = QComboBox()
        self._risk_combo.addItem("全部风险", "")
        self._risk_combo.addItem("高风险", "high")
        self._risk_combo.addItem("中高风险", "medium_high")
        self._risk_combo.addItem("仅看有工单", "ticket")
        self._risk_combo.currentIndexChanged.connect(self._apply_filters)
        header.addWidget(self._risk_combo)

        self._refresh_btn = QPushButton("生成拓扑快照")
        self._refresh_btn.setObjectName("BtnPrimary")
        self._refresh_btn.clicked.connect(self._refresh_page)
        header.addWidget(self._refresh_btn)

        self._open_btn = QPushButton("打开拓扑报告")
        self._open_btn.setObjectName("BtnSecondary")
        self._open_btn.clicked.connect(self._open_report)
        header.addWidget(self._open_btn)

        self._jump_camera_btn = QPushButton("跳转摄像头策略")
        self._jump_camera_btn.setObjectName("BtnSecondary")
        self._jump_camera_btn.clicked.connect(self._jump_camera_policy)
        header.addWidget(self._jump_camera_btn)

        self._jump_ticket_btn = QPushButton("跳转工单闭环")
        self._jump_ticket_btn.setObjectName("BtnSecondary")
        self._jump_ticket_btn.clicked.connect(self._jump_ticket_center)
        header.addWidget(self._jump_ticket_btn)

        self._deep_jump_combo = QComboBox()
        self._deep_jump_combo.addItem("站点注册表", "multi_site_registry")
        self._deep_jump_combo.addItem("批量报告", "multi_site_batch_report")
        self._deep_jump_combo.addItem("验收报告", "acceptance_report_center")
        self._deep_jump_combo.addItem("模型库", "model_library")
        self._deep_jump_combo.addItem("模型验证", "validate")
        header.addWidget(self._deep_jump_combo)

        self._deep_jump_btn = QPushButton("深链定位")
        self._deep_jump_btn.setObjectName("BtnSecondary")
        self._deep_jump_btn.clicked.connect(self._jump_deep_context_page)
        header.addWidget(self._deep_jump_btn)
        root.addLayout(header)

        self._summary_lbl = QLabel("等待生成拓扑快照。")
        self._summary_lbl.setObjectName("SectionTitle")
        root.addWidget(self._summary_lbl)

        canvas_card = QFrame()
        canvas_card.setObjectName("Card")
        canvas_layout = QVBoxLayout(canvas_card)
        canvas_layout.setContentsMargins(10, 10, 10, 10)
        self._canvas = _TopologyCanvas()
        self._canvas.node_clicked.connect(self._on_canvas_node_clicked)
        canvas_layout.addWidget(self._canvas)
        root.addWidget(canvas_card, 2)

        self._site_table = QTableWidget(0, 8)
        self._site_table.setObjectName("DataTable")
        self._site_table.setHorizontalHeaderLabels(["节点", "类型", "区域", "状态", "风险分", "摄像头", "工单", "模型"])
        self._site_table.verticalHeader().setVisible(False)
        self._site_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._site_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._site_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._site_table.setAlternatingRowColors(True)
        self._site_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._site_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        root.addWidget(self._site_table, 1)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 1)
        root.addWidget(
            create_yolo_support_panel(
                self,
                self._refresh_support_panel,
                title="YOLO 支持矩阵",
                button_text="刷新支持矩阵",
                summary_text="正在读取拓扑链当前模型的家族与任务能力...",
            )
        )

        self._status_lbl = QLabel("等待生成拓扑快照。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _current_group_filter(self) -> str:
        return str(self._group_combo.currentData() or "")

    def _current_risk_filter(self) -> str:
        return str(self._risk_combo.currentData() or "")

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_topology_view(self, message: str) -> None:
        self._snapshot = None
        self._all_nodes = []
        self._visible_nodes = []
        self._visible_edges = []
        self._node_map = {}
        self._selected_node_id = ""
        self._last_open_path = ""
        self._summary_lbl.setText(f"生成拓扑失败：{message}")
        self._site_table.setRowCount(0)
        self._canvas.set_topology([], [], selected_node_id="")
        self._detail_text.setPlainText(f"多站点拓扑快照生成失败：{message}")
        self._update_action_buttons()

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[MultiSiteTopology] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_topology_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _report_navigation_warning(self, message: str) -> None:
        self._set_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")

    def _selected_node(self):
        return self._node_map.get(self._selected_node_id)

    def _current_support_model_path(self) -> str:
        node = self._selected_node()
        if node is not None:
            model_path = str(_value(node, "model_path", "") or "").strip()
            if model_path:
                return model_path
        for item in self._visible_nodes:
            model_path = str(_value(item, "model_path", "") or "").strip()
            if model_path:
                return model_path
        return self._config.get_model_path()

    def _refresh_support_panel(self) -> None:
        model_path = self._current_support_model_path()
        profile = build_model_profile(model_path, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前拓扑定位链已纳入",
        )

    def _populate_group_filters(self) -> None:
        current_group = self._current_group_filter()
        groups = sorted({str(_value(node, "group_name", "") or "").strip() for node in self._all_nodes if str(_value(node, "group_name", "") or "").strip()})
        self._group_combo.blockSignals(True)
        try:
            self._group_combo.clear()
            self._group_combo.addItem("全部区域", "")
            for item in groups:
                self._group_combo.addItem(item, item)
            index = self._group_combo.findData(current_group)
            if index >= 0:
                self._group_combo.setCurrentIndex(index)
        finally:
            self._group_combo.blockSignals(False)

    def _match_site_node(self, node) -> bool:
        group_filter = self._current_group_filter()
        risk_filter = self._current_risk_filter()
        if group_filter and str(_value(node, "group_name", "")) != group_filter:
            return False
        risk_score = _risk_value(node)
        ticket_total = int(_value(node, "open_ticket_total", 0) or 0)
        if risk_filter == "high":
            return risk_score >= 70.0
        if risk_filter == "medium_high":
            return risk_score >= 45.0
        if risk_filter == "ticket":
            return ticket_total > 0
        return True

    def _visible_topology(self) -> tuple[list, list]:
        site_nodes = [node for node in self._all_nodes if str(_value(node, "node_type", "")) == "站点"]
        matched_sites = [node for node in site_nodes if self._match_site_node(node)]
        visible_ids = {str(_value(node, "node_id", "")) for node in matched_sites}
        matched_groups = {str(_value(node, "group_name", "")) for node in matched_sites}
        group_filter = self._current_group_filter()
        if not matched_sites and group_filter:
            for node in self._all_nodes:
                if str(_value(node, "node_type", "")) == "区域" and str(_value(node, "group_name", "")) == group_filter:
                    visible_ids.add(str(_value(node, "node_id", "")))
        elif not matched_sites and not self._current_risk_filter():
            for node in self._all_nodes:
                if str(_value(node, "node_type", "")) == "区域":
                    visible_ids.add(str(_value(node, "node_id", "")))
        for node in self._all_nodes:
            if str(_value(node, "node_type", "")) == "区域" and str(_value(node, "group_name", "")) in matched_groups:
                visible_ids.add(str(_value(node, "node_id", "")))
        node_type_map = {str(_value(node, "node_id", "")): str(_value(node, "node_type", "")) for node in self._all_nodes}
        for edge in self._snapshot.edges if self._snapshot else []:
            source_id = str(_value(edge, "source_id", ""))
            target_id = str(_value(edge, "target_id", ""))
            source_type = node_type_map.get(source_id, "")
            target_type = node_type_map.get(target_id, "")
            if target_id in visible_ids and target_type == "站点" and source_type == "区域":
                visible_ids.add(source_id)
            elif source_id in visible_ids and source_type == "站点" and target_type == "摄像头组":
                visible_ids.add(target_id)
            elif source_id in visible_ids and source_type == "摄像头组" and target_type == "站点":
                visible_ids.add(target_id)
        visible_nodes = [node for node in self._all_nodes if str(_value(node, "node_id", "")) in visible_ids]
        visible_edges = [
            edge
            for edge in (self._snapshot.edges if self._snapshot else [])
            if str(_value(edge, "source_id", "")) in visible_ids and str(_value(edge, "target_id", "")) in visible_ids
        ]
        return visible_nodes, visible_edges

    def _apply_filters(self) -> None:
        self._visible_nodes, self._visible_edges = self._visible_topology()
        self._canvas.set_topology(self._visible_nodes, self._visible_edges, selected_node_id=self._selected_node_id)
        self._site_table.setRowCount(0)
        for row, node in enumerate(self._visible_nodes):
            self._site_table.insertRow(row)
            values = [
                _value(node, "label", "-"),
                _value(node, "node_type", "-"),
                _value(node, "group_name", "-") or "未分组",
                _value(node, "status", "-"),
                f"{_risk_value(node):.1f}",
                str(int(_value(node, "camera_total", 0) or 0)),
                str(int(_value(node, "open_ticket_total", 0) or 0)),
                Path(str(_value(node, "model_path", "") or "")).name or "-",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, str(_value(node, "node_id", "")))
                self._site_table.setItem(row, col, item)
        if self._selected_node_id and self._selected_node_id not in {str(_value(node, "node_id", "")) for node in self._visible_nodes}:
            self._selected_node_id = ""
        if not self._selected_node_id and self._visible_nodes:
            self._selected_node_id = str(_value(self._visible_nodes[0], "node_id", ""))
        self._sync_table_selection(self._selected_node_id)
        self._canvas.set_selected_node(self._selected_node_id)
        self._refresh_detail_text()
        self._refresh_support_panel()
        self._update_action_buttons()

    def _sync_table_selection(self, node_id: str) -> None:
        self._site_table.blockSignals(True)
        self._site_table.clearSelection()
        for row in range(self._site_table.rowCount()):
            item = self._site_table.item(row, 0)
            if item and str(item.data(Qt.ItemDataRole.UserRole) or "") == str(node_id or ""):
                self._site_table.selectRow(row)
                break
        self._site_table.blockSignals(False)

    def _on_canvas_node_clicked(self, node_id: str) -> None:
        self._selected_node_id = str(node_id or "")
        self._canvas.set_selected_node(self._selected_node_id)
        self._sync_table_selection(self._selected_node_id)
        self._refresh_detail_text()
        self._refresh_support_panel()
        self._update_action_buttons()

    def _on_table_selection_changed(self) -> None:
        rows = sorted({item.row() for item in self._site_table.selectedItems()})
        if not rows:
            return
        item = self._site_table.item(rows[0], 0)
        self._selected_node_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item else ""
        self._canvas.set_selected_node(self._selected_node_id)
        self._refresh_detail_text()
        self._refresh_support_panel()
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        node = self._selected_node()
        node_type = str(_value(node, "node_type", "")) if node is not None else ""
        self._jump_camera_btn.setEnabled(node_type in {"站点", "摄像头组"})
        self._jump_ticket_btn.setEnabled(node is not None)
        self._deep_jump_combo.setEnabled(node is not None)
        self._deep_jump_btn.setEnabled(node is not None)

    def _refresh_detail_text(self) -> None:
        node = self._selected_node()
        lines = [
            "多站点拓扑说明：",
            "- 区域节点聚合该区域下所有站点的风险、摄像头和工单情况。",
            "- 站点节点展示当前风险等级、摄像头数量和模型版本。",
            "- 摄像头组节点用于观察现场接入规模和稳定性状态。",
            "- 可按区域、风险和工单状态筛选，并从当前节点直接跳转到摄像头策略或运维闭环页。",
            "",
        ]
        if node is not None:
            node_type = str(_value(node, "node_type", "站点"))
            lines.extend(
                [
                    "当前节点详情：",
                    f"- 节点名称：{_value(node, 'label', '-')}",
                    f"- 节点类型：{node_type}",
                    f"- 所属区域：{_value(node, 'group_name', '-') or '未分组'}",
                    f"- 状态：{_value(node, 'status', '-')}",
                    f"- 风险分：{_risk_value(node):.1f}",
                    f"- 摄像头数量：{int(_value(node, 'camera_total', 0) or 0)}",
                    f"- 未闭环工单：{int(_value(node, 'open_ticket_total', 0) or 0)}",
                    f"- 模型版本：{Path(str(_value(node, 'model_path', '') or '')).name or '未配置'}",
                    "",
                ]
            )
            if node_type in {"站点", "摄像头组"}:
                lines.append("- 快捷联动：可直接跳转到 RTSP 流调度页继续查看摄像头策略。")
            if int(_value(node, "open_ticket_total", 0) or 0) > 0 or node_type in {"区域", "站点"}:
                lines.append("- 快捷联动：可直接跳转到运维闭环页查看当前工单和处置进度。")
        else:
            lines.extend(["当前节点详情：", "- 当前筛选下暂无可查看节点。"])
        lines.extend(
            [
                "",
                "最近报告：",
                f"- Markdown：{self._snapshot.markdown_path if self._snapshot else '暂无'}",
                f"- JSON：{self._snapshot.json_path if self._snapshot else '暂无'}",
                f"- 当前筛选：{self._current_group_filter() or '全部区域'} / {self._risk_combo.currentText()}",
            ]
        )
        self._detail_text.setPlainText("\n".join(lines))

    def _find_navigation_host(self):
        for widget in QApplication.topLevelWidgets():
            layout_manager = getattr(widget, "_layout_manager", None)
            if layout_manager and hasattr(layout_manager, "switch_page"):
                return widget, layout_manager
        return None, None

    def _build_navigation_context(self, node, *, target_page: str) -> dict:
        node_id = str(_value(node, "node_id", "") or "")
        node_type = str(_value(node, "node_type", "") or "")
        label = str(_value(node, "label", "") or "")
        site_id = ""
        site_name = label
        camera_label = ""
        if node_id.startswith("site_"):
            site_id = node_id.removeprefix("site_")
        elif node_id.startswith("camera_"):
            site_id = node_id.removeprefix("camera_")
            camera_label = label
            site_name = label.split(" 摄像头 x", 1)[0].strip() or label
        model_path = str(_value(node, "model_path", "") or "")
        return {
            "source_page": "multi_site_topology",
            "target_page": target_page,
            "node_id": node_id,
            "node_type": node_type,
            "source_label": label,
            "site_id": site_id,
            "site_name": site_name,
            "group_name": str(_value(node, "group_name", "") or ""),
            "camera_id": site_id if node_id.startswith("camera_") else "",
            "camera_label": camera_label,
            "ticket_hint": f"{label} 工单" if int(_value(node, "open_ticket_total", 0) or 0) else "",
            "reference_hint": model_path,
            "reference_path": model_path,
            "model_path": model_path,
            "preferred_path": model_path,
        }

    def _switch_page(self, page_id: str, context: dict | None = None) -> bool:
        host, layout_manager = self._find_navigation_host()
        if layout_manager is None:
            return False
        try:
            if context and hasattr(layout_manager, "switch_page_with_context"):
                layout_manager.switch_page_with_context(page_id, context)
            else:
                layout_manager.switch_page(page_id)
            if host is not None and hasattr(host, "nav_bar"):
                host.nav_bar.set_page(page_id)
            return True
        except Exception:
            return False

    def _jump_camera_policy(self) -> None:
        node = self._selected_node()
        if node is None:
            self._report_navigation_warning("请先选择一个站点或摄像头组节点。")
            return
        context = self._build_navigation_context(node, target_page="rtsp_manager")
        if self._switch_page("rtsp_manager", context):
            self._set_status(f"已从节点“{_value(node, 'label', '-') }”跳转到摄像头策略页。")
            ToastNotification.show_message("已跳转到摄像头策略页。", level="OK")
        else:
            self._report_navigation_warning("未找到摄像头策略页入口，请从导航栏手动打开。")

    def _jump_ticket_center(self) -> None:
        node = self._selected_node()
        if node is None:
            self._report_navigation_warning("请先选择一个拓扑节点。")
            return
        context = self._build_navigation_context(node, target_page="ops_closed_loop")
        if self._switch_page("ops_closed_loop", context):
            self._set_status(f"已从节点“{_value(node, 'label', '-') }”跳转到运维闭环页。")
            ToastNotification.show_message("已跳转到运维闭环页。", level="OK")
        else:
            self._report_navigation_warning("未找到运维闭环页入口，请从导航栏手动打开。")

    def _jump_deep_context_page(self) -> None:
        node = self._selected_node()
        if node is None:
            self._report_navigation_warning("请先选择一个拓扑节点。")
            return
        page_id = str(self._deep_jump_combo.currentData() or "")
        page_name = self._deep_jump_combo.currentText() or "目标页面"
        if not page_id:
            self._report_navigation_warning("请先选择要深链定位的目标页面。")
            return
        context = self._build_navigation_context(node, target_page=page_id)
        if self._switch_page(page_id, context):
            self._set_status(f"已从节点“{_value(node, 'label', '-') }”深链定位到{page_name}。")
            ToastNotification.show_message(f"已深链定位到{page_name}。", level="OK")
        else:
            self._report_navigation_warning(f"未找到{page_name}入口，请从导航栏手动打开。")

    def _refresh_page(self) -> None:
        try:
            self._snapshot = build_multi_site_topology_snapshot(project_root=self._project_root)
        except Exception as exc:
            self._report_action_error("生成多站点拓扑", exc, reset_view=True)
            return
        self._last_open_path = self._snapshot.markdown_path
        self._all_nodes = list(self._snapshot.nodes or [])
        self._node_map = {str(_value(node, "node_id", "")): node for node in self._all_nodes}
        self._summary_lbl.setText(
            f"拓扑快照：区域 {self._snapshot.group_count} 个，站点 {self._snapshot.site_count} 个，"
            f"摄像头 {self._snapshot.camera_total} 路，高风险站点 {self._snapshot.high_risk_count} 个。"
        )
        self._populate_group_filters()
        self._apply_filters()
        self._set_status(f"多站点拓扑快照已刷新：{self._snapshot.generated_at}")
        ToastNotification.show_message("多站点拓扑快照已生成。", level="OK")

    def _open_report(self) -> None:
        if not self._last_open_path:
            self._report_navigation_warning("暂无可打开的拓扑报告。")
            return
        path = Path(self._last_open_path)
        if not path.exists():
            message = "拓扑报告不存在，请重新生成。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开拓扑报告。", level="OK")
        else:
            message = "打开拓扑报告失败，请检查系统权限。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")


__all__ = ["MultiSiteTopologyPage"]
