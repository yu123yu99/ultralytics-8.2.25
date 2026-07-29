#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-site batch task center page facade."""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.multi_site_batch_tasks_page_actions import install_multi_site_batch_tasks_page_actions
from yolov8.gui.widgets.multi_site_batch_tasks_page_refresh import install_multi_site_batch_tasks_page_refresh
from yolov8.gui.widgets.multi_site_batch_tasks_page_sections import install_multi_site_batch_tasks_page_sections
from yolov8.gui.widgets.multi_site_batch_tasks_page_state import install_multi_site_batch_tasks_page_state
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    build_multi_site_ops_overview,
    delete_multi_site_batch_schedule,
    execute_multi_site_batch_task,
    list_multi_site_batch_queue_items,
    list_multi_site_batch_schedules,
    list_multi_site_batch_tasks,
    list_multi_site_registry_groups,
    list_multi_site_registry_sites,
    pause_multi_site_batch_queue_item,
    resume_multi_site_batch_queue_item,
    run_multi_site_batch_scheduler_cycle,
    save_multi_site_batch_schedule,
)
from yolov8.utils.yolo_family_adapter import build_model_profile


class MultiSiteBatchTasksPage(QWidget):
    """Run batch tasks by site group or selected sites, with schedule and queue views."""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._project_root = Path(project_root).resolve() if project_root else None
        self._sites = []
        self._overview_map = {}
        self._tasks = []
        self._schedules = []
        self._queue_items = []
        self._last_open_path = ""
        self._build_ui()
        self._scheduler_timer = QTimer(self)
        self._scheduler_timer.setInterval(60 * 1000)
        self._scheduler_timer.timeout.connect(self._on_scheduler_timer)
        self._scheduler_timer.start()
        self._refresh_page()

    def closeEvent(self, event) -> None:
        timer = getattr(self, "_scheduler_timer", None)
        if timer is not None:
            timer.stop()
        super().closeEvent(event)


install_multi_site_batch_tasks_page_sections(MultiSiteBatchTasksPage)
install_multi_site_batch_tasks_page_state(MultiSiteBatchTasksPage)
install_multi_site_batch_tasks_page_refresh(MultiSiteBatchTasksPage)
install_multi_site_batch_tasks_page_actions(MultiSiteBatchTasksPage)


__all__ = ["MultiSiteBatchTasksPage"]
