#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统托盘管理器 (TrayManager)

将应用程序最小化到系统托盘，右键托盘图标弹出操作菜单。
"""
from __future__ import annotations

import logging
from typing import Callable

from PySide6.QtCore    import QObject, Signal
from PySide6.QtGui     import QIcon, QPixmap, QColor, QPainter
from PySide6.QtWidgets import QSystemTrayIcon, QMenu

logger = logging.getLogger(__name__)


class TrayManager(QObject):
    """
    系统托盘管理器。

    Signals:
        start_requested  (): 菜单点击「开始推理」。
        stop_requested   (): 菜单点击「停止推理」。
        screenshot_requested (): 菜单点击「截图」。
        show_window      (): 需要恢复主窗口。
        quit_requested   (): 点击「退出」。
    """

    start_requested      = Signal()
    stop_requested       = Signal()
    screenshot_requested = Signal()
    show_window          = Signal()
    quit_requested       = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._tray: QSystemTrayIcon | None = None
        self._menu: QMenu | None = None
        self._act_toggle = None
        self._running = False

        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.warning("TrayManager: 当前系统不支持系统托盘。")
            return

        self._tray = QSystemTrayIcon(self._make_icon(), parent)
        self._tray.setToolTip("YOLO 视觉中枢")
        self._tray.activated.connect(self._on_tray_activated)
        self._build_menu()
        self._tray.show()
        logger.info("TrayManager: 系统托盘已启动。")

    # ------------------------------------------------------------------
    # 界面构建
    # ------------------------------------------------------------------

    @staticmethod
    def _make_icon() -> QIcon:
        """生成一个带 YOLO 文字的纯色小图标（无需外部图片文件）。"""
        px = QPixmap(32, 32)
        px.fill(QColor("#080B14"))
        painter = QPainter(px)
        painter.setPen(QColor("#00E5FF"))
        painter.drawText(px.rect(), 0x84, "Y")  # 居中绘制 Y
        painter.end()
        return QIcon(px)

    def _build_menu(self) -> None:
        menu = QMenu()
        self._menu = menu
        menu.setStyleSheet(
            "QMenu { background-color: #111827; color: #E5E7EB; border: 1px solid #374151; }"
            "QMenu::item:selected { background-color: #1F2937; color: #00E5FF; }"
        )

        act_show      = menu.addAction("🖥  显示主界面")
        menu.addSeparator()
        self._act_toggle = menu.addAction("开始推理")
        act_shot      = menu.addAction("📷  截图")
        menu.addSeparator()
        act_quit      = menu.addAction("✕  退出")

        act_show.triggered.connect(self.show_window.emit)
        self._act_toggle.triggered.connect(self._on_toggle)
        act_shot.triggered.connect(self.screenshot_requested.emit)
        act_quit.triggered.connect(self._on_quit)

        if self._tray:
            self._tray.setContextMenu(menu)

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    def set_running(self, running: bool) -> None:
        """同步推理状态以更新托盘菜单文字。"""
        self._running = running
        if self._act_toggle:
            self._act_toggle.setText("停止推理" if running else "开始推理")

    def notify(self, title: str, message: str) -> None:
        """弹出系统托盘气泡通知。"""
        if self._tray:
            self._tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 3000)

    def hide_to_tray(self, window) -> None:
        """将主窗口隐藏到系统托盘并显示气泡。"""
        window.hide()
        self.notify("YOLO 视觉中枢", "程序已最小化到系统托盘，双击图标恢复界面。")

    def hide(self) -> None:
        """隐藏系统托盘图标（应用退出时调用）。"""
        if self._tray:
            self._tray.hide()

    def shutdown(self) -> None:
        """完整释放系统托盘资源，避免窗口反复创建/关闭时遗留 native 对象。"""
        tray = self._tray
        if tray is not None:
            try:
                tray.activated.disconnect(self._on_tray_activated)
            except (RuntimeError, TypeError):
                pass
            try:
                tray.hide()
                tray.setContextMenu(None)
                tray.setParent(None)
                tray.deleteLater()
            except RuntimeError as exc:
                logger.debug("系统托盘对象释放时已失效: %s", exc)

        menu = self._menu
        if menu is not None:
            try:
                menu.deleteLater()
            except RuntimeError as exc:
                logger.debug("托盘菜单释放时已失效: %s", exc)

        self._tray = None
        self._menu = None
        self._act_toggle = None

    # ------------------------------------------------------------------
    # 槽
    # ------------------------------------------------------------------

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.show_window.emit()

    def _on_toggle(self) -> None:
        if self._running:
            self.stop_requested.emit()
        else:
            self.start_requested.emit()

    def _on_quit(self) -> None:
        self.quit_requested.emit()
