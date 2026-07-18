#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统托盘管理器 (TrayManager)

将应用程序最小化到系统托盘，右键托盘图标弹出操作菜单。
"""
from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore    import QObject, Signal, Qt
from PySide6.QtGui     import QIcon, QPixmap, QColor, QPainter
from PySide6.QtWidgets import QSystemTrayIcon, QMenu
from yolov8.config.config_utils import GUIConfigManager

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

    def __init__(self, parent=None, *, config: Any | None = None) -> None:
        super().__init__(parent)
        self._config = config or GUIConfigManager()
        self._icon_palette = self._load_icon_palette()
        self._notification_duration_ms = int(
            self._require_config("gui.defaults.tray.notification_duration_ms")
        )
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

    def _require_config(self, key: str):
        value = self._config.get(key, None)
        if value is None:
            raise KeyError(f"Missing GUI config: {key}")
        return value

    def _load_icon_palette(self) -> dict[str, str]:
        theme_name = str(self._config.get_theme()).lower()
        if theme_name not in {"dark", "light"}:
            raise ValueError(f"Unsupported tray theme: {theme_name}")
        return {
            "background": str(self._require_config(f"gui.tray.{theme_name}.icon_background")),
            "foreground": str(self._require_config(f"gui.tray.{theme_name}.icon_foreground")),
        }

    def _make_icon(self) -> QIcon:
        """生成一个带 YOLO 文字的纯色小图标（无需外部图片文件）。"""
        px = QPixmap(32, 32)
        px.fill(QColor(self._icon_palette["background"]))
        painter = QPainter(px)
        painter.setPen(QColor(self._icon_palette["foreground"]))
        painter.drawText(px.rect(), Qt.AlignmentFlag.AlignCenter, "Y")
        painter.end()
        return QIcon(px)

    def _build_menu(self) -> None:
        menu = QMenu()
        menu.setObjectName("TrayMenu")
        self._menu = menu

        act_show      = menu.addAction("显示主界面")
        menu.addSeparator()
        self._act_toggle = menu.addAction("开始推理")
        act_shot      = menu.addAction("截图")
        menu.addSeparator()
        act_quit      = menu.addAction("退出")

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
            self._tray.showMessage(
                title,
                message,
                QSystemTrayIcon.MessageIcon.Information,
                self._notification_duration_ms,
            )

    def hide_to_tray(self, window) -> bool:
        """将主窗口隐藏到系统托盘并显示气泡。"""
        if self._tray is None:
            logger.warning("系统托盘不可用，保留主窗口显示。")
            return False
        window.hide()
        self.notify("YOLO 视觉中枢", "程序已最小化到系统托盘，双击图标恢复界面。")
        return True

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
        self._running = False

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
