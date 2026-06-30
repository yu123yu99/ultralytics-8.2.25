#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快捷键速查面板 (ShortcutPanel)

按 ? 键唤出，再按 ? / Esc 关闭。
覆盖在主窗口中央，半透明深色卡片风格，列出所有全局快捷键。
"""
from __future__ import annotations

from PySide6.QtCore    import Qt, QPropertyAnimation, QEasingCurve
from PySide6.QtGui     import QKeySequence
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel,
    QGridLayout, QPushButton, QGraphicsOpacityEffect, QWidget
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


class ShortcutPanel(QFrame):
    """
    全局快捷键速查卡片。

    · 固定宽度居中显示在父容器上方。
    · 按 ? 或 Esc 关闭（由父窗口 connecte 快捷键触发 toggle()）。
    """

    # 快捷键列表：(按键描述, 功能说明)
    _SHORTCUTS: list[tuple[str, str]] = [
        ("Space",    "开始 / 停止推理"),
        ("F  /  F11","全屏 / 退出全屏"),
        ("S",        "截取当前帧并保存"),
        ("Ctrl + I", "图像检测入口"),
        ("Ctrl + V", "视频分析入口"),
        ("Ctrl + S", "实时推流入口"),
        ("Ctrl + B", "批量推理入口"),
        ("Ctrl + T", "模型训练入口"),
        ("Ctrl + E", "效能评估入口"),
        ("Ctrl+Shift+E", "导出检测结果 (CSV/JSON)"),
        ("Ctrl + R", "清空运行日志"),
        ("Ctrl + W", "录制视频 开始 / 停止"),
        ("Ctrl + K", "全局搜索与快速跳转"),
        ("?",        "显示 / 隐藏本快捷键面板"),
        ("Esc",      "关闭快捷键面板 / 全屏"),
    ]

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("ShortcutPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(
            "QFrame#ShortcutPanel {"
            "  background: rgba(10, 14, 26, 0.92);"
            "  border: 1px solid rgba(0,229,255,0.18);"
            "  border-radius: 12px;"
            "}"
        )
        self.setVisible(False)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # 标题行
        title_row = QHBoxLayout()
        title = QLabel("⌨  快捷键速查")
        title.setStyleSheet(
            "color: #00E5FF; font-size: 14px; font-weight: 700; letter-spacing: 1px;"
        )
        title_row.addWidget(title)
        title_row.addStretch()

        close_btn = QPushButton("✕")
        close_btn.setObjectName("ShortcutPanelCloseBtn")
        close_btn.setToolTip("关闭快捷键面板")
        apply_action_button_metrics(close_btn, fixed_width=32)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet(
            "QPushButton { color:#4B5563; background:transparent; border:none; font-size:14px; }"
            "QPushButton:hover { color:#E5E7EB; }"
        )
        close_btn.clicked.connect(self.hide_panel)
        title_row.addWidget(close_btn)
        root.addLayout(title_row)

        # 分隔线
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: rgba(0,229,255,0.1);")
        root.addWidget(sep)

        # 快捷键网格（2 列）
        grid = QGridLayout()
        grid.setSpacing(8)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 2)

        for i, (key, desc) in enumerate(self._SHORTCUTS):
            row    = i // 2
            c_base = (i % 2) * 2   # 0 或 2

            key_lbl = QLabel(key)
            key_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            key_lbl.setStyleSheet(
                "color: #00E5FF;"
                "background: rgba(0,229,255,0.08);"
                "border: 1px solid rgba(0,229,255,0.18);"
                "border-radius: 4px;"
            "font-family: 'Cascadia Code', 'Consolas', 'Courier New';"
                "font-size: 11px;"
                "padding: 2px 6px;"
            )
            desc_lbl = QLabel(desc)
            desc_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")

            grid.addWidget(key_lbl,  row, c_base)
            grid.addWidget(desc_lbl, row, c_base + 1)

        root.addLayout(grid)

        # 底部提示
        footer = QLabel("按 ? 或 Esc 关闭")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet("color: #374151; font-size: 10px;")
        root.addWidget(footer)

    # ------------------------------------------------------------------

    def toggle(self) -> None:
        """切换显示/隐藏。"""
        if self.isVisible():
            self.hide_panel()
        else:
            self.show_panel()

    def show_panel(self) -> None:
        """在父控件中央显示，配合淡入动画。"""
        # [稳定性] 确保之前的动画已停止，防止 resume 警告
        if hasattr(self, "_anim") and self._anim and self._anim.state() != QPropertyAnimation.State.Stopped:
            self._anim.stop()

        parent = self.parentWidget()
        if parent:
            pw, ph = parent.width(), parent.height()
            w, h   = min(620, pw - 60), min(380, ph - 60)
            self.setGeometry((pw - w) // 2, (ph - h) // 2, w, h)

        self.setVisible(True)
        self.raise_()

        effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity")
        anim.setDuration(150)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(lambda: self.setGraphicsEffect(None))
        anim.start()
        self._anim = anim

    def hide_panel(self) -> None:
        """隐藏面板。"""
        self.setVisible(False)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Question):
            self.hide_panel()
        super().keyPressEvent(event)
