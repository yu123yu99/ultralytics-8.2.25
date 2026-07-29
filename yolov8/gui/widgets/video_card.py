#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频流显示卡 (VideoCard)

职责：在暗黑主题卡片容器内嵌入 QLabel，接收 QPixmap 信号并自适应缩放显示。
特性：
  · 无信号时：带脉冲动画的占位界面（摄像头图标 + 提示文字）
  · 推理中时：上方叠加科技感 HUD 层（四角扫描框 + 帧号 + 目标计数）
"""
from __future__ import annotations

import datetime

from PySide6.QtCore    import Qt, Signal, QPropertyAnimation, QEasingCurve, QPointF, QSize, QByteArray
from PySide6.QtGui     import QImage, QPainter, QPen, QColor, QPixmap, QIcon
from PySide6.QtSvg     import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout,
    QLabel, QSizePolicy, QPushButton, QGraphicsOpacityEffect, QWidget
)
from yolov8.gui.utils.font_manager import make_mono_font
from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


# ─── SVG 图标常量（stroke=currentColor 占位符）────────────────────────────
_SVG_CAMERA = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
     stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M23 19a2 2 0 01-2 2H3a2 2 0 01-2-2V8a2 2 0 012-2h4l2-3h6l2 3h4a2 2 0 012 2z"/>
  <circle cx="12" cy="13" r="4"/>
</svg>"""

_SVG_FULLSCREEN = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
     stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M8 3H5a2 2 0 00-2 2v3M21 8V5a2 2 0 00-2-2h-3
           M3 16v3a2 2 0 002 2h3M16 21h3a2 2 0 002-2v-3"/>
</svg>"""


def _make_svg_icon(svg_str: str, color: str = "#9CA3AF", size: int = 14) -> QIcon:
    """将 SVG 字符串渲染为指定颜色的 QIcon。"""
    svg_data = svg_str.replace("currentColor", color).encode()
    renderer = QSvgRenderer(QByteArray(svg_data))
    px = QPixmap(size, size)
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    renderer.render(p)
    p.end()
    return QIcon(px)


class _HudOverlay(QWidget):
    """
    HUD 科技叠加层。

    叠加在视频 QLabel 上方，绘制：
      · 四角 L 形扫描框（细线青绿）
      · 左下：时间戳 + 帧序号
      · 右上：OBJ: 目标计数
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._count: int   = 0
        self._frame_no: int = 0

    def update_info(self, count: int) -> None:
        self._count    = count
        self._frame_no += 1
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h   = self.width(), self.height()
        margin = 12
        arm    = 18   # L 形角臂长

        cyan = QColor(0, 229, 255, 160)
        pen  = QPen(cyan)
        pen.setWidthF(1.5)
        painter.setPen(pen)

        # 四角 L 形扫描框
        corners = [(margin, margin), (w - margin, margin),
                   (w - margin, h - margin), (margin, h - margin)]
        dirs    = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        for (cx, cy), (dx, dy) in zip(corners, dirs, strict=True):
            painter.drawLine(QPointF(cx, cy), QPointF(cx + dx * arm, cy))
            painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * arm))

        # 字体（等宽）
        # 避免使用无参 QFont() 产生 pointSize=-1 的默认字体，
        # 某些 Windows/Qt 组合下会在启动阶段触发 setPointSize 警告。
        font = make_mono_font(10)
        font.setPixelSize(11)
        painter.setFont(font)
        fm = painter.fontMetrics()

        # 左下：时间戳 + 帧序号
        ts   = datetime.datetime.now().strftime("%H:%M:%S")
        info = f"TS {ts}   F#{self._frame_no:06d}"
        painter.setPen(QColor(0, 229, 255, 120))
        painter.drawText(margin + 2, h - margin - 4, info)

        # 右上：目标计数
        count_text = f"OBJ: {self._count:03d}"
        tw = fm.horizontalAdvance(count_text)
        dot_color = QColor(57, 255, 20, 220) if self._count > 0 else QColor(0, 229, 255, 80)
        painter.setPen(dot_color)
        painter.drawText(w - margin - tw - 2, margin + arm + 14, count_text)

        painter.end()


class VideoCard(QFrame):
    """
    视频流显示卡片。

    Signals:
        double_clicked  (): 用户双击卡片时发出（触发全屏）。
        screenshot_requested (): 用户点击截图按钮时发出。
        fullscreen_requested (): 用户点击全屏按钮或双击时发出。
    """

    double_clicked       = Signal()
    screenshot_requested = Signal()
    fullscreen_requested = Signal()

    def __init__(self, title: str = "实时推理画面", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._config = GUIConfigManager()
        self._current_pixmap: QPixmap | None = None
        self._pulse_anim: QPropertyAnimation | None = None
        self._build_ui(title)

    def _build_ui(self, title: str) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        # 标题行
        title_bar = QHBoxLayout()
        title_bar.setSpacing(4)
        lbl = QLabel(title)
        lbl.setObjectName("CardTitleAccent")
        title_bar.addWidget(lbl)
        title_bar.addStretch()

        gray_color = self._config.get("gui.theme_colors.icon_gray_color", "#9CA3AF")
        accent_color = self._config.get("gui.theme_colors.accent_color", "#22D3EE")

        self._btn_shot = QPushButton()
        self._btn_shot.setIcon(_make_svg_icon(_SVG_CAMERA, gray_color, 14))
        self._btn_shot.setIconSize(QSize(14, 14))
        self._btn_shot.setToolTip("截取当前帧 (快捷键: S)")
        self._btn_shot.setAccessibleName("保存当前帧")
        apply_action_button_metrics(self._btn_shot, fixed_width=34)
        self._btn_shot.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_shot.setObjectName("BtnSecondary")
        self._btn_shot.clicked.connect(self.screenshot_requested.emit)
        title_bar.addWidget(self._btn_shot)

        self._btn_full = QPushButton()
        self._btn_full.setIcon(_make_svg_icon(_SVG_FULLSCREEN, gray_color, 14))
        self._btn_full.setIconSize(QSize(14, 14))
        self._btn_full.setToolTip("全屏显示 (快捷键: F / 双击画面)")
        self._btn_full.setAccessibleName("全屏显示")
        apply_action_button_metrics(self._btn_full, fixed_width=34)
        self._btn_full.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_full.setObjectName("BtnSecondary")
        self._btn_full.clicked.connect(self.fullscreen_requested.emit)
        title_bar.addWidget(self._btn_full)

        layout.addLayout(title_bar)

        # 视频显示区
        self._display = QLabel()
        self._display.setObjectName("VideoDisplay")
        self._display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._display.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._display)

        # 占位界面
        self._placeholder = QFrame(self._display)
        self._placeholder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._placeholder.setObjectName("VideoPlaceholder")
        ph_layout = QVBoxLayout(self._placeholder)
        ph_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ph_layout.setContentsMargins(20, 20, 20, 20)

        self._ph_panel = QFrame()
        self._ph_panel.setObjectName("VideoEmptyPanel")
        self._ph_panel.setMaximumWidth(430)
        ph_panel_layout = QVBoxLayout(self._ph_panel)
        ph_panel_layout.setContentsMargins(24, 22, 24, 20)
        ph_panel_layout.setSpacing(12)
        ph_panel_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._ph_icon = QLabel()
        self._ph_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ph_icon.setPixmap(
            _make_svg_icon(_SVG_CAMERA, accent_color, 54).pixmap(QSize(54, 54))
        )
        self._ph_icon.setObjectName("VideoEmptyIcon")

        self._ph_badge = QLabel("READY")
        self._ph_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ph_badge.setObjectName("VideoEmptyBadge")

        badge_row = QHBoxLayout()
        badge_row.setContentsMargins(0, 0, 0, 0)
        badge_row.addStretch(1)
        badge_row.addWidget(self._ph_badge)
        badge_row.addStretch(1)

        self._ph_title = QLabel("准备好开始实时推理")
        self._ph_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ph_title.setWordWrap(True)
        self._ph_title.setObjectName("VideoEmptyTitle")

        self._ph_hint = QLabel("选择模型和视频源后，点击右上角「开始」")
        self._ph_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ph_hint.setWordWrap(True)
        self._ph_hint.setObjectName("VideoEmptyHint")

        steps_row = QHBoxLayout()
        steps_row.setContentsMargins(0, 4, 0, 0)
        steps_row.setSpacing(8)
        self._ph_step_labels = []
        for index, text in (
            ("1", "选择模型"),
            ("2", "选择视频源"),
            ("3", "开始推理"),
        ):
            step_chip, label = self._create_empty_step_chip(index, text)
            self._ph_step_labels.append(label)
            steps_row.addWidget(step_chip, 1)

        self._ph_shortcut_hint = QLabel("双击画面可全屏查看，S 可保存当前画面")
        self._ph_shortcut_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ph_shortcut_hint.setWordWrap(True)
        self._ph_shortcut_hint.setObjectName("VideoEmptyShortcutHint")

        ph_panel_layout.addWidget(self._ph_icon)
        ph_panel_layout.addLayout(badge_row)
        ph_panel_layout.addWidget(self._ph_title)
        ph_panel_layout.addWidget(self._ph_hint)
        ph_panel_layout.addLayout(steps_row)
        ph_panel_layout.addWidget(self._ph_shortcut_hint)

        ph_layout.addWidget(self._ph_panel, 0, Qt.AlignmentFlag.AlignCenter)

        # 占位脉冲动画
        opacity_effect = QGraphicsOpacityEffect(self._ph_icon)
        self._ph_icon.setGraphicsEffect(opacity_effect)
        self._pulse_anim = QPropertyAnimation(opacity_effect, b"opacity")
        self._pulse_anim.setDuration(2000)
        self._pulse_anim.setStartValue(0.35)
        self._pulse_anim.setEndValue(1.0)
        self._pulse_anim.setEasingCurve(QEasingCurve.Type.SineCurve)
        self._pulse_anim.setLoopCount(-1)
        self._pulse_anim.start()

        # HUD 叠加层（默认隐藏，有视频时显示）
        self._hud = _HudOverlay(self._display)
        self._hud.setVisible(False)

    def _create_empty_step_chip(self, index: str, text: str) -> tuple[QFrame, QLabel]:
        chip = QFrame()
        chip.setObjectName("VideoEmptyStepChip")
        chip_layout = QHBoxLayout(chip)
        chip_layout.setContentsMargins(8, 7, 8, 7)
        chip_layout.setSpacing(6)

        number = QLabel(index)
        number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        number.setFixedSize(18, 18)
        number.setObjectName("VideoEmptyStepNumber")

        label = QLabel(text)
        label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        label.setObjectName("VideoEmptyStepLabel")

        chip_layout.addWidget(number)
        chip_layout.addWidget(label)
        return chip, label

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_overlay_geometry()

    def _sync_overlay_geometry(self) -> None:
        geom = self._display.rect()
        if hasattr(self, "_placeholder"):
            self._placeholder.setGeometry(geom)
        if hasattr(self, "_hud"):
            self._hud.setGeometry(geom)

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    def update_frame(self, frame: QImage | QPixmap) -> None:
        """更新显示帧，隐藏占位层，显示 HUD 层。"""
        pixmap = QPixmap.fromImage(frame) if isinstance(frame, QImage) else frame
        if pixmap is None or pixmap.isNull():
            return
        # 第一帧到达时切换到推理模式
        if not self._placeholder.isHidden():
            self._placeholder.setVisible(False)
            if self._pulse_anim:
                self._pulse_anim.pause()
        self._sync_overlay_geometry()
        self._hud.setVisible(True)
        self._current_pixmap = pixmap
        scaled = pixmap.scaled(
            self._display.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._display.setPixmap(scaled)

    def update_hud(self, count: int) -> None:
        """更新 HUD 目标计数（由 stats_updated 信号驱动）。"""
        if self._hud.isVisible():
            self._hud.update_info(count)

    def current_pixmap(self) -> QPixmap | None:
        return self._current_pixmap

    def clear(self) -> None:
        """清空显示，还原占位界面，隐藏 HUD。"""
        self._current_pixmap = None
        self._display.clear()
        self._hud.setVisible(False)
        self._sync_overlay_geometry()
        self._placeholder.setVisible(True)
        if self._pulse_anim:
            self._pulse_anim.resume()

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit()
        self.fullscreen_requested.emit()
        super().mouseDoubleClickEvent(event)
