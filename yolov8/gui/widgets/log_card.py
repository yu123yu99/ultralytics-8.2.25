#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
彩色训练日志滚动卡 (LogCard)

显示带颜色分级的日志消息（INFO / WARN / ERROR）。

新增：
  - 空状态引导 — 当日志为空时显示操作提示，首条日志写入后自动隐藏。
  - write_stream(text) — 处理流式 stdout 输出，支持 \\r 覆盖当前行（tqdm 进度条）。
"""
from __future__ import annotations

from collections import deque
import html as _html
from typing import ClassVar

from PySide6.QtCore    import Qt, QTimer
from PySide6.QtGui     import QTextCursor
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel,
    QTextEdit, QPushButton, QStackedWidget, QWidget
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


class LogCard(QFrame):
    """彩色日志滚动卡片组件（含空状态引导 + 流式 stdout 捕获）。"""

    _LEVEL_COLORS: ClassVar[dict[str, str]] = {
        "INFO":  "#9CA3AF",
        "WARN":  "#F59E0B",
        "ERROR": "#FF4444",
        "OK":    "#39FF14",
    }
    _MAX_LINES = 4000   # 超过此行数将自动修剪最旧的 20%

    def __init__(self, title: str = "运行日志", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(160)
        self._has_content = False
        self._line_count  = 0
        self._pending_entries = deque()
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        # 训练已切到子进程后，日志不再需要明显节流。
        # 这里改成事件循环级别的“尽快刷新”，既保留队列保护，
        # 又尽量恢复之前肉眼更流畅的快速滚动体验。
        self._flush_timer.setInterval(0)
        self._flush_timer.timeout.connect(self._flush_pending_entries)
        self._build_ui(title)

    def _build_ui(self, title: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(6)

        # 标题行
        title_row = QHBoxLayout()
        title_lbl = QLabel(title)
        title_lbl.setObjectName("CardTitle")
        title_row.addWidget(title_lbl)
        title_row.addStretch()

        btn_clear = QPushButton("清空")
        btn_clear.setObjectName("BtnSecondary")
        apply_action_button_metrics(btn_clear, min_width=54)
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.clicked.connect(self.clear)
        title_row.addWidget(btn_clear)
        root.addLayout(title_row)

        # ── QStackedWidget：0=空状态, 1=日志 ──
        self._stack = QStackedWidget()
        root.addWidget(self._stack, 1)

        # ── 空状态引导页（index 0）──
        empty_page = QWidget()
        empty_page.setStyleSheet("background: transparent;")
        ep_lay = QVBoxLayout(empty_page)
        ep_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ep_lay.setContentsMargins(14, 14, 14, 14)

        self._empty_panel = QFrame()
        self._empty_panel.setObjectName("LogEmptyPanel")
        self._empty_panel.setMaximumWidth(360)
        self._empty_panel.setStyleSheet(
            """
            QFrame#LogEmptyPanel {
                background: rgba(15, 23, 42, 0.58);
                border: 1px solid rgba(75, 85, 99, 0.50);
                border-radius: 8px;
            }
            """
        )
        panel_lay = QVBoxLayout(self._empty_panel)
        panel_lay.setContentsMargins(16, 14, 16, 14)
        panel_lay.setSpacing(8)
        panel_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._empty_badge = QLabel("待命")
        self._empty_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_badge.setStyleSheet(
            """
            color: #22D3EE;
            background: rgba(8, 145, 178, 0.16);
            border: 1px solid rgba(34, 211, 238, 0.28);
            border-radius: 8px;
            font-size: 10px;
            font-weight: 800;
            padding: 3px 9px;
            """
        )

        badge_row = QHBoxLayout()
        badge_row.setContentsMargins(0, 0, 0, 0)
        badge_row.addStretch(1)
        badge_row.addWidget(self._empty_badge)
        badge_row.addStretch(1)

        self._empty_title = QLabel("等待运行日志")
        self._empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_title.setStyleSheet(
            "color: #CBD5E1; font-size: 13px; font-weight: 700; "
            "background: transparent; border: none;"
        )

        self._empty_hint = QLabel("启动推理、训练或诊断任务后自动显示")
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setStyleSheet(
            "color: #64748B; font-size: 11px; "
            "background: transparent; border: none;"
        )

        level_row = QHBoxLayout()
        level_row.setContentsMargins(0, 2, 0, 0)
        level_row.setSpacing(6)
        self._empty_level_chips = []
        for level, color in (
            ("INFO", "#38BDF8"),
            ("WARN", "#F59E0B"),
            ("ERROR", "#FF6B6B"),
        ):
            chip = self._make_empty_level_chip(level, color)
            self._empty_level_chips.append(chip)
            level_row.addWidget(chip)

        panel_lay.addLayout(badge_row)
        panel_lay.addWidget(self._empty_title)
        panel_lay.addWidget(self._empty_hint)
        panel_lay.addLayout(level_row)
        ep_lay.addWidget(self._empty_panel, 0, Qt.AlignmentFlag.AlignCenter)

        self._stack.addWidget(empty_page)   # index 0

        # ── 日志文本框（index 1）──
        self._log_edit = QTextEdit()
        self._log_edit.setObjectName("LogTextEdit")
        self._log_edit.setReadOnly(True)
        self._log_edit.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self._stack.addWidget(self._log_edit)  # index 1

        # 默认显示空状态
        self._stack.setCurrentIndex(0)

    @staticmethod
    def _make_empty_level_chip(level: str, color: str) -> QLabel:
        chip = QLabel(level)
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chip.setStyleSheet(
            f"""
            color: {color};
            background: rgba(31, 41, 55, 0.74);
            border: 1px solid rgba(75, 85, 99, 0.70);
            border-radius: 7px;
            font-size: 10px;
            font-weight: 700;
            padding: 4px 7px;
            """
        )
        return chip

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _ensure_visible(self) -> None:
        """首次写入时切换到日志视图。"""
        if not self._has_content:
            self._has_content = True
            self._stack.setCurrentIndex(1)

    def _scroll_to_bottom(self) -> None:
        sb = self._log_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _trim_if_needed(self) -> None:
        """获最旧 20% 行，防止训练日志内存无限增长。"""
        if self._line_count <= self._MAX_LINES:
            return
        trim_lines = max(1, self._MAX_LINES // 5)   # 删除 20%
        cursor = self._log_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        for _ in range(trim_lines):
            cursor.movePosition(QTextCursor.MoveOperation.Down,
                                QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        self._line_count -= trim_lines

    def _schedule_flush(self) -> None:
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def _flush_pending_entries(self) -> None:
        if not self._pending_entries:
            return

        processed = 0
        while self._pending_entries and processed < 500:
            kind, payload = self._pending_entries.popleft()
            if kind == "append":
                message, level = payload
                self._append_now(message, level)
            else:
                self._write_stream_now(payload)
            processed += 1

        if self._pending_entries:
            self._flush_timer.start(0)

    def flush_now(self) -> None:
        """立即把当前排队日志刷到界面，适合训练启动这种需要立刻反馈的场景。"""
        self._flush_timer.stop()
        self._flush_pending_entries()

    # ------------------------------------------------------------------
    # 公有写入 API — 带级别标签的结构化日志
    # ------------------------------------------------------------------

    def append(self, message: str, level: str = "INFO") -> None:
        """
        追加一条结构化日志（带颜色 Badge）。

        Args:
            message: 日志正文。
            level:   日志级别，可选 INFO / WARN / ERROR / OK。
        """
        self._pending_entries.append(("append", (message, level)))
        self._schedule_flush()

    def _append_now(self, message: str, level: str = "INFO") -> None:
        self._ensure_visible()

        color = self._LEVEL_COLORS.get(level.upper(), "#9CA3AF")
        badge_color = {
            "INFO":  "#374151",
            "WARN":  "#78350F",
            "ERROR": "#7F1D1D",
            "OK":    "#14532D",
        }.get(level.upper(), "#374151")

        safe_msg = _html.escape(str(message))
        html = (
            f'<span style="background-color:{badge_color}; color:{color}; '
            f'font-size:11px; padding:0 3px;">&nbsp;{level.upper()}&nbsp;</span>'
            f'&nbsp;<span style="color:{color}; font-size:11px;">{safe_msg}</span><br>'
        )
        cursor = self._log_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertHtml(html)
        self._line_count += 1
        self._trim_if_needed()
        self._scroll_to_bottom()

    # ------------------------------------------------------------------
    # 公有写入 API — 流式 stdout 捕获（方案C）
    # ------------------------------------------------------------------

    def write_stream(self, text: str) -> None:
        """
        处理捕获自 stdout/stderr 的流式文本，支持 \\r 覆盖当前行。

        · 普通文本（含 \\n）：追加新行，颜色 #9CA3AF。
        · 含 \\r 的文本（tqdm 进度条）：删除当前最后一行后替换，颜色 #6B7280。
        · 空文本：忽略。
        """
        if not text:
            return
        self._pending_entries.append(("stream", text))
        self._schedule_flush()

    def _write_stream_now(self, text: str) -> None:
        if not text:
            return
        self._ensure_visible()

        # 将文本按 \r\n 拆分，区分"覆盖"与"新行"
        # 策略：按 \r 分割后，除最后一段外，每段都表示"覆盖再换行"；
        #        最后一段如果不含 \n 结尾则表示"就地更新"。
        parts = text.split("\r")

        cursor = self._log_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)

        for idx, part in enumerate(parts):
            is_overwrite = (idx > 0)  # \r 之后的段落需要覆盖当前行

            if is_overwrite:
                # 移动到行首，选中整行，删除
                cursor.movePosition(QTextCursor.MoveOperation.StartOfLine)
                cursor.movePosition(
                    QTextCursor.MoveOperation.EndOfLine,
                    QTextCursor.MoveMode.KeepAnchor
                )
                cursor.removeSelectedText()

            if part:
                # 去掉尾部换行，防止重复空行
                lines = part.split("\n")
                for li, line in enumerate(lines):
                    safe_line = _html.escape(line)
                    color = "#6B7280" if is_overwrite else "#9CA3AF"
                    if safe_line:
                        cursor.insertHtml(
                            f'<span style="color:{color}; font-size:11px;'
                            f' font-family:\'Cascadia Code\',\'Consolas\',\'Courier New\';">'
                            f'{safe_line}</span>'
                        )
                    # 在段落内，每个 \n 对应换行（最后一个不加）
                    if li < len(lines) - 1:
                        cursor.insertText("\n")

        self._log_edit.setTextCursor(cursor)
        # 统计本次写入增加的换行数，更新行数计数器
        added_lines = text.count("\n") + (1 if not text.endswith("\n") and text.strip() else 0)
        self._line_count = max(0, self._line_count + added_lines)
        self._trim_if_needed()
        self._scroll_to_bottom()

    # ------------------------------------------------------------------
    # 清空
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """清空所有日志，并恢复空状态引导。"""
        self._flush_timer.stop()
        self._pending_entries.clear()
        self._log_edit.clear()
        self._has_content = False
        self._line_count  = 0
        self._stack.setCurrentIndex(0)
