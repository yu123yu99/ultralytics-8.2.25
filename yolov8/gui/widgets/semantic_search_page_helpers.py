#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper classes extracted from SemanticSearchPage."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

_BG_PRIMARY   = "#0A0E1A"
_BG_CARD      = "#0F1629"
_BG_SURFACE   = "#131B2E"
_BORDER       = "#1A2035"
_CYAN         = "#00E5FF"
_TEXT_MUTED   = "#6B7280"
_TEXT_DIM     = "#374151"
_SUCCESS      = "#10B981"
_WARN         = "#F59E0B"

class _SearchWorker(QObject):
    """后台执行语义检索，防止 UI 阻塞。"""
    results_ready = Signal(list)   # List[Dict]
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, query_text: str, top_k: int, engine) -> None:
        super().__init__()
        self._query  = query_text
        self._top_k  = top_k
        self._engine = engine

    def run(self) -> None:
        try:
            results = self._engine.search_by_query(self._query, top_k=self._top_k)
            self.results_ready.emit(results)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.finished.emit()


class _IndexWorker(QObject):
    """后台批量索引目录内所有图片。"""
    progress = Signal(int, int)    # (done, total)
    finished = Signal(int)         # 成功数量
    error_occurred = Signal(str)

    def __init__(self, directory: str, engine) -> None:
        super().__init__()
        self._dir    = directory
        self._engine = engine

    def run(self) -> None:
        try:
            count = self._engine.rebuild_index_from_dir(self._dir)
            self.finished.emit(count)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


# ── 检索结果卡片 ─────────────────────────────────────────────────────────────

class _ResultCard(QFrame):
    """单张检索结果的可视化卡片：缩略图 + 相似度 + 描述标签。"""

    _CARD_W = 180
    _CARD_H = 200

    def __init__(self, result: Dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SearchResultCard")
        self.setFixedSize(self._CARD_W, self._CARD_H)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(f"""
            QFrame#SearchResultCard {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
            QFrame#SearchResultCard:hover {{
                border: 1px solid {_CYAN};
                background: {_BG_CARD};
            }}
        """)
        self._build(result)
        self._apply_entry_anim()

    def _build(self, r: Dict[str, Any]) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 缩略图区域
        thumb = QLabel()
        thumb.setFixedSize(self._CARD_W - 16, 110)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet(f"""
            QLabel {{
                background: {_BG_PRIMARY};
                border-radius: 6px;
                color: {_TEXT_DIM};
                font-size: 11px;
            }}
        """)
        source = r.get("source_path", "")
        if source and Path(source).exists():
            pix = QPixmap(source)
            if not pix.isNull():
                thumb.setPixmap(
                    pix.scaled(thumb.size(), Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
                )
            else:
                thumb.setText("无法加载图片")
        else:
            thumb.setText(f"ID: {r.get('image_id','?')}\n(无本地路径)")
        layout.addWidget(thumb)

        # 相似度标签
        score = r.get("score", 0.0)
        score_color = _SUCCESS if score > 0.7 else (_WARN if score > 0.4 else _TEXT_MUTED)
        score_lbl = QLabel(f"相似度  {score:.2%}")
        score_lbl.setStyleSheet(
            f"color: {score_color}; font-size: 11px; font-weight: 600;"
        )
        layout.addWidget(score_lbl)

        # 描述标签（截断）
        desc = r.get("logic_description", "")
        if len(desc) > 40:
            desc = desc[:37] + "…"
        desc_lbl = QLabel(desc or r.get("image_id", "未知帧"))
        desc_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px;")
        desc_lbl.setWordWrap(True)
        layout.addWidget(desc_lbl)

    def _apply_entry_anim(self) -> None:
        from PySide6.QtWidgets import QGraphicsOpacityEffect
        effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(300)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.start()
        anim.finished.connect(lambda: self.setGraphicsEffect(None))
        self._anim = anim


# ── 主页面 ───────────────────────────────────────────────────────────────────

__all__ = ["_IndexWorker", "_ResultCard", "_SearchWorker"]
