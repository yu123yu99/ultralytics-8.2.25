#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全息语义检索页面 (SemanticSearchPage)。

功能：
  - 选择图像目录并建立语义索引
  - 输入自然语言查询并返回相似图像
  - 展示检索结果、相似度和路径信息
  - 后台线程执行索引与检索，避免阻塞 GUI
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.semantic_search_page_helpers import (
    _IndexWorker,
    _ResultCard,
    _SearchWorker,
)
from yolov8.gui.widgets.semantic_search_page_sections import (
    install_semantic_search_page_sections,
)


logger = logging.getLogger(__name__)

# 视觉常量
_BG_PRIMARY   = "#0A0E1A"
_BG_CARD      = "#0F1629"
_BG_SURFACE   = "#131B2E"
_BORDER       = "#1A2035"
_CYAN         = "#00E5FF"
_CYAN_DIM     = "rgba(0,229,255,0.15)"
_CYAN_MUTED   = "rgba(0,229,255,0.06)"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED   = "#6B7280"
_TEXT_DIM     = "#374151"
_SUCCESS      = "#10B981"
_WARN         = "#F59E0B"
_ERROR        = "#EF4444"

class SemanticSearchPage(QWidget):
    """
    全息语义检索面板主视图。

    向主窗口暴露的信号：
      (无 — 自闭环页面，检索结果展示在页面内部)
    """

    # 每次检索返回结果数上限
    _DEFAULT_TOP_K = 12

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._engine      = None      # 惰性加载 SemanticSearchEngine
        self._search_thread: Optional[QThread] = None
        self._index_thread: Optional[QThread]  = None
        self._result_cards: List[_ResultCard]  = []
        self._setup_ui()
        self._load_engine_async()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # ── 页面标题 ──────────────────────────────────────────────────
        header = self._make_header()
        root.addWidget(header)

        # ── 主内容区（左侧控制 + 右侧结果）──────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(4)
        splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")

        # 左：控制面板
        ctrl_panel = self._make_control_panel()
        splitter.addWidget(ctrl_panel)

        # 右：结果展示区
        result_area = self._make_result_area()
        splitter.addWidget(result_area)

        splitter.setSizes([280, 900])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        # ── 状态栏 ────────────────────────────────────────────────────
        self._status_bar = self._make_status_bar()
        root.addWidget(self._status_bar)

    def _make_header(self) -> QWidget:
        w = QWidget()
        w.setStyleSheet(f"""
            QWidget {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """)
        h = QHBoxLayout(w)
        h.setContentsMargins(16, 12, 16, 12)
        h.setSpacing(12)

        # 图标
        icon_lbl = QLabel()
        icon_lbl.setFixedSize(36, 36)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(f"""
            background: {_CYAN_DIM};
            border-radius: 8px;
            color: {_CYAN};
            font-size: 18px;
            font-weight: bold;
        """)
        icon_lbl.setText("⊕")
        h.addWidget(icon_lbl)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        title_lbl = QLabel("全息语义检索引擎")
        title_lbl.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-size: 15px; font-weight: 700;"
        )
        text_col.addWidget(title_lbl)
        sub_lbl = QLabel("基于 CLIP + FAISS 向量索引，支持自然语言查询历史视频帧")
        sub_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
        text_col.addWidget(sub_lbl)
        h.addLayout(text_col, 1)

        # 库统计标签
        self._stats_lbl = QLabel("索引库：加载中…")
        self._stats_lbl.setStyleSheet(
            f"color: {_CYAN}; font-size: 11px; font-weight: 600;"
        )
        h.addWidget(self._stats_lbl)

        return w


    # ------------------------------------------------------------------
    # 引擎懒加载
    # ------------------------------------------------------------------

    def _load_engine_async(self) -> None:
        """在首次显示后 500ms 内惰性初始化语义引擎（不阻塞 UI 启动）。"""
        QTimer.singleShot(500, self._init_engine)

    def _init_engine(self) -> None:
        try:
            from yolov8.vlm.semantic_search_engine import SemanticSearchEngine
            self._engine = SemanticSearchEngine()
            stats = self._engine.get_index_stats()
            count = stats.get("indexed_frames", 0)
            self._stats_lbl.setText(f"索引库：{count} 帧")
            self._status_bar.setText(f"语义引擎就绪 — {count} 帧已索引")
            self._status_bar.setStyleSheet(
                f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
            )
        except ImportError as exc:
            self._stats_lbl.setText("引擎不可用")
            self._status_bar.setText(f"FAISS/CLIP 依赖缺失: {exc}")
            self._status_bar.setStyleSheet(
                f"color: {_WARN}; font-size: 10px; padding: 4px 8px;"
            )
        except Exception as exc:
            logger.error(f"[SemanticSearchPage] 引擎初始化失败: {exc}")
            self._status_bar.setText(f"引擎初始化失败: {exc}")

    # ------------------------------------------------------------------
    # 搜索槽函数
    # ------------------------------------------------------------------

    def _on_search(self) -> None:
        query = self._search_input.text().strip()
        if not query:
            return
        if self._engine is None:
            self._status_bar.setText("引擎尚未就绪，请稍后再试")
            return
        if self._search_thread and self._search_thread.isRunning():
            return

        self._set_searching(True)
        self._clear_results()

        worker = _SearchWorker(query, self._topk_spin.value(), self._engine)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.results_ready.connect(self._on_results_ready)
        worker.error_occurred.connect(self._on_search_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._set_searching(False))
        self._search_thread = thread
        thread.start()

    def _on_pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考图片", "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if path:
            self._selected_image_path = path
            name = Path(path).name
            self._img_path_lbl.setText(f"已选择: {name}")
            self._img_search_btn.setEnabled(True)

    def _on_image_search(self) -> None:
        if not self._selected_image_path or self._engine is None:
            return
        if self._search_thread and self._search_thread.isRunning():
            return

        self._set_searching(True)
        self._clear_results()

        class _ImgWorker(QObject):
            results_ready  = Signal(list)
            error_occurred = Signal(str)
            finished       = Signal()
            def __init__(self, path, k, eng): super().__init__(); self._p,self._k,self._e=path,k,eng
            def run(self):
                try: self.results_ready.emit(self._e.search_by_image(image_path=self._p, top_k=self._k))
                except Exception as exc: self.error_occurred.emit(str(exc))
                finally: self.finished.emit()

        worker = _ImgWorker(self._selected_image_path, self._topk_spin.value(), self._engine)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.results_ready.connect(self._on_results_ready)
        worker.error_occurred.connect(self._on_search_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._set_searching(False))
        self._search_thread = thread
        thread.start()

    def _on_results_ready(self, results: list) -> None:
        self._clear_result_cards()
        if not results:
            self._result_count_lbl.setText("检索结果：无匹配帧")
            self._empty_state.setVisible(True)
            return

        self._empty_state.setVisible(False)
        self._result_count_lbl.setText(f"检索结果：{len(results)} 帧")
        cols = max(1, (self._result_container.width() - 24) // (_ResultCard._CARD_W + 10))
        for i, r in enumerate(results):
            card = _ResultCard(r)
            self._flow_layout.addWidget(card, i // cols, i % cols)
            self._result_cards.append(card)

        self._status_bar.setText(f"检索完成，命中 {len(results)} 帧")
        self._status_bar.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )

    def _on_search_error(self, msg: str) -> None:
        self._status_bar.setText(f"搜索失败: {msg}")
        self._status_bar.setStyleSheet(
            f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;"
        )

    def _set_searching(self, active: bool) -> None:
        self._search_progress.setVisible(active)
        self._search_btn.setEnabled(not active)
        self._img_search_btn.setEnabled(not active and self._selected_image_path is not None)

    # ------------------------------------------------------------------
    # 批量索引槽函数
    # ------------------------------------------------------------------

    def _on_pick_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择图片目录")
        if d:
            self._selected_index_dir = d
            self._index_dir_lbl.setText(f"目录: {Path(d).name}")
            self._index_btn.setEnabled(True)
        self._selected_index_dir: Optional[str] = getattr(self, "_selected_index_dir", None)

    def _on_start_index(self) -> None:
        d = getattr(self, "_selected_index_dir", None)
        if not d or self._engine is None:
            return
        self._index_btn.setEnabled(False)
        self._index_progress.setVisible(True)
        self._status_bar.setText(f"正在批量索引: {Path(d).name} …")

        worker = _IndexWorker(d, self._engine)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_index_done)
        worker.error_occurred.connect(self._on_index_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: (
            self._index_btn.setEnabled(True),
            self._index_progress.setVisible(False),
        ))
        self._index_thread = thread
        thread.start()

    def _on_index_done(self, count: int) -> None:
        self._stats_lbl.setText(
            f"索引库：{self._engine.get_index_stats().get('indexed_frames', 0)} 帧"
        )
        self._status_bar.setText(f"批量索引完成，新增 {count} 帧")
        self._status_bar.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )

    def _on_index_error(self, msg: str) -> None:
        self._status_bar.setText(f"索引失败: {msg}")
        self._status_bar.setStyleSheet(
            f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;"
        )

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _clear_results(self) -> None:
        self._clear_result_cards()
        self._result_count_lbl.setText("检索结果")
        self._empty_state.setVisible(True)

    def _clear_result_cards(self) -> None:
        for card in self._result_cards:
            self._flow_layout.removeWidget(card)
            card.deleteLater()
        self._result_cards.clear()


install_semantic_search_page_sections(SemanticSearchPage)

__all__ = ["SemanticSearchPage"]
