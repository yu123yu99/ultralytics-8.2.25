#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据飞轮看板 (FlywheelPage)
由 GUI 智能体维护 — 严禁直接调用模型训练或修改飞轮调度逻辑

功能：
  - 可视化飞轮四步骤流程图（挖掘 → 标注 → 验证 → 触发重训）
  - 一键启动飞轮循环（后台 Worker 执行，实时进度更新）
  - 历史运行报告查看：以时间线形式列出每次飞轮运行结果
  - 实时仪表盘：当前硬样本数量、已入库样本、待重训 Job 数
"""
# Helper widgets remain visible here for split-page compatibility checks.
# ruff: noqa: F401
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from pathlib import Path

from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QFileDialog,
    QWidget,
)
from yolov8.gui.widgets.background_thread_lifecycle import shutdown_thread
from yolov8.gui.widgets.flywheel_page_helpers import (
    _FlowDiagram,
    _FlywheelWorker,
    _StatCard,
)
from yolov8.gui.widgets.flywheel_page_sections import (
    install_flywheel_page_sections,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)

logger = logging.getLogger(__name__)

# ── 主页面 ───────────────────────────────────────────────────────────────────

class FlywheelPage(QWidget):
    """数据飞轮调度看板主视图。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._flywheel_thread: Optional[QThread] = None
        self._flywheel_worker: Optional[_FlywheelWorker] = None
        self._history: List[Dict[str, Any]] = []
        self._candidate_dir: Optional[str] = None
        self._output_dir: Optional[str] = None
        self._setup_ui()
        self._load_history()

    # ------------------------------------------------------------------
    # 槽函数
    # ------------------------------------------------------------------

    def _on_pick_candidate(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择候选图片目录")
        if d:
            self._candidate_dir = d
            self._cand_lbl.setText(f"已选: {Path(d).name}")

    def _on_pick_output(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择输出数据集目录")
        if d:
            self._output_dir = d
            self._out_lbl.setText(f"已选: {Path(d).name}")

    def _on_start_flywheel(self) -> None:
        if not self._candidate_dir or not self._output_dir:
            self._log.append("[WARN] 请先选择候选目录和输出目录")
            return
        if self._flywheel_thread and self._flywheel_thread.isRunning():
            return

        strategy_map = {0: "uncertainty", 1: "diversity", 2: "hybrid"}
        strategy = strategy_map.get(self._strategy_combo.currentIndex(), "uncertainty")

        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._progress.setVisible(True)
        set_status_label(
            self._running_badge,
            "● 运行中",
            STATUS_SUCCESS,
        )
        self._flow_diagram.set_active_step(0)
        self._log.clear()
        self._log.append(f"[{datetime.now().strftime('%H:%M:%S')}] 飞轮启动 — 策略: {strategy}")

        worker = _FlywheelWorker(
            self._candidate_dir, self._output_dir, strategy, None
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.step_changed.connect(self._on_step_changed)
        worker.log_message.connect(self._on_log_message)
        worker.completed.connect(self._on_flywheel_complete)
        worker.cancelled.connect(self._on_flywheel_cancelled)
        worker.error_occurred.connect(self._on_flywheel_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_flywheel_done)
        self._flywheel_worker = worker
        self._flywheel_thread = thread
        thread.start()

    def _on_stop_flywheel(self) -> None:
        if self._flywheel_thread and self._flywheel_thread.isRunning():
            if self._flywheel_worker is not None:
                self._flywheel_worker.request_stop()
            self._flywheel_thread.requestInterruption()
            self._stop_btn.setEnabled(False)
            set_status_label(
                self._running_badge,
                "● 正在终止",
                STATUS_WARNING,
            )
            set_status_label(
                self._status,
                "正在终止，将在当前样本处理完成后停止...",
                STATUS_WARNING,
            )
            self._log.append(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                "已请求终止飞轮"
            )

    def _on_step_changed(self, step: int) -> None:
        self._flow_diagram.set_active_step(step)

    def _on_log_message(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._log.append(f"[{ts}] {msg}")
        self._status.setText(msg)

    def _on_flywheel_complete(self, report: dict) -> None:
        s1 = report.get("step1_mining", {})
        s2 = report.get("step2_labeling", {})
        s3 = report.get("step3_validation", {})
        s4 = report.get("step4_finetune", {})

        self._card_sampled.set_value(str(s1.get("sampled_hard", 0)))
        self._card_labeled.set_value(str(s2.get("pseudo_labeled", 0)))
        self._card_passed.set_value(str(s3.get("passed", 0)))
        self._card_ft.set_value("1" if s4.get("triggered") else "0")

        elapsed = report.get("elapsed_sec", 0)
        self._log.append(
            f"[{datetime.now().strftime('%H:%M:%S')}] 飞轮完成 — "
            f"挖掘={s1.get('sampled_hard',0)} 入库={s3.get('passed',0)} "
            f"耗时={elapsed:.0f}s"
        )
        self._flow_diagram.set_active_step(4)   # 所有步骤标"完成"
        set_status_label(self._status, "飞轮运行完成", STATUS_SUCCESS)

        # 添加到历史
        self._history.insert(0, report)
        self._refresh_history()

    def _on_flywheel_cancelled(self) -> None:
        self._log.append(
            f"[{datetime.now().strftime('%H:%M:%S')}] 飞轮已终止"
        )
        set_status_label(
            self._status,
            "飞轮已终止，已完成步骤的结果已保留",
            STATUS_WARNING,
        )

    def _on_flywheel_error(self, msg: str) -> None:
        self._log.append(f"[错误] {msg}")
        set_status_label(
            self._status,
            f"飞轮出错: {msg}",
            STATUS_ERROR,
        )

    def _on_flywheel_done(self) -> None:
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._progress.setVisible(False)
        set_status_label(self._running_badge, "● 空闲", "AISecondaryText")
        self._flywheel_worker = None
        self._flywheel_thread = None

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self._flywheel_thread
        if thread is None:
            return True
        worker = self._flywheel_worker
        if worker is not None:
            worker.request_stop()
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "flywheel.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self._flywheel_thread is thread:
            self._flywheel_thread = None
        if self._flywheel_worker is worker:
            self._flywheel_worker = None
        return True

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            set_status_label(
                self._status,
                "飞轮仍在停止，请稍后再次关闭",
                STATUS_WARNING,
            )
            event.ignore()
            return
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # 历史记录
    # ------------------------------------------------------------------

    def _load_history(self) -> None:
        """尝试从 runs/flywheel/ 目录加载历史报告。"""
        self._history.clear()
        try:
            from yolov8.utils.common.env_config import ConfigManager
            cfg = ConfigManager()
            runs_dir = Path(cfg.get("paths.runs_dir", "runs")) / "flywheel"
        except Exception:
            runs_dir = Path("runs") / "flywheel"

        if runs_dir.exists():
            for jf in sorted(runs_dir.glob("report_*.json"), reverse=True)[:20]:
                try:
                    with open(jf, "r", encoding="utf-8") as f:
                        self._history.append(json.load(f))
                except Exception as exc:
                    logger.warning("Ignoring unreadable flywheel report %s: %s", jf, exc)

        self._refresh_history()


install_flywheel_page_sections(FlywheelPage)


__all__ = ["FlywheelPage"]
