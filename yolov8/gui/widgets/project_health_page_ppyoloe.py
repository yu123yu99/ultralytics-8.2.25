#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PP-YOLOE runtime presentation and actions for ProjectHealthPage."""
from __future__ import annotations

import sys

from yolov8.gui.widgets.ppyoloe_runtime_worker import PPYOLOERuntimeWorkerThread
from yolov8.utils.ppyoloe_runtime import inspect_ppyoloe_runtime
from yolov8.utils.ppyoloe_runtime_models import (
    PPYOLOEPrepareResult,
    PPYOLOERuntimeState,
    PPYOLOERuntimeStatus,
)


def _page_attr(page, name: str, fallback):
    module = sys.modules.get(page.__class__.__module__)
    return getattr(module, name, fallback)


def _render_ppyoloe_runtime_status(self, status: PPYOLOERuntimeStatus) -> None:
    self._ppyoloe_runtime_status = status
    label = getattr(self, "_ppyoloe_status_lbl", None)
    if label is None:
        return
    text = status.message
    versions = []
    if status.paddle_version:
        versions.append(f"Paddle {status.paddle_version}")
    if status.paddledet_version:
        versions.append(f"PaddleDetection {status.paddledet_version}")
    if status.paddledet_commit:
        versions.append(f"commit {status.paddledet_commit[:12]}")
    label.setText(f"{text} {' | '.join(versions)}" if versions else text)
    if status.state is PPYOLOERuntimeState.READY:
        object_name = "StatusSuccessLabel"
    elif status.state is PPYOLOERuntimeState.IMPORT_FAILED:
        object_name = "StatusErrorLabel"
    else:
        object_name = "StatusWarningLabel"
    label.setObjectName(object_name)
    label.style().unpolish(label)
    label.style().polish(label)


def _refresh_ppyoloe_runtime_panel(self) -> None:
    try:
        status = _page_attr(self, "inspect_ppyoloe_runtime", inspect_ppyoloe_runtime)(
            project_root=self._project_root,
            run_probe=False,
        )
    except Exception as exc:
        status = PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.IMPORT_FAILED,
            "",
            f"PP-YOLOE 状态探测失败：{exc}",
            probe_output=str(exc),
        )
    self._render_ppyoloe_runtime_status(status)


def _set_ppyoloe_runtime_task_state(self, running: bool) -> None:
    if hasattr(self, "_ppyoloe_probe_btn"):
        self._ppyoloe_probe_btn.setEnabled(not running)
    if hasattr(self, "_ppyoloe_prepare_btn"):
        self._ppyoloe_prepare_btn.setEnabled(not running)
    if hasattr(self, "_ppyoloe_cancel_btn"):
        self._ppyoloe_cancel_btn.setEnabled(running)


def _start_ppyoloe_runtime_task(self, mode: str) -> None:
    if self._ppyoloe_runtime_thread and self._ppyoloe_runtime_thread.isRunning():
        return
    self._set_ppyoloe_runtime_task_state(True)
    action = "准备/修复" if mode == "prepare" else "验证"
    self._ppyoloe_status_lbl.setText(f"正在后台{action} PP-YOLOE 运行时...")
    self._ppyoloe_status_lbl.setObjectName("StatusWarningLabel")
    worker_type = _page_attr(self, "PPYOLOERuntimeWorkerThread", PPYOLOERuntimeWorkerThread)
    try:
        self._ppyoloe_runtime_thread = worker_type(mode, self._project_root, self)
        self._ppyoloe_runtime_thread.progress.connect(self._on_ppyoloe_runtime_progress)
        self._ppyoloe_runtime_thread.done.connect(self._on_ppyoloe_runtime_done)
        self._ppyoloe_runtime_thread.finished.connect(self._on_ppyoloe_runtime_finished)
        self._ppyoloe_runtime_thread.start()
    except Exception as exc:
        self._ppyoloe_runtime_thread = None
        self._set_ppyoloe_runtime_task_state(False)
        self._render_ppyoloe_runtime_status(
            PPYOLOERuntimeStatus(
                PPYOLOERuntimeState.IMPORT_FAILED,
                "",
                f"PP-YOLOE 后台任务启动失败：{exc}",
                probe_output=str(exc),
            )
        )


def _cancel_ppyoloe_runtime_task(self) -> None:
    thread = self._ppyoloe_runtime_thread
    if thread is None or not thread.isRunning():
        return
    thread.request_stop()
    self._ppyoloe_status_lbl.setText("正在取消 PP-YOLOE 任务并恢复本次受控文件改动...")


def _on_ppyoloe_runtime_progress(self, message: str) -> None:
    self._ppyoloe_status_lbl.setText(message)


def _on_ppyoloe_runtime_done(self, payload) -> None:
    if isinstance(payload, Exception):
        status = PPYOLOERuntimeStatus(
            PPYOLOERuntimeState.IMPORT_FAILED,
            "",
            f"PP-YOLOE 后台任务失败：{payload}",
            probe_output=str(payload),
        )
    elif isinstance(payload, PPYOLOEPrepareResult):
        status = payload.status
    else:
        status = payload
    self._render_ppyoloe_runtime_status(status)
    if isinstance(payload, PPYOLOEPrepareResult) and not payload.success and not payload.cancelled:
        self._ppyoloe_status_lbl.setObjectName("StatusErrorLabel")
        self._ppyoloe_status_lbl.style().unpolish(self._ppyoloe_status_lbl)
        self._ppyoloe_status_lbl.style().polish(self._ppyoloe_status_lbl)
    self._refresh_yolo_support_panel()


def _on_ppyoloe_runtime_finished(self) -> None:
    if "正在取消" in self._ppyoloe_status_lbl.text():
        self._ppyoloe_status_lbl.setText("PP-YOLOE 后台任务已取消。")
        self._ppyoloe_status_lbl.setObjectName("StatusWarningLabel")
        self._ppyoloe_status_lbl.style().unpolish(self._ppyoloe_status_lbl)
        self._ppyoloe_status_lbl.style().polish(self._ppyoloe_status_lbl)
    self._set_ppyoloe_runtime_task_state(False)
    self._ppyoloe_runtime_thread = None


_METHODS = (
    "_render_ppyoloe_runtime_status",
    "_refresh_ppyoloe_runtime_panel",
    "_set_ppyoloe_runtime_task_state",
    "_start_ppyoloe_runtime_task",
    "_cancel_ppyoloe_runtime_task",
    "_on_ppyoloe_runtime_progress",
    "_on_ppyoloe_runtime_done",
    "_on_ppyoloe_runtime_finished",
)


def install_project_health_page_ppyoloe(page_cls) -> None:
    for name in _METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_project_health_page_ppyoloe"]
