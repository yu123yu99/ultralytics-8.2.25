#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Background worker for verified PP-YOLOE runtime operations."""
from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QThread, Signal

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.ppyoloe_runtime import inspect_ppyoloe_runtime, prepare_ppyoloe_runtime


class PPYOLOERuntimeWorkerThread(QThread):
    progress = Signal(str)
    done = Signal(object)

    def __init__(self, mode: str, project_root: str | Path | None = None, parent=None) -> None:
        super().__init__(parent)
        if mode not in {"inspect", "prepare"}:
            raise ValueError(f"不支持的 PP-YOLOE 后台任务：{mode}")
        self._mode = mode
        self._project_root = project_root
        self._stop_event = Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def run(self) -> None:
        config = GUIConfigManager()
        try:
            if self._mode == "prepare":
                result = prepare_ppyoloe_runtime(
                    config=config,
                    project_root=self._project_root,
                    on_step=self.progress.emit,
                    is_cancelled=self._stop_event.is_set,
                )
            else:
                result = inspect_ppyoloe_runtime(
                    config=config,
                    project_root=self._project_root,
                    run_probe=True,
                    is_cancelled=self._stop_event.is_set,
                )
        except Exception as exc:
            if self._stop_event.is_set():
                return
            self.done.emit(exc)
            return
        if self._mode == "prepare" or not self._stop_event.is_set():
            self.done.emit(result)


__all__ = ["PPYOLOERuntimeWorkerThread"]
