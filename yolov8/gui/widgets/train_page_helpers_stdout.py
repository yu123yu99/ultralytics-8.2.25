#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stdout capture helper for TrainPage workers."""

from __future__ import annotations

from yolov8.gui.widgets.train_page_helpers_common import Signal, _ANSI_RE, io

class _StdoutCapture(io.TextIOBase):
    """
    捕获 stdout/stderr 并通过信号发送到 GUI。

    拦截规则：
      \\n  → new_line Signal（新层）
      \\r  → overwrite_line Signal（就地覆盖当前行，用于 tqdm 进度条）
      其他 → 累积到内部行缓冲
    """

    def __init__(self, new_line_sig: Signal, overwrite_sig: Signal) -> None:
        super().__init__()
        self._new_line    = new_line_sig
        self._overwrite   = overwrite_sig
        self._line_buf    = ""
        self._gui_closed   = False

    @staticmethod
    def _strip_ansi(text: str) -> str:
        return _ANSI_RE.sub("", text)

    @staticmethod
    def _is_deleted_signal_error(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return (
            "signal source has been deleted" in message
            or "internal c++ object" in message
            and "already deleted" in message
        )

    def _safe_emit(self, signal: Signal, text: str) -> None:
        if self._gui_closed:
            return
        try:
            signal.emit(text)
        except RuntimeError as exc:
            if self._is_deleted_signal_error(exc):
                self._gui_closed = True
                self._line_buf = ""
                return
            self._gui_closed = True
            self._line_buf = ""
        except Exception:
            self._gui_closed = True
            self._line_buf = ""

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        if self._gui_closed:
            return len(text)
        text = self._strip_ansi(text)
        for ch in text:
            if ch == "\n":
                self._safe_emit(self._new_line, self._line_buf + "\n")
                self._line_buf = ""
            elif ch == "\r":
                self._safe_emit(self._overwrite, self._line_buf)
                self._line_buf = ""
            else:
                self._line_buf += ch
        return len(text)

    def flush(self) -> None:
        if self._gui_closed:
            self._line_buf = ""
            return
        if self._line_buf:
            self._safe_emit(self._new_line, self._line_buf + "\n")
            self._line_buf = ""

    def close(self) -> None:
        self._gui_closed = True
        self._line_buf = ""

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")

    def isatty(self) -> bool:
        return False


__all__ = ["_StdoutCapture"]
