#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lifecycle and shortcut bindings for HardExampleReviewPage."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut

def _cleanup_threads_on_exit(self) -> None:
    """应用程序即将关闭，安全停止后台提交与扫描线程。"""
    if self._commit_thread and self._commit_thread.isRunning():
        self._commit_thread.quit()
        self._commit_thread.wait(2000)
    if self._scan_thread and self._scan_thread.isRunning():
        self._scan_thread.quit()
        self._scan_thread.wait(2000)
    if self._weather_thread and self._weather_thread.isRunning():
        self._weather_thread.quit()
        self._weather_thread.wait(2000)

def _setup_shortcuts(self) -> None:
    QShortcut(QKeySequence(Qt.Key.Key_Left),  self).activated.connect(self._on_prev)
    QShortcut(QKeySequence(Qt.Key.Key_Right), self).activated.connect(self._on_next)
    QShortcut(QKeySequence(Qt.Key.Key_A),     self).activated.connect(self._on_approve)
    QShortcut(QKeySequence(Qt.Key.Key_D),     self).activated.connect(self._on_reject)

def install_hard_example_review_page_lifecycle(page_cls) -> None:
    page_cls._cleanup_threads_on_exit = _cleanup_threads_on_exit
    page_cls._setup_shortcuts = _setup_shortcuts


__all__ = ["install_hard_example_review_page_lifecycle"]
