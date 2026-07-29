#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Background task lifecycle management for ProjectHealthPage."""

from __future__ import annotations

import logging
import math
import time

from yolov8.gui.widgets.gui_defaults import get_gui_int_default


logger = logging.getLogger(__name__)

_BACKGROUND_THREAD_ATTRS = (
    "_health_refresh_thread",
    "_depth_install_thread",
    "_archive_models_thread",
    "_field_diagnostics_thread",
    "_ecosystem_smoke_thread",
    "_ppyoloe_runtime_thread",
    "_simulation_thread",
    "_acceptance_lifecycle_thread",
)


def _is_running(thread) -> bool:
    try:
        return bool(thread.isRunning())
    except RuntimeError:
        return False


def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
    """Request cooperative shutdown and retain references to workers that outlive the timeout."""
    self._deferred_health_pending = False
    if timeout_ms is None:
        timeout_ms = get_gui_int_default(
            "project_health.background_thread_shutdown_timeout_ms"
        )
    timeout_ms = max(0, int(timeout_ms))
    running = []
    for attr_name in _BACKGROUND_THREAD_ATTRS:
        thread = getattr(self, attr_name, None)
        if thread is None:
            continue
        if not _is_running(thread):
            setattr(self, attr_name, None)
            continue
        running.append((attr_name, thread))
        try:
            request_stop = getattr(thread, "request_stop", None)
            if callable(request_stop):
                request_stop()
            thread.requestInterruption()
            thread.quit()
        except RuntimeError:
            setattr(self, attr_name, None)
        except Exception:
            logger.exception("请求停止项目健康后台任务失败: %s", attr_name)

    all_stopped = True
    deadline = time.monotonic() + timeout_ms / 1000.0
    for attr_name, thread in running:
        if not _is_running(thread):
            setattr(self, attr_name, None)
            continue
        try:
            remaining_ms = max(
                0,
                min(
                    timeout_ms,
                    math.ceil((deadline - time.monotonic()) * 1000),
                ),
            )
            stopped = bool(thread.wait(remaining_ms))
        except RuntimeError:
            setattr(self, attr_name, None)
            continue
        except Exception:
            logger.exception("停止项目健康后台任务失败: %s", attr_name)
            all_stopped = False
            continue

        if stopped or not _is_running(thread):
            setattr(self, attr_name, None)
        else:
            logger.warning(
                "项目健康后台任务未在 %dms 内结束: %s",
                timeout_ms,
                attr_name,
            )
            all_stopped = False

    return all_stopped


def install_project_health_page_lifecycle(page_cls) -> None:
    page_cls.shutdown_background_tasks = shutdown_background_tasks


__all__ = ["install_project_health_page_lifecycle"]
