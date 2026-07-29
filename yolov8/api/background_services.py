#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reference-counted ownership for process-wide API background services."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class BackgroundServiceRelease:
    """Result of releasing one API application's service ownership."""

    last_owner: bool
    cluster_stopped: Optional[bool] = None
    self_healing_stopped: Optional[bool] = None


class ApiBackgroundServices:
    """Coordinate singleton services shared by multiple FastAPI applications."""

    def __init__(self, logger: Any) -> None:
        self._logger = logger
        self._lock = threading.RLock()
        self._owners = 0
        self._cluster_started = False
        self._self_healing_started = False

    @property
    def owner_count(self) -> int:
        with self._lock:
            return self._owners

    def acquire(self) -> int:
        """Acquire ownership and ensure both singleton services are running."""
        with self._lock:
            if not self._cluster_started:
                self._cluster_started = self._start_cluster()
            if not self._self_healing_started:
                self._self_healing_started = self._start_self_healing()
            self._owners += 1
            return self._owners

    def release(self) -> BackgroundServiceRelease:
        """Release ownership, stopping services only after the final owner exits."""
        with self._lock:
            if self._owners <= 0:
                return BackgroundServiceRelease(last_owner=False)

            self._owners -= 1
            if self._owners > 0:
                return BackgroundServiceRelease(last_owner=False)

            cluster_stopped = self._stop_cluster()
            self_healing_stopped = self._stop_self_healing()
            self._cluster_started = False
            self._self_healing_started = False
            return BackgroundServiceRelease(
                last_owner=True,
                cluster_stopped=cluster_stopped,
                self_healing_stopped=self_healing_stopped,
            )

    def _start_cluster(self) -> bool:
        try:
            from yolov8.core.cluster_ha_manager import ClusterHAController

            ClusterHAController.instance().start()
            self._logger.info("FastAPI 后台服务：ClusterHAController 已启动")
            return True
        except Exception:
            self._logger.exception("FastAPI 后台服务：ClusterHAController 启动失败")
            return False

    def _start_self_healing(self) -> bool:
        try:
            from yolov8.core.experimental.self_healing.self_healing import (
                self_healing_manager,
            )

            self_healing_manager.start_monitoring()
            self._logger.info("FastAPI 后台服务：SelfHealingManager 已启动")
            return True
        except Exception:
            self._logger.exception("FastAPI 后台服务：SelfHealingManager 启动失败")
            return False

    def _stop_cluster(self) -> Optional[bool]:
        if not self._cluster_started:
            return None
        try:
            from yolov8.core.cluster_ha_manager import ClusterHAController

            stopped = bool(ClusterHAController.instance().stop())
            if stopped:
                self._logger.info("FastAPI 后台服务：ClusterHAController 已停止")
            else:
                self._logger.error(
                    "FastAPI 后台服务：ClusterHAController 未在超时内停止"
                )
            return stopped
        except Exception:
            self._logger.exception("FastAPI 后台服务：ClusterHAController 停止失败")
            return False

    def _stop_self_healing(self) -> Optional[bool]:
        if not self._self_healing_started:
            return None
        try:
            from yolov8.core.experimental.self_healing.self_healing import (
                self_healing_manager,
            )

            stopped = bool(self_healing_manager.stop_monitoring())
            if stopped:
                self._logger.info("FastAPI 后台服务：SelfHealingManager 已停止")
            else:
                self._logger.error(
                    "FastAPI 后台服务：SelfHealingManager 未在超时内停止"
                )
            return stopped
        except Exception:
            self._logger.exception("FastAPI 后台服务：SelfHealingManager 停止失败")
            return False


__all__ = ["ApiBackgroundServices", "BackgroundServiceRelease"]
