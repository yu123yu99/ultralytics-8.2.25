#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper threads extracted from ClusterPage."""
from __future__ import annotations

import logging
from collections.abc import Mapping

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


def _backend_transition_log_line(
    status: object,
    previous_status: Mapping[str, object] | None,
) -> str | None:
    if not isinstance(status, Mapping):
        return None
    backend = str(status.get("backend") or "unknown")
    if status.get("degraded"):
        if (
            previous_status
            and previous_status.get("degraded")
            and previous_status.get("backend") == status.get("backend")
        ):
            return None
        acceptance = str(status.get("acceptance") or "unknown")
        return (
            f"[WARN] 集群推理已降级到应急后端 {backend} "
            f"(验收状态: {acceptance})"
        )

    recovery = status.get("recovery")
    recovered = (
        isinstance(recovery, Mapping) and recovery.get("state") == "recovered"
    )
    if (previous_status and previous_status.get("degraded")) or recovered:
        return f"[OK] 集群推理已恢复到正式后端 {backend}"
    return None


class _DiscoveryQThread(QThread):
    nodes_updated = Signal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._engine = None
        self._running = True

    def run(self) -> None:
        try:
            from yolov8.core.cluster_discovery_engine import ClusterDiscoveryEngine

            engine = ClusterDiscoveryEngine()
            engine.start_background()
            self._engine = engine

            while self._running:
                self.nodes_updated.emit(engine.get_nodes())
                self.msleep(2000)

            engine.stop()
        except Exception as exc:
            logger.error("_DiscoveryQThread 错误: %s", exc, exc_info=True)

    def stop(self) -> None:
        self._running = False
        self.quit()
        self.wait(3000)


class _SendTaskThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal()

    def __init__(self, ip: str, spec_dict: dict, parent=None) -> None:
        super().__init__(parent)
        self._ip = ip
        self._spec = spec_dict

    def run(self) -> None:
        try:
            from yolov8.core.cluster_task_engine import ClusterMasterClient, TaskSpec

            spec = TaskSpec(**self._spec)
            self.log_line.emit(f"[Master] Ping {self._ip} …")
            status = ClusterMasterClient.ping(self._ip)
            self.log_line.emit(f"[Master] Ping 结果: {status}")
            if status != "ok":
                self.log_line.emit(f"[Master] 节点 {self._ip} 不可用: {status}")
                return

            last_backend_status: dict[str, object] | None = None

            def _on_result(payload: dict) -> None:
                nonlocal last_backend_status
                if payload.get("type") == "result":
                    backend_status = payload.get("backend_status")
                    transition_message = _backend_transition_log_line(
                        backend_status,
                        last_backend_status,
                    )
                    if transition_message:
                        self.log_line.emit(transition_message)
                    if isinstance(backend_status, Mapping):
                        last_backend_status = dict(backend_status)
                    self.log_line.emit(
                        f"帧 #{payload.get('frame', 0)}  "
                        f"检测: {payload.get('num_detections', 0)}  "
                        f"目标: {', '.join(payload.get('classes', [])[:5])}"
                    )
                elif payload.get("type") == "error":
                    self.log_line.emit(f"[ERR] {payload.get('msg', '')}")

            ClusterMasterClient.send_task(self._ip, spec, on_result=_on_result)
            self.log_line.emit(f"[Master] 任务 {spec.task_id} 已发送至 {self._ip}")
            self.finished_ok.emit()
        except Exception as exc:
            self.log_line.emit(f"[ERR] {exc}")


class _WorkerThread(QThread):
    log_line = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._server = None
        self._running = True

    def run(self) -> None:
        try:
            from yolov8.core.cluster_task_engine import ClusterWorkerServer

            self._server = ClusterWorkerServer(
                on_task_start=lambda spec: self.log_line.emit(
                    f"[Worker] 接收任务 {spec.task_id} 来源: {spec.source}"
                ),
                on_task_stop=lambda: self.log_line.emit("[Worker] 任务已结束"),
            )
            self._server.start_background()
            self.log_line.emit("[Worker] 从机服务已启动，等待主机连接…")
            while self._running:
                self.msleep(500)
        except Exception as exc:
            self.log_line.emit(f"[ERR] {exc}")

    def stop_server(self) -> None:
        self._running = False
        if self._server:
            self._server.stop()
        self.quit()
        self.wait(3000)


__all__ = [
    "_DiscoveryQThread",
    "_SendTaskThread",
    "_WorkerThread",
    "_backend_transition_log_line",
]
