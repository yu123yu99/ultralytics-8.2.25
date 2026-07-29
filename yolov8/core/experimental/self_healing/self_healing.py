#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自愈管理器 (Self-Healing Manager)
基于审计快照的故障自动修复与状态回滚系统。
"""

import os
import shutil
import time
import logging
import math
import threading
from typing import Dict, Any, Optional, List, Callable
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.config import get_config_manager

logger = logging.getLogger(__name__)


class SelfHealingManager:
    """故障自愈与状态回滚引擎 (线程安全版)"""

    def __init__(self):
        self.healthy_snapshots: Dict[str, Any] = {}
        self.recovery_count = 0
        self.heartbeats: Dict[str, Dict[str, Any]] = {}
        self.healing_callbacks: Dict[str, Callable] = {}
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._monitor_running = False
        self._stop_event = threading.Event()
        self.restart_history: Dict[str, List[float]] = {}
        self.fused_threads: set[str] = set()

    def _cfg_get(self, key: str, default: Any) -> Any:
        try:
            config = get_config_manager()
            val = config.get(key, default)
            return val if val is not None else default
        except Exception:
            return default

    def save_healthy_snapshot(self, module_name: str, state: Dict[str, Any]):
        """带锁的健康状态快照保存"""
        with self._lock:
            self.healthy_snapshots[module_name] = {
                "state": state.copy(),
                "timestamp": event_bus.get_timestamp()
                if hasattr(event_bus, "get_timestamp")
                else time.time(),
            }

    def trigger_rollback(self, module_name: str) -> bool:
        """带锁的状态回滚"""
        with self._lock:
            if module_name not in self.healthy_snapshots:
                return False

            snapshot = self.healthy_snapshots[module_name]

            # 发布回滚指令
            event_bus.publish(
                "SELF_HEALING_ROLLBACK",
                {
                    "module": module_name,
                    "snapshot": snapshot["state"],
                    "msg": f"🔧 Self-Healing: Rolling back {module_name} to healthy state",
                },
                sender="SelfHealingManager",
            )

            # 记录审计事件
            try:
                from yolov8.core.audit_logger import AuditLogger

                AuditLogger.instance().log_ops_event(
                    "self_healing_rollback",
                    {
                        "module": module_name,
                        "snapshot_keys": list(snapshot["state"].keys())
                        if isinstance(snapshot.get("state"), dict)
                        else [],
                    },
                )
            except Exception as e:
                logger.error(f"Failed to log rollback ops event: {e}")

            self.recovery_count += 1
            return True

    def attempt_hot_patch(self, module_name: str):
        """尝试热补丁修复 (不重启主进程)"""
        event_bus.publish(
            "SELF_HEALING_HOTPATCH",
            {
                "module": module_name,
                "msg": f"🔧 Self-Healing: Applying hot-patch to {module_name}",
            },
            sender="SelfHealingManager",
        )

        # 记录审计事件
        try:
            from yolov8.core.audit_logger import AuditLogger

            AuditLogger.instance().log_ops_event(
                "self_healing_hotpatch", {"module": module_name}
            )
        except Exception as e:
            logger.error(f"Failed to log hotpatch ops event: {e}")

    def report_heartbeat(
        self,
        thread_id: str,
        thread_obj: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """线程上报心跳"""
        with self._lock:
            self.heartbeats[thread_id] = {
                "timestamp": time.time(),
                "thread_obj": thread_obj,
                "metadata": metadata or {},
            }

    def register_healing_callback(self, thread_id: str, callback: Callable):
        """注册线程卡死时的自愈重建回调"""
        with self._lock:
            self.healing_callbacks[thread_id] = callback

    def unregister_healing_callback(self, thread_id: str):
        """退订自愈回调"""
        with self._lock:
            self.healing_callbacks.pop(thread_id, None)

    def reset_circuit_breaker(self, thread_id: str):
        """重置指定线程的自愈熔断状态（如人工修复设备后重新上线）"""
        with self._lock:
            self.fused_threads.discard(thread_id)
            self.restart_history.pop(thread_id, None)
            logger.info(
                f"🔧 Self-Healing: Reset circuit breaker for thread {thread_id}"
            )

    def heal_disk_space(self) -> Dict[str, Any]:
        """清理磁盘空间以防爆盘 (读取配置，避免硬编码)"""
        enabled = self._cfg_get("self_healing.disk.enabled", True)
        if not enabled:
            return {"status": "disabled"}

        paths = self._cfg_get("self_healing.disk.paths", ["runs/logs", "screenshots"])
        max_size_mb = float(self._cfg_get("self_healing.disk.max_size_mb", 1024.0))
        min_free_gb = float(self._cfg_get("self_healing.disk.min_free_gb", 5.0))
        cleanup_exts = self._cfg_get(
            "self_healing.disk.cleanup_extensions",
            [".log", ".txt", ".png", ".jpg", ".jpeg"],
        )
        lower_threshold_ratio = float(
            self._cfg_get("self_healing.disk.cleanup_lower_threshold_ratio", 0.8)
        )
        free_upper_threshold_ratio = float(
            self._cfg_get("self_healing.disk.free_upper_threshold_ratio", 1.2)
        )

        cleaned_files = 0
        freed_bytes = 0
        errors = []

        for path_str in paths:
            abs_path = os.path.abspath(path_str)
            if not os.path.exists(abs_path):
                continue

            try:
                usage = shutil.disk_usage(abs_path)
                free_gb = usage.free / (1024**3)
            except Exception as e:
                errors.append(f"Cannot get disk usage for {abs_path}: {e}")
                continue

            file_list = []
            dir_size = 0
            for root_dir, _, files in os.walk(abs_path):
                for f in files:
                    file_path = os.path.join(root_dir, f)
                    try:
                        ext = os.path.splitext(f)[1].lower()
                        if ext in cleanup_exts:
                            file_size = os.path.getsize(file_path)
                            mtime = os.path.getmtime(file_path)
                            file_list.append((file_path, file_size, mtime))
                            dir_size += file_size
                    except OSError as exc:
                        logger.warning("Skipping unreadable cleanup candidate %s: %s", file_path, exc)
                        continue

            dir_size_mb = dir_size / (1024 * 1024)

            if free_gb < min_free_gb or dir_size_mb > max_size_mb:
                file_list.sort(key=lambda x: x[2])

                for file_path, file_size, _ in file_list:
                    try:
                        os.remove(file_path)
                        cleaned_files += 1
                        freed_bytes += file_size
                        dir_size -= file_size
                        dir_size_mb = dir_size / (1024 * 1024)

                        try:
                            usage = shutil.disk_usage(abs_path)
                            free_gb = usage.free / (1024**3)
                        except OSError as exc:
                            logger.warning("Failed to refresh disk usage for %s: %s", abs_path, exc)

                        if dir_size_mb < (
                            max_size_mb * lower_threshold_ratio
                        ) and free_gb > (min_free_gb * free_upper_threshold_ratio):
                            break
                    except Exception as e:
                        errors.append(f"Failed to remove {file_path}: {e}")
                        continue

        result = {
            "status": "success",
            "cleaned_files_count": cleaned_files,
            "freed_bytes": freed_bytes,
            "errors": errors,
        }

        if cleaned_files > 0:
            msg = f"🔧 Self-Healing: Cleaned {cleaned_files} old files, freed {freed_bytes / (1024 * 1024):.2f} MB"
            logger.info(msg)
            event_bus.publish(
                "SELF_HEALING_DISK_CLEANUP",
                {
                    "msg": msg,
                    "cleaned_files": cleaned_files,
                    "freed_bytes": freed_bytes,
                    "errors": errors,
                },
                sender="SelfHealingManager",
            )

            # 记录审计事件
            try:
                from yolov8.core.audit_logger import AuditLogger

                AuditLogger.instance().log_ops_event(
                    "self_healing_disk_cleanup",
                    {
                        "cleaned_files": cleaned_files,
                        "freed_bytes": freed_bytes,
                        "errors": errors,
                    },
                )
            except Exception as e:
                logger.error(f"Failed to log disk cleanup ops event: {e}")

        return result

    def monitor_and_heal_threads(self) -> Dict[str, Any]:
        """监控心跳时间戳，并在超时卡死时强行销毁并重建流线程/重连线程"""
        enabled = self._cfg_get("self_healing.thread.enabled", True)
        if not enabled:
            return {"status": "disabled"}

        timeout = float(
            self._cfg_get("self_healing.thread.heartbeat_timeout_sec", 15.0)
        )
        now = time.time()

        healed_threads = []
        errors = []

        with self._lock:
            stuck_threads = []
            for t_id, info in self.heartbeats.items():
                if now - info["timestamp"] > timeout:
                    stuck_threads.append((t_id, info))

        for t_id, info in stuck_threads:
            # 熔断检测
            max_restarts_window_sec = float(
                self._cfg_get("self_healing.thread.max_restarts_window_sec", 180.0)
            )
            max_restarts_count = int(
                self._cfg_get("self_healing.thread.max_restarts_count", 3)
            )

            with self._lock:
                if t_id in self.fused_threads:
                    logger.debug(
                        f"[SelfHealing] 线程 {t_id} 已处于自愈熔断状态，跳过重启自愈"
                    )
                    continue

                history = self.restart_history.setdefault(t_id, [])
                history = [ts for ts in history if now - ts <= max_restarts_window_sec]
                self.restart_history[t_id] = history

                if len(history) >= max_restarts_count:
                    self.fused_threads.add(t_id)
                    fuse_msg = f"🚨 Self-Healing CIRCUIT BREAKER FUSED: Thread {t_id} failed too many times ({len(history)} restarts in {max_restarts_window_sec}s). Thread self-healing is suspended!"
                    logger.error(fuse_msg)
                    event_bus.publish(
                        "SELF_HEALING_CIRCUIT_BREAKER_FUSED",
                        {
                            "msg": fuse_msg,
                            "thread_id": t_id,
                            "restarts_count": len(history),
                            "window_sec": max_restarts_window_sec,
                            "metadata": info["metadata"],
                        },
                        sender="SelfHealingManager",
                    )
                    try:
                        from yolov8.core.audit_logger import AuditLogger

                        AuditLogger.instance().log_ops_event(
                            "self_healing_circuit_breaker_fused",
                            {
                                "thread_id": t_id,
                                "restarts_count": len(history),
                                "window_sec": max_restarts_window_sec,
                                "metadata": info["metadata"],
                            },
                        )
                    except Exception as e:
                        logger.error(f"Failed to log circuit breaker fused event: {e}")
                    continue

                self.restart_history[t_id].append(now)

            msg = f"⚠️ Self-Healing: Thread {t_id} is stuck! No heartbeat for {now - info['timestamp']:.2f} seconds."
            logger.warning(msg)

            event_bus.publish(
                "SELF_HEALING_THREAD_STUCK",
                {
                    "msg": msg,
                    "thread_id": t_id,
                    "last_heartbeat": info["timestamp"],
                    "metadata": info["metadata"],
                },
                sender="SelfHealingManager",
            )

            success = False
            try:
                callback = self.healing_callbacks.get(t_id)
                if callback:
                    logger.info(
                        f"🔧 Self-Healing: Executing registered healing callback for {t_id}"
                    )
                    callback()
                    success = True
                else:
                    thread_obj = info.get("thread_obj")
                    if thread_obj:
                        if hasattr(thread_obj, "terminate"):
                            logger.info(
                                f"🔧 Self-Healing: Invoking .terminate() on stuck thread {t_id}"
                            )
                            thread_obj.terminate()
                            success = True
                        elif hasattr(thread_obj, "stop"):
                            logger.info(
                                f"🔧 Self-Healing: Invoking .stop() on stuck thread {t_id}"
                            )
                            thread_obj.stop()
                            success = True

                event_bus.publish(
                    "SELF_HEALING_RESTART_THREAD",
                    {"thread_id": t_id, "metadata": info["metadata"]},
                    sender="SelfHealingManager",
                )

                with self._lock:
                    if t_id in self.heartbeats:
                        self.heartbeats[t_id]["timestamp"] = now

                if success:
                    healed_threads.append(t_id)
                    self.recovery_count += 1

                # 记录审计事件
                try:
                    from yolov8.core.audit_logger import AuditLogger

                    AuditLogger.instance().log_ops_event(
                        "self_healing_thread_stuck",
                        {
                            "thread_id": t_id,
                            "metadata": info["metadata"],
                            "success": success,
                        },
                    )
                except Exception as e:
                    logger.error(f"Failed to log thread heal ops event: {e}")
            except Exception as e:
                err_msg = f"Failed to heal thread {t_id}: {e}"
                logger.error(err_msg, exc_info=True)
                errors.append(err_msg)

        return {"status": "success", "healed_threads": healed_threads, "errors": errors}

    def start_monitoring(self):
        """启动自愈监控后台线程"""
        from yolov8.core.experimental.self_healing.alert_notifier import (
            get_alert_notifier,
        )

        get_alert_notifier()
        with self._lock:
            if self._monitor_running:
                return
            self._monitor_running = True
            self._stop_event.clear()

        check_interval = float(self._cfg_get("self_healing.check_interval_sec", 10.0))

        def _monitor_loop():
            while self._monitor_running:
                try:
                    self.heal_disk_space()
                except Exception as e:
                    logger.error(f"Error in disk self-healing: {e}")

                try:
                    self.monitor_and_heal_threads()
                except Exception as e:
                    logger.error(f"Error in thread self-healing: {e}")

                if self._stop_event.wait(check_interval):
                    break

        self._monitor_thread = threading.Thread(
            target=_monitor_loop, name="SelfHealingMonitor", daemon=True
        )
        self._monitor_thread.start()
        logger.info(
            f"Self-Healing Monitor thread started with interval {check_interval}s"
        )

    def stop_monitoring(self) -> bool:
        """停止自愈监控"""
        with self._lock:
            self._monitor_running = False
            self._stop_event.set()
            thread = self._monitor_thread
        timeout = float(
            self._cfg_get("self_healing.shutdown_timeout_sec", 3.0)
        )
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(
                "self_healing.shutdown_timeout_sec must be a positive number"
            )
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        if thread is not None and thread.is_alive():
            logger.warning(
                "Self-Healing Monitor did not stop within %.2f seconds",
                timeout,
            )
            return False
        with self._lock:
            if self._monitor_thread is thread:
                self._monitor_thread = None
        logger.info("Self-Healing Monitor stopped")
        return True

    def get_recovery_metrics(self) -> Dict[str, Any]:
        """获取自愈统计指标"""
        return {
            "total_recoveries": self.recovery_count,
            "available_snapshots": len(self.healthy_snapshots),
        }


# 全局单例
self_healing_manager = SelfHealingManager()
