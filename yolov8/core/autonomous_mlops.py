#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/autonomous_mlops.py — 无人值守自治 MLOps 调度器

职责：
  - 聚合 DriftSentinel（漂移检测）+ IncrementalTrainer（增量训练）
  - 当漂移被确认时，自动排队训练任务
  - 通过空闲时间窗策略（配置驱动）择机执行训练
  - 全程记录自治决策日志（可接入 AuditLogger）
  - 提供信号回调供 GUI 接入实时状态

严禁引入任何 Qt/GUI 依赖。
"""

from __future__ import annotations

import logging
import json
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, List, Optional

from yolov8.core.drift_sentinel import DriftEvent, DriftSentinel
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.common.file import atomic_write

logger = logging.getLogger(__name__)


# ── 任务状态 ──────────────────────────────────────────────────────────────────


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class MLOpsTask:
    """一次自治 MLOps 训练任务记录。"""

    task_id: int
    triggered_at: float
    trigger_reason: str  # "drift" / "manual" / "schedule"
    data_config: str  # YOLO yaml 数据集路径
    status: TaskStatus = TaskStatus.PENDING
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Optional[dict] = None
    error: Optional[str] = None

    @property
    def duration_s(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return self.finished_at - self.started_at
        return None


# ── 自治调度器 ────────────────────────────────────────────────────────────────


class AutonomousMLOps:
    """
    无人值守自治 MLOps 调度器（线程安全，单例友好）。

    工作流程：
      1. DriftSentinel 检测到置信度漂移 → 创建 MLOpsTask 加入队列
      2. 调度线程按空闲窗口策略（idle_hour_start ~ idle_hour_end）择机执行
      3. 执行时调用 IncrementalTrainer.train_incremental()
      4. 完成后通过 on_task_done 回调通知 GUI
    """

    _instance: Optional["AutonomousMLOps"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "AutonomousMLOps":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    @classmethod
    def existing_instance(cls) -> Optional["AutonomousMLOps"]:
        """Return the initialized runtime without creating background services."""
        with cls._inst_lock:
            return cls._instance

    def __init__(
        self,
        model_path: str = "",
        data_config: str = "",
        idle_hour_start: Optional[int] = None,
        idle_hour_end: Optional[int] = None,
        max_auto_trains: Optional[int] = None,
        drift_threshold_pct: Optional[float] = None,
        data_drift_ticket_file: Optional[str] = None,
    ) -> None:
        try:
            from yolov8.utils.config import get_config

            cfg = get_config()
        except Exception:
            cfg = None

        def g(key, default):
            if cfg is None:
                return default
            try:
                parts = key.split(".")
                curr = cfg
                for p in parts:
                    if hasattr(curr, "get"):
                        curr = curr.get(p)
                    elif isinstance(curr, dict):
                        curr = curr.get(p)
                    else:
                        curr = None
                        break
                return curr if curr is not None else default
            except Exception:
                return default

        self._model_path = model_path
        self._data_config = data_config
        self._idle_start = (
            idle_hour_start
            if idle_hour_start is not None
            else int(g("gui.defaults.mlops.idle_start_hour", 2))
        )
        self._idle_end = (
            idle_hour_end
            if idle_hour_end is not None
            else int(g("gui.defaults.mlops.idle_end_hour", 6))
        )
        self._max_auto = (
            max_auto_trains
            if max_auto_trains is not None
            else int(g("gui.defaults.mlops.max_auto_train_count", 5))
        )
        self._scheduler_interval = float(
            g("gui.defaults.mlops.scheduler_interval_sec", 60.0)
        )
        ticket_file = str(
            data_drift_ticket_file
            if data_drift_ticket_file is not None
            else (g("data.drift.retrain.ticket_file", "") or "")
        ).strip()
        self._data_drift_ticket_file = Path(ticket_file) if ticket_file else None

        drift_threshold = (
            drift_threshold_pct
            if drift_threshold_pct is not None
            else float(g("gui.defaults.mlops.drift_threshold_pct", 10.0))
        )

        self._tasks: List[MLOpsTask] = []
        self._task_lock = threading.Lock()
        self._task_id_counter = 0
        self._auto_train_count = 0

        # 回调
        self._on_task_update_cbs: List[Callable[[MLOpsTask], None]] = []

        # 漂移哨兵
        self._sentinel = DriftSentinel.instance(
            threshold_pct=drift_threshold,
            cooldown_sec=float(g("gui.defaults.mlops.drift_cooldown_sec", 3600.0)),
        )
        self._sentinel.on_drift(self._on_drift_detected)

        # 调度线程（常驻后台）
        self._scheduler_thread: Optional[threading.Thread] = None
        self._running = False
        logger.info("[MLOps] 自治调度器初始化完成")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动调度器（非阻塞）。"""
        if self._running:
            return
        self._running = True
        self._sentinel.start()
        self._ingest_data_drift_ticket()
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop, name="MLOpsScheduler", daemon=True
        )
        self._scheduler_thread.start()
        logger.info(
            "[MLOps] 调度器已启动，空闲窗口: "
            f"{self._idle_start:02d}:00 - {self._idle_end:02d}:00"
        )

    def stop(self) -> None:
        self._running = False
        self._sentinel.stop()
        logger.info("[MLOps] 调度器已停止")

    # ------------------------------------------------------------------
    # 外部接口
    # ------------------------------------------------------------------

    def on_task_update(self, callback: Callable[[MLOpsTask], None]) -> None:
        """注册任务状态变化回调（可在 GUI 线程订阅）。"""
        self._on_task_update_cbs.append(callback)

    def submit_manual_task(self, data_config: str = "") -> MLOpsTask:
        """手动提交训练任务（不等空闲窗口，立即排队）。"""
        task = self._create_task(
            reason="manual",
            data_config=data_config or self._data_config,
        )
        logger.info(f"[MLOps] 手动任务已提交: task_id={task.task_id}")
        return task

    def submit_data_drift_task(
        self,
        *,
        reason: str,
        data_config: str = "",
    ) -> Optional[MLOpsTask]:
        """Queue a verified data-distribution drift task for the idle window."""
        resolved_data_config = str(data_config or self._data_config).strip()
        return self._submit_automatic_drift_task(
            reason=reason,
            data_config=resolved_data_config,
            event_action="MLOPS_DATA_DRIFT_REQUESTED",
        )

    def record_conf(self, conf: float) -> None:
        """喂入推理置信度（每帧）。"""
        self._sentinel.record(conf)

    def record_batch_conf(self, confs: List[float]) -> None:
        self._sentinel.record_batch(confs)

    def get_tasks(self) -> List[MLOpsTask]:
        with self._task_lock:
            return list(self._tasks)

    def get_sentinel_stats(self) -> dict:
        return self._sentinel.get_stats()

    def reset_auto_count(self) -> None:
        """重置自动训练计数器（允许继续自动触发）。"""
        self._auto_train_count = 0

    def update_config(self, model_path: str = "", data_config: str = "") -> None:
        if model_path:
            self._model_path = model_path
        if data_config:
            self._data_config = data_config

    # ------------------------------------------------------------------
    # 内部：漂移回调
    # ------------------------------------------------------------------

    def _on_drift_detected(self, event: DriftEvent) -> None:
        self._submit_automatic_drift_task(
            reason=f"drift(↓{event.drop_pct:.1f}%)",
            data_config=self._data_config,
            event_action="MLOPS_DRIFT_DETECTED",
        )

    def _submit_automatic_drift_task(
        self,
        *,
        reason: str,
        data_config: str,
        event_action: str,
    ) -> Optional[MLOpsTask]:
        if self._auto_train_count >= self._max_auto:
            logger.warning(
                f"[MLOps] 检测到漂移但已达最大自动训练次数 ({self._max_auto})，"
                f"请手动重置计数器"
            )
            event_bus.publish(
                "SYSTEM_OP",
                {
                    "action": "MLOPS_DRIFT_BLOCKED",
                    "status": "warning",
                    "message": f"MLOps: Drift detected but retraining blocked. Max auto trains ({self._max_auto}) reached.",
                    "params": {"max_auto": self._max_auto},
                },
                sender="AutonomousMLOps",
            )
            return None
        if not data_config:
            logger.warning("[MLOps] 检测到漂移但 data_config 未配置，跳过自动训练")
            return None

        task = self._create_task(
            reason=reason,
            data_config=data_config,
        )
        self._auto_train_count += 1
        logger.info(
            f"[MLOps] 漂移已触发自动训练任务 task_id={task.task_id} "
            f"[{self._auto_train_count}/{self._max_auto}]"
        )
        event_bus.publish(
            "SYSTEM_OP",
            {
                "action": event_action,
                "status": "triggered",
                "message": f"MLOps: Drift detected. Retraining task submitted: task_id={task.task_id}",
                "params": {
                    "task_id": task.task_id,
                    "reason": task.trigger_reason,
                    "data_config": task.data_config,
                },
            },
            sender="AutonomousMLOps",
        )
        return task

    def _ingest_data_drift_ticket(self) -> None:
        ticket_file = self._data_drift_ticket_file
        if ticket_file is None or not ticket_file.is_file():
            return
        try:
            payload = json.loads(ticket_file.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict) or payload.get("status") != "pending":
                return
            data_config = str(payload.get("data_config") or "").strip()
            if not data_config or not Path(data_config).expanduser().is_file():
                payload["status"] = "rejected"
                payload["error"] = "data_config 不存在或不是文件"
                serialized = json.dumps(payload, ensure_ascii=False, indent=2)
                if not atomic_write(
                    ticket_file,
                    serialized + "\n",
                    encoding="utf-8",
                ):
                    logger.error("[MLOps] 无法拒绝无效漂移重训请求: %s", ticket_file)
                return
            task = self.submit_data_drift_task(
                reason=str(payload.get("reason") or "data_drift"),
                data_config=str(Path(data_config).expanduser().resolve()),
            )
            if task is None:
                return
            payload["status"] = "queued"
            payload["task_id"] = task.task_id
            payload["queued_at"] = time.time()
            serialized = json.dumps(payload, ensure_ascii=False, indent=2)
            if not atomic_write(
                ticket_file,
                serialized + "\n",
                encoding="utf-8",
            ):
                logger.error("[MLOps] 无法更新漂移重训请求状态: %s", ticket_file)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("[MLOps] 读取漂移重训请求失败: %s", exc)

    def _create_task(self, reason: str, data_config: str) -> MLOpsTask:
        with self._task_lock:
            self._task_id_counter += 1
            task = MLOpsTask(
                task_id=self._task_id_counter,
                triggered_at=time.time(),
                trigger_reason=reason,
                data_config=data_config,
            )
            self._tasks.append(task)
        self._notify(task)
        return task

    # ------------------------------------------------------------------
    # 调度主循环
    # ------------------------------------------------------------------

    def _scheduler_loop(self) -> None:
        logger.info("[MLOps] 调度线程启动")
        while self._running:
            try:
                self._ingest_data_drift_ticket()
                pending = self._get_pending_tasks()
                if pending:
                    runnable_task = None
                    is_idle = self._in_idle_window()
                    for task in pending:
                        if task.trigger_reason == "manual" or is_idle:
                            runnable_task = task
                            break
                    if runnable_task:
                        self._execute_task(runnable_task)
                time.sleep(self._scheduler_interval)
            except Exception as exc:
                logger.error(f"[MLOps] 调度循环异常: {exc}", exc_info=True)
                time.sleep(self._scheduler_interval)
        logger.info("[MLOps] 调度线程已退出")

    def _in_idle_window(self) -> bool:
        hour = time.localtime().tm_hour
        if self._idle_start <= self._idle_end:
            return self._idle_start <= hour < self._idle_end
        return hour >= self._idle_start or hour < self._idle_end

    def _get_pending_tasks(self) -> List[MLOpsTask]:
        with self._task_lock:
            return [t for t in self._tasks if t.status == TaskStatus.PENDING]

    def _execute_task(self, task: MLOpsTask) -> None:
        task.status = TaskStatus.RUNNING
        task.started_at = time.time()
        self._notify(task)
        logger.info(
            f"[MLOps] 开始执行任务 task_id={task.task_id} reason={task.trigger_reason}"
        )
        event_bus.publish(
            "SYSTEM_OP",
            {
                "action": "MLOPS_TASK_START",
                "status": "running",
                "message": f"MLOps: Executing retraining task {task.task_id} (reason: {task.trigger_reason})",
                "params": {
                    "task_id": task.task_id,
                    "reason": task.trigger_reason,
                    "data_config": task.data_config,
                },
            },
            sender="AutonomousMLOps",
        )

        try:
            if not self._model_path:
                raise ValueError("model_path 未配置")
            if not Path(task.data_config).exists():
                raise FileNotFoundError(f"data_config 不存在: {task.data_config}")

            from yolov8.core.incremental_train import IncrementalTrainer

            try:
                from yolov8.utils.config import get_config

                cfg = get_config()
                epochs = int(cfg.get("gui.defaults.automl.epochs_per_trial", 30))
            except Exception:
                epochs = 30

            trainer = IncrementalTrainer(
                model_path=self._model_path,
                use_knowledge_distillation=True,
            )
            try:
                result = trainer.train_incremental(
                    new_data_config=task.data_config,
                    epochs=epochs,
                )
            finally:
                trainer.cleanup()
            task.result = result
            task.status = (
                TaskStatus.DONE if result.get("success") else TaskStatus.FAILED
            )
            task.error = result.get("error")

            if task.status == TaskStatus.DONE:
                new_weights = result.get("new_weights_path")
                if new_weights and Path(new_weights).exists():
                    logger.info(
                        f"[MLOps] 增量微调任务成功，开始热重载最新自演进权重: {new_weights}"
                    )
                    try:
                        from yolov8.core.inference.inference_engine import (
                            InferenceEngine,
                        )

                        count = InferenceEngine.reload_all_active_engines(
                            str(new_weights)
                        )
                        logger.info(
                            f"[MLOps] 成功将最新微调权重热重载到 {count} 个活跃推理实例中！"
                        )
                        event_bus.publish(
                            "SYSTEM_OP",
                            {
                                "action": "MLOPS_MODEL_RELOADED",
                                "status": "success",
                                "message": f"MLOps: New weights {new_weights} successfully reloaded into active engines.",
                                "params": {
                                    "weights_path": str(new_weights),
                                    "engine_count": count,
                                },
                            },
                            sender="AutonomousMLOps",
                        )
                    except Exception as e:
                        logger.error(f"[MLOps] 模型热更新广播失败: {e}", exc_info=True)

        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.error = str(exc)
            logger.error(f"[MLOps] 任务 {task.task_id} 执行失败: {exc}", exc_info=True)
        finally:
            task.finished_at = time.time()
            self._notify(task)
            logger.info(
                f"[MLOps] 任务 {task.task_id} 完成: "
                f"status={task.status.value} "
                f"耗时={task.duration_s:.0f}s"
            )
            event_bus.publish(
                "SYSTEM_OP",
                {
                    "action": "MLOPS_TASK_FINISHED",
                    "status": task.status.value,
                    "message": f"MLOps: Task {task.task_id} finished with status {task.status.value}. Duration: {task.duration_s:.1f}s.",
                    "params": {
                        "task_id": task.task_id,
                        "status": task.status.value,
                        "duration_s": task.duration_s,
                        "error": task.error,
                    },
                },
                sender="AutonomousMLOps",
            )

    def _notify(self, task: MLOpsTask) -> None:
        for cb in self._on_task_update_cbs:
            try:
                cb(task)
            except Exception as exc:
                logger.error(f"[MLOps] 任务回调异常: {exc}")


__all__ = ["AutonomousMLOps", "MLOpsTask", "TaskStatus"]
