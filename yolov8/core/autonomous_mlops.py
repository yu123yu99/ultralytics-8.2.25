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
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional

from yolov8.core.drift_sentinel import DriftEvent, DriftSentinel

logger = logging.getLogger(__name__)


# ── 任务状态 ──────────────────────────────────────────────────────────────────

class TaskStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    DONE      = "done"
    FAILED    = "failed"
    SKIPPED   = "skipped"


@dataclass
class MLOpsTask:
    """一次自治 MLOps 训练任务记录。"""
    task_id: int
    triggered_at: float
    trigger_reason: str            # "drift" / "manual" / "schedule"
    data_config: str               # YOLO yaml 数据集路径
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

    def __init__(
        self,
        model_path: str = "",
        data_config: str = "",
        idle_hour_start: int = 2,    # 空闲窗口开始小时（24h）
        idle_hour_end:   int = 6,    # 空闲窗口结束小时
        max_auto_trains: int = 5,    # 最多连续自动训练次数（防止死循环）
        drift_threshold_pct: float = 10.0,
    ) -> None:
        self._model_path = model_path
        self._data_config = data_config
        self._idle_start  = idle_hour_start
        self._idle_end    = idle_hour_end
        self._max_auto   = max_auto_trains

        self._tasks: List[MLOpsTask] = []
        self._task_lock = threading.Lock()
        self._task_id_counter = 0
        self._auto_train_count = 0

        # 回调
        self._on_task_update_cbs: List[Callable[[MLOpsTask], None]] = []

        # 漂移哨兵
        self._sentinel = DriftSentinel.instance(
            threshold_pct=drift_threshold_pct,
            cooldown_sec=3600,   # 每小时最多触发一次漂移告警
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
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            name="MLOpsScheduler",
            daemon=True
        )
        self._scheduler_thread.start()
        logger.info("[MLOps] 调度器已启动，空闲窗口: "
                    f"{self._idle_start:02d}:00 - {self._idle_end:02d}:00")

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
        if self._auto_train_count >= self._max_auto:
            logger.warning(
                f"[MLOps] 检测到漂移但已达最大自动训练次数 ({self._max_auto})，"
                f"请手动重置计数器"
            )
            return
        if not self._data_config:
            logger.warning("[MLOps] 检测到漂移但 data_config 未配置，跳过自动训练")
            return

        task = self._create_task(
            reason=f"drift(↓{event.drop_pct:.1f}%)",
            data_config=self._data_config,
        )
        self._auto_train_count += 1
        logger.info(
            f"[MLOps] 漂移已触发自动训练任务 task_id={task.task_id} "
            f"[{self._auto_train_count}/{self._max_auto}]"
        )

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
                time.sleep(60)   # 每分钟检查一次
            except Exception as exc:
                logger.error(f"[MLOps] 调度循环异常: {exc}", exc_info=True)
                time.sleep(60)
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
        logger.info(f"[MLOps] 开始执行任务 task_id={task.task_id} "
                    f"reason={task.trigger_reason}")

        try:
            if not self._model_path:
                raise ValueError("model_path 未配置")
            if not Path(task.data_config).exists():
                raise FileNotFoundError(f"data_config 不存在: {task.data_config}")

            from yolov8.core.incremental_train import IncrementalTrainer
            trainer = IncrementalTrainer(
                model_path=self._model_path,
                use_knowledge_distillation=True,
            )
            result = trainer.train_incremental(
                new_data_config=task.data_config,
                epochs=30,
            )
            task.result = result
            task.status = TaskStatus.DONE if result.get("success") else TaskStatus.FAILED
            task.error  = result.get("error")

        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.error  = str(exc)
            logger.error(f"[MLOps] 任务 {task.task_id} 执行失败: {exc}", exc_info=True)
        finally:
            task.finished_at = time.time()
            self._notify(task)
            logger.info(
                f"[MLOps] 任务 {task.task_id} 完成: "
                f"status={task.status.value} "
                f"耗时={task.duration_s:.0f}s"
            )

    def _notify(self, task: MLOpsTask) -> None:
        for cb in self._on_task_update_cbs:
            try:
                cb(task)
            except Exception as exc:
                logger.error(f"[MLOps] 任务回调异常: {exc}")


__all__ = ["AutonomousMLOps", "MLOpsTask", "TaskStatus"]
