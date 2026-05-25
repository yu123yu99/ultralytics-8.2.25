#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任务队列管理器
支持优先级队列、并发控制、任务重试等功能
"""

import time
import threading
import logging
from typing import Dict, List, Optional, Any, Callable, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from queue import PriorityQueue, Queue
from collections import deque
import uuid

from yolov8.utils.common.standardized_logger import get_logger


class TaskPriority(Enum):
    """任务优先级"""

    LOW = 3
    NORMAL = 2
    HIGH = 1
    CRITICAL = 0


class TaskStatus(Enum):
    """任务状态"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    """任务"""

    task_id: str
    func: Callable
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    max_retries: int = 0
    timeout: Optional[float] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    retry_count: int = 0


class TaskQueue:
    """
    任务队列管理器
    支持优先级队列、并发控制、任务重试
    """

    def __init__(self, max_workers: int = 4, max_queue_size: int = 1000, logger=None):
        """
        初始化任务队列管理器

        Args:
            max_workers: 最大工作线程数
            max_queue_size: 最大队列大小
            logger: 日志记录器
        """
        self.max_workers = max_workers
        self.max_queue_size = max_queue_size
        self.logger = logger or get_logger(__name__)

        # 优先级队列
        self.task_queue: PriorityQueue = PriorityQueue(maxsize=max_queue_size)

        # 任务字典 {task_id: Task}
        self.tasks: Dict[str, Task] = {}

        # 工作线程
        self.workers: List[threading.Thread] = []
        self.is_running = False
        self._stop_event = threading.Event()

        # 统计信息
        self._total_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._cancelled_tasks = 0

    def start(self):
        """启动任务队列"""
        if self.is_running:
            return

        self.is_running = True
        self._stop_event.clear()

        # 创建工作线程
        for i in range(self.max_workers):
            worker = threading.Thread(target=self._worker_loop, name=f"TaskWorker-{i}", daemon=True)
            worker.start()
            self.workers.append(worker)

        self.logger.info(f"任务队列已启动: {self.max_workers} 个工作线程")

    def stop(self, wait: bool = True):
        """
        停止任务队列

        Args:
            wait: 是否等待所有任务完成
        """
        if not self.is_running:
            return

        self.is_running = False
        self._stop_event.set()

        if wait:
            # 等待所有工作线程完成
            for worker in self.workers:
                worker.join(timeout=5.0)

        self.workers.clear()
        self.logger.info("任务队列已停止")

    def submit(
        self,
        func: Callable,
        *args,
        priority: TaskPriority = TaskPriority.NORMAL,
        max_retries: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> str:
        """提交任务"""
        task_id = str(uuid.uuid4())

        task = Task(
            task_id=task_id,
            func=func,
            args=args,
            kwargs=kwargs,
            priority=priority,
            max_retries=max_retries,
            timeout=timeout,
        )

        self.tasks[task_id] = task
        self.task_queue.put((priority.value, task.created_at, task_id))
        self._total_tasks += 1
        
        # 🔴 [品控级防溢出清理] 清除历史账簿，保护字典不被积压吃塌 OOM
        self._cleanup_old_tasks()

        self.logger.debug(f"任务已提交: {task_id} (优先级: {priority.name})")

        return task_id

    def _cleanup_old_tasks(self):
        """定期裁剪已经完成、失败或取消的陈旧任务记录，保留阀值设为 max_queue_size * 2"""
        retention_limit = self.max_queue_size * 2
        
        if len(self.tasks) <= retention_limit:
            return
            
        # 筛选出可以被淘汰的结束态任务，按完成时间早的在前
        finished_tasks = sorted(
            [t for t in self.tasks.values() if t.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}],
            key=lambda t: t.completed_at or t.created_at
        )
        
        # 淘汰溢出的旧记录
        overflow = len(self.tasks) - retention_limit
        if overflow > 0 and finished_tasks:
            for old_task in finished_tasks[:overflow]:
                self.tasks.pop(old_task.task_id, None)

    def _worker_loop(self):
        """工作线程循环"""
        while self.is_running or not self.task_queue.empty():
            try:
                # 从队列获取任务（带超时）
                try:
                    _, _, task_id = self.task_queue.get(timeout=1.0)
                except Exception as e:
                    # 队列获取超时或失败，继续下一轮循环（预期行为）
                    continue

                task = self.tasks.get(task_id)
                if not task:
                    continue

                # 执行任务
                self._execute_task(task)

            except Exception as e:
                self.logger.error(f"工作线程错误: {e}")

    def _execute_task(self, task: Task):
        """执行任务"""
        task.status = TaskStatus.RUNNING
        task.started_at = time.time()

        try:
            # 执行任务（带超时）
            if task.timeout:
                import concurrent.futures
                # 在子线程中安全实现超时，不使用会使整个工作池崩溃的 signal.SIGALRM
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(task.func, *task.args, **task.kwargs)
                    try:
                        result = future.result(timeout=task.timeout)
                    except concurrent.futures.TimeoutError:
                        raise TimeoutError(f"任务超时: {task.timeout}秒")
            else:
                result = task.func(*task.args, **task.kwargs)
                
            task.result = result
            task.status = TaskStatus.COMPLETED
            self._completed_tasks += 1
            self.logger.debug(f"任务完成: {task.task_id}")

        except Exception as e:
            task.error = str(e)

            # 重试
            if task.retry_count < task.max_retries:
                task.retry_count += 1
                task.status = TaskStatus.PENDING
                self.logger.warning(f"任务失败，重试 ({task.retry_count}/{task.max_retries}): {task.task_id}")
                self.task_queue.put((task.priority.value, time.time(), task.task_id))
            else:
                task.status = TaskStatus.FAILED
                self._failed_tasks += 1
                self.logger.error(f"任务失败: {task.task_id}, 错误: {e}")

        finally:
            task.completed_at = time.time()

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务状态"""
        task = self.tasks.get(task_id)
        if not task:
            return None

        return {
            "task_id": task.task_id,
            "status": task.status.value,
            "priority": task.priority.name,
            "created_at": task.created_at,
            "started_at": task.started_at,
            "completed_at": task.completed_at,
            "retry_count": task.retry_count,
            "error": task.error,
        }

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        task = self.tasks.get(task_id)
        if not task:
            return False

        if task.status == TaskStatus.PENDING:
            task.status = TaskStatus.CANCELLED
            self._cancelled_tasks += 1
            return True

        return False

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        pending_count = sum(1 for t in self.tasks.values() if t.status == TaskStatus.PENDING)
        running_count = sum(1 for t in self.tasks.values() if t.status == TaskStatus.RUNNING)

        return {
            "total_tasks": self._total_tasks,
            "completed_tasks": self._completed_tasks,
            "failed_tasks": self._failed_tasks,
            "cancelled_tasks": self._cancelled_tasks,
            "pending_tasks": pending_count,
            "running_tasks": running_count,
            "queue_size": self.task_queue.qsize(),
            "max_workers": self.max_workers,
            "is_running": self.is_running,
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._cancelled_tasks = 0

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.stop()
        return False


def create_task_queue(
    max_workers: int = 4, max_queue_size: int = 1000, logger: Optional[logging.Logger] = None
) -> TaskQueue:
    """
    创建任务队列实例

    Args:
        max_workers: 最大工作线程数
        max_queue_size: 最大队列大小
        logger: 日志记录器

    Returns:
        TaskQueue实例
    """
    return TaskQueue(max_workers, max_queue_size, logger)
