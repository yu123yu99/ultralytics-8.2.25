#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任务调度器模块
提供任务调度和执行功能
"""

import time
import threading
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from queue import Queue, Empty
import uuid


class TaskStatus(Enum):
    """任务状态"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    """任务数据类"""

    task_id: str
    name: str
    func: Callable
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    schedule_time: Optional[datetime] = None
    interval: Optional[timedelta] = None
    max_retries: int = 0
    retry_delay: float = 1.0
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retry_count: int = 0


class TaskScheduler:
    """
    任务调度器
    支持延迟执行、定时执行和周期性任务
    """

    def __init__(self, max_workers: int = 4, logger: Optional[logging.Logger] = None):
        """
        初始化任务调度器

        Args:
            max_workers: 最大工作线程数
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.max_workers = max_workers

        # 任务存储
        self.tasks: Dict[str, Task] = {}
        self.task_queue: Queue = Queue()

        # 工作线程
        self.workers: List[threading.Thread] = []
        self.is_running = False
        self._stop_event = threading.Event()

        # ✅ 新增：调度统计
        self._total_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._cancelled_tasks = 0

        # ✅ 新增：任务依赖和优先级
        self.task_dependencies: Dict[str, List[str]] = {}  # {task_id: [dependency_task_ids]}
        self.task_priorities: Dict[str, int] = {}  # {task_id: priority} (数字越大优先级越高)

    def start(self):
        """启动调度器"""
        if self.is_running:
            return

        self.is_running = True
        self._stop_event.clear()

        # 启动工作线程
        for i in range(self.max_workers):
            worker = threading.Thread(target=self._worker_loop, name=f"TaskWorker-{i}", daemon=True)
            worker.start()
            self.workers.append(worker)

        # 启动调度线程
        scheduler_thread = threading.Thread(target=self._scheduler_loop, name="TaskScheduler", daemon=True)
        scheduler_thread.start()

        self.logger.info(f"任务调度器已启动，工作线程数: {self.max_workers}")

    def stop(self, wait: bool = True):
        """
        停止调度器

        Args:
            wait: 是否等待任务完成
        """
        if not self.is_running:
            return

        self.is_running = False
        self._stop_event.set()

        if wait:
            # 等待所有工作线程完成
            for worker in self.workers:
                worker.join(timeout=5.0)

        self.logger.info("任务调度器已停止")

    def submit(
        self,
        name: str,
        func: Callable,
        args: tuple = (),
        kwargs: dict = None,
        delay: Optional[float] = None,
        schedule_time: Optional[datetime] = None,
        interval: Optional[float] = None,
        max_retries: int = 0,
    ) -> str:
        """
        提交任务

        Args:
            name: 任务名称
            func: 要执行的函数
            args: 位置参数
            kwargs: 关键字参数
            delay: 延迟执行时间（秒）
            schedule_time: 计划执行时间
            interval: 执行间隔（秒，用于周期性任务）
            max_retries: 最大重试次数

        Returns:
            任务ID
        """
        task_id = str(uuid.uuid4())

        if schedule_time is None and delay is not None:
            schedule_time = datetime.now() + timedelta(seconds=delay)

        task = Task(
            task_id=task_id,
            name=name,
            func=func,
            args=args or (),
            kwargs=kwargs or {},
            schedule_time=schedule_time,
            interval=timedelta(seconds=interval) if interval else None,
            max_retries=max_retries,
        )

        self.tasks[task_id] = task
        self._total_tasks += 1

        if schedule_time is None or schedule_time <= datetime.now():
            # 立即执行
            self.task_queue.put(task)
        else:
            # 延迟执行，由调度线程处理
            pass

        self.logger.info(f"任务已提交: {name} (ID: {task_id})")
        return task_id

    # ✅ 新增：设置任务依赖
    def set_task_dependencies(self, task_id: str, dependencies: List[str]):
        """
        设置任务依赖

        Args:
            task_id: 任务ID
            dependencies: 依赖的任务ID列表
        """
        if task_id not in self.tasks:
            self.logger.warning(f"任务不存在: {task_id}")
            return

        # 验证依赖任务存在
        valid_dependencies = []
        for dep_id in dependencies:
            if dep_id in self.tasks:
                valid_dependencies.append(dep_id)
            else:
                self.logger.warning(f"依赖任务不存在: {dep_id}")

        self.task_dependencies[task_id] = valid_dependencies
        self.logger.info(f"任务依赖已设置: {task_id} -> {valid_dependencies}")

    # ✅ 新增：设置任务优先级
    def set_task_priority(self, task_id: str, priority: int):
        """
        设置任务优先级

        Args:
            task_id: 任务ID
            priority: 优先级（数字越大优先级越高）
        """
        if task_id not in self.tasks:
            self.logger.warning(f"任务不存在: {task_id}")
            return

        self.task_priorities[task_id] = priority
        self.logger.info(f"任务优先级已设置: {task_id} = {priority}")

    # ✅ 新增：检查任务依赖
    def _check_task_dependencies(self, task_id: str) -> bool:
        """
        检查任务依赖是否满足

        Args:
            task_id: 任务ID

        Returns:
            是否满足依赖
        """
        if task_id not in self.task_dependencies:
            return True  # 无依赖

        dependencies = self.task_dependencies[task_id]
        for dep_id in dependencies:
            dep_task = self.tasks.get(dep_id)
            if not dep_task:
                return False  # 依赖任务不存在

            if dep_task.status != TaskStatus.COMPLETED:
                return False  # 依赖任务未完成

        return True

    def cancel(self, task_id: str) -> bool:
        """
        取消任务

        Args:
            task_id: 任务ID

        Returns:
            是否成功取消
        """
        if task_id not in self.tasks:
            return False

        task = self.tasks[task_id]
        # ✅ 性能优化：使用set替代list
        if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
            return False

        task.status = TaskStatus.CANCELLED
        self._cancelled_tasks += 1
        self.logger.info(f"任务已取消: {task.name} (ID: {task_id})")
        return True

    def get_task(self, task_id: str) -> Optional[Task]:
        """获取任务"""
        return self.tasks.get(task_id)

    def list_tasks(self, status: Optional[TaskStatus] = None) -> List[Task]:
        """
        列出任务

        Args:
            status: 状态过滤

        Returns:
            任务列表
        """
        tasks = list(self.tasks.values())
        if status:
            tasks = [t for t in tasks if t.status == status]
        return tasks

    def _scheduler_loop(self):
        """调度循环"""
        while self.is_running:
            try:
                now = datetime.now()

                # 检查需要执行的任务（按优先级排序）
                pending_tasks = [
                    t
                    for t in self.tasks.values()
                    if t.status == TaskStatus.PENDING
                    and (t.schedule_time is None or t.schedule_time <= now)
                    and self._check_task_dependencies(t.task_id)
                ]

                # 按优先级排序
                pending_tasks.sort(key=lambda t: self.task_priorities.get(t.task_id, 0), reverse=True)

                for task in pending_tasks:
                    task.status = TaskStatus.RUNNING
                    self.task_queue.put(task)

                time.sleep(0.1)  # 避免CPU占用过高

            except Exception as e:
                self.logger.error(f"调度循环异常: {e}")

    def _worker_loop(self):
        """工作线程循环"""
        while self.is_running:
            try:
                task = self.task_queue.get(timeout=1.0)
                self._execute_task(task)
            except Empty:
                continue
            except Exception as e:
                self.logger.error(f"工作线程异常: {e}")

    def _execute_task(self, task: Task):
        """执行任务"""
        if task.status == TaskStatus.CANCELLED:
            return

        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now()

        try:
            result = task.func(*task.args, **task.kwargs)
            task.result = result
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            self._completed_tasks += 1

            # 如果是周期性任务，重新调度
            if task.interval:
                task.schedule_time = datetime.now() + task.interval
                task.status = TaskStatus.PENDING
                task.started_at = None
                task.completed_at = None
                task.retry_count = 0

            self.logger.info(f"任务完成: {task.name} (ID: {task.task_id})")

        except Exception as e:
            task.error = str(e)
            task.retry_count += 1

            if task.retry_count <= task.max_retries:
                # 重试
                task.status = TaskStatus.PENDING
                task.schedule_time = datetime.now() + timedelta(seconds=task.retry_delay)
                self.logger.warning(f"任务失败，将重试: {task.name} (ID: {task.task_id}), 错误: {e}")
            else:
                # 失败
                task.status = TaskStatus.FAILED
                task.completed_at = datetime.now()
                self._failed_tasks += 1
                self.logger.error(f"任务失败: {task.name} (ID: {task.task_id}), 错误: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取调度统计信息

        Returns:
            统计字典
        """
        return {
            "total_tasks": self._total_tasks,
            "completed_tasks": self._completed_tasks,
            "failed_tasks": self._failed_tasks,
            "cancelled_tasks": self._cancelled_tasks,
            "pending_tasks": len([t for t in self.tasks.values() if t.status == TaskStatus.PENDING]),
            "running_tasks": len([t for t in self.tasks.values() if t.status == TaskStatus.RUNNING]),
            "is_running": self.is_running,
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_tasks = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._cancelled_tasks = 0
        self.logger.info("任务调度器统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.stop(wait=True)
        return False


def create_task_scheduler(max_workers: int = 4, logger: Optional[logging.Logger] = None) -> TaskScheduler:
    """
    创建任务调度器实例

    Args:
        max_workers: 最大工作线程数
        logger: 日志记录器

    Returns:
        TaskScheduler实例
    """
    return TaskScheduler(max_workers, logger)
