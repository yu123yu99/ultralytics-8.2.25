#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强的多GPU推理模块
支持负载均衡、故障转移、动态资源分配
"""

import logging
import os
import time
import threading
from typing import Dict, List, Optional, Any, Callable, Tuple
from pathlib import Path
from dataclasses import dataclass
from collections import deque
from enum import Enum
import queue

from yolov8.utils.common.standardized_logger import get_logger

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from yolov8.utils.smart_load_balancer import SmartLoadBalancer, GPULoadInfo


class GPUStatus(Enum):
    """GPU状态"""

    AVAILABLE = "available"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"


@dataclass
class InferenceTask:
    """推理任务"""

    task_id: str
    source: str
    conf: float = 0.25
    iou: float = 0.45
    callback: Optional[Callable] = None
    retry_count: int = 0
    max_retries: int = 3


@dataclass
class GPUWorker:
    """GPU工作器"""

    gpu_id: int
    model: Any
    status: GPUStatus = GPUStatus.AVAILABLE
    current_task: Optional[InferenceTask] = None
    task_queue: queue.Queue = None
    thread: Optional[threading.Thread] = None
    error_count: int = 0
    total_inferences: int = 0
    total_time: float = 0.0

    def __post_init__(self):
        if self.task_queue is None:
            self.task_queue = queue.Queue()


class EnhancedMultiGPUInference:
    """
    增强的多GPU推理管理器
    支持负载均衡、故障转移、动态资源分配
    """

    def __init__(
        self,
        model_path: str,
        num_gpus: Optional[int] = None,
        load_balancing: str = "performance",
        logger=None,
        enable_failover: bool = True,
        health_check_interval: float = 5.0,
    ):
        """
        初始化多GPU推理管理器

        Args:
            model_path: 模型路径
            num_gpus: GPU数量（None则自动检测）
            load_balancing: 负载均衡策略 ('round_robin', 'least_loaded', 'performance')
            logger: 日志记录器
            enable_failover: 是否启用故障转移
            health_check_interval: 健康检查间隔（秒）
        """
        self.logger = logger or get_logger(__name__)
        self.model_path = model_path
        self.load_balancing = load_balancing
        self.enable_failover = enable_failover
        self.health_check_interval = health_check_interval

        # 检测可用GPU
        self.available_gpus = self._detect_gpus(num_gpus)
        if not self.available_gpus:
            raise RuntimeError("未检测到可用的GPU")

        self.logger.info(f"检测到 {len(self.available_gpus)} 个可用GPU: {self.available_gpus}")

        # 初始化GPU工作器
        self.gpu_workers: Dict[int, GPUWorker] = {}
        self._initialize_workers()

        # 负载均衡器
        self.load_balancer = SmartLoadBalancer(logger=self.logger)
        self.load_balancer.strategy = load_balancing

        # 任务管理
        self.task_counter = 0
        self.pending_tasks: Dict[str, InferenceTask] = {}
        self.completed_tasks: Dict[str, Any] = {}

        # 健康检查线程
        self.health_check_thread: Optional[threading.Thread] = None
        self.running = True

        # 启动健康检查
        if self.enable_failover:
            self._start_health_check()

        # 统计信息
        self._total_inferences = 0
        self._successful_inferences = 0
        self._failed_inferences = 0
        self._failover_count = 0

    def _detect_gpus(self, num_gpus: Optional[int]) -> List[int]:
        """检测可用GPU"""
        if not TORCH_AVAILABLE:
            self.logger.warning("PyTorch未安装，无法使用GPU")
            return []

        if not torch.cuda.is_available():
            self.logger.warning("CUDA不可用")
            return []

        available_count = torch.cuda.device_count()

        if num_gpus is None:
            num_gpus = available_count
        else:
            num_gpus = min(num_gpus, available_count)

        return list(range(num_gpus))

    def _initialize_workers(self):
        """初始化GPU工作器"""
        for gpu_id in self.available_gpus:
            try:
                # 加载模型到GPU
                if not YOLO_AVAILABLE:
                    raise ImportError("ultralytics未安装")

                model = YOLO(self.model_path)
                model.to(f"cuda:{gpu_id}")

                worker = GPUWorker(gpu_id=gpu_id, model=model, status=GPUStatus.AVAILABLE)

                # 启动工作线程
                worker.thread = threading.Thread(target=self._worker_loop, args=(worker,), daemon=True)
                worker.thread.start()

                self.gpu_workers[gpu_id] = worker
                self.logger.info(f"GPU {gpu_id} 工作器已初始化")

            except Exception as e:
                self.logger.error(f"初始化GPU {gpu_id} 失败: {e}")
                continue

    def _worker_loop(self, worker: GPUWorker):
        """工作器循环"""
        while self.running:
            try:
                # 从队列获取任务
                task = worker.task_queue.get(timeout=1.0)

                if task is None:  # 停止信号
                    break

                worker.status = GPUStatus.BUSY
                worker.current_task = task

                # 执行推理
                start_time = time.time()
                result = self._execute_inference(worker, task)
                inference_time = time.time() - start_time

                worker.total_inferences += 1
                worker.total_time += inference_time

                if result is not None:
                    self._successful_inferences += 1
                    self.completed_tasks[task.task_id] = result

                    # 调用回调
                    if task.callback:
                        try:
                            task.callback(result)
                        except Exception as e:
                            self.logger.warning(f"回调函数执行失败: {e}")
                else:
                    self._failed_inferences += 1
                    worker.error_count += 1

                    # 故障转移
                    if self.enable_failover and task.retry_count < task.max_retries:
                        self._failover_task(task)

                worker.status = GPUStatus.AVAILABLE
                worker.current_task = None
                worker.task_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"GPU {worker.gpu_id} 工作器错误: {e}")
                worker.status = GPUStatus.ERROR
                worker.error_count += 1

                if worker.current_task:
                    task = worker.current_task
                    worker.current_task = None
                    if self.enable_failover and task.retry_count < task.max_retries:
                        self._failover_task(task)

                worker.status = GPUStatus.AVAILABLE

    def _execute_inference(self, worker: GPUWorker, task: InferenceTask) -> Optional[Any]:
        """执行推理"""
        try:
            result = worker.model.predict(
                source=task.source, conf=task.conf, iou=task.iou, device=f"cuda:{worker.gpu_id}", verbose=False
            )
            return result
        except Exception as e:
            self.logger.error(f"GPU {worker.gpu_id} 推理失败: {e}")
            return None

    def _failover_task(self, task: InferenceTask):
        """故障转移任务"""
        task.retry_count += 1
        self._failover_count += 1

        # 选择新的GPU（排除当前失败的GPU）
        failed_gpu_id = None
        if hasattr(task, "current_gpu_id"):
            failed_gpu_id = task.current_gpu_id

        available_workers = [
            w
            for w in self.gpu_workers.values()
            if w.status == GPUStatus.AVAILABLE and (failed_gpu_id is None or w.gpu_id != failed_gpu_id)
        ]

        if available_workers:
            # 选择负载最低的GPU
            best_worker = min(available_workers, key=lambda w: w.error_count)
            best_worker.task_queue.put(task)
            self.logger.info(f"任务 {task.task_id} 故障转移到 GPU {best_worker.gpu_id}")
        else:
            self.logger.warning(f"任务 {task.task_id} 故障转移失败：无可用GPU")

    def _start_health_check(self):
        """启动健康检查"""

        def health_check_loop():
            while self.running:
                try:
                    for _ in range(int(self.health_check_interval * 10)):
                        if not self.running:
                            return
                        time.sleep(0.1)
                    self._check_gpu_health()
                except Exception as e:
                    self.logger.error(f"健康检查错误: {e}")

        self.health_check_thread = threading.Thread(target=health_check_loop, daemon=True)
        self.health_check_thread.start()

    def _check_gpu_health(self):
        """检查GPU健康状态"""
        if not TORCH_AVAILABLE:
            return

        for gpu_id, worker in self.gpu_workers.items():
            try:
                # 检查GPU是否可用
                if not torch.cuda.is_available() or gpu_id >= torch.cuda.device_count():
                    worker.status = GPUStatus.OFFLINE
                    continue

                # 获取GPU信息
                if hasattr(torch.cuda, "get_device_properties"):
                    props = torch.cuda.get_device_properties(gpu_id)
                    memory_total = props.total_memory / (1024**2)  # MB
                else:
                    memory_total = 0

                memory_allocated = torch.cuda.memory_allocated(gpu_id) / (1024**2)  # MB

                # 更新负载信息
                load_info = GPULoadInfo(
                    gpu_id=gpu_id,
                    utilization=0.0,  # 简化版，实际需要nvidia-ml-py
                    memory_used_mb=memory_allocated,
                    memory_total_mb=memory_total,
                    performance_score=1.0 - (memory_allocated / max(memory_total, 1)),
                )

                self.load_balancer.update_gpu_load(gpu_id, load_info)

                # 检查错误率
                if worker.error_count > 10:
                    worker.status = GPUStatus.ERROR
                    self.logger.warning(f"GPU {gpu_id} 错误率过高，标记为错误状态")

            except Exception as e:
                self.logger.warning(f"检查GPU {gpu_id} 健康状态失败: {e}")
                worker.status = GPUStatus.ERROR

    def predict(
        self, source: str, conf: float = 0.25, iou: float = 0.45, callback: Optional[Callable] = None, **kwargs
    ) -> Optional[Any]:
        """
        执行推理

        Args:
            source: 输入源（图像路径、视频路径等）
            conf: 置信度阈值
            iou: IoU阈值
            callback: 回调函数
            **kwargs: 其他参数

        Returns:
            推理结果
        """
        # 创建任务
        self.task_counter += 1
        task_id = f"task_{self.task_counter}"

        task = InferenceTask(task_id=task_id, source=source, conf=conf, iou=iou, callback=callback)

        self.pending_tasks[task_id] = task

        # 选择GPU
        available_workers = [w for w in self.gpu_workers.values() if w.status == GPUStatus.AVAILABLE]

        if not available_workers:
            self.logger.error("没有可用的GPU工作器")
            return None

        # 使用负载均衡器选择GPU
        if self.load_balancing == "round_robin":
            worker = available_workers[self._total_inferences % len(available_workers)]
        elif self.load_balancing == "least_loaded":
            worker = min(available_workers, key=lambda w: w.error_count)
        else:  # performance
            gpu_ids = [w.gpu_id for w in available_workers]
            best_gpu_id = self.load_balancer.select_best_gpu(gpu_ids)
            worker = self.gpu_workers[best_gpu_id]

        # 提交任务
        worker.task_queue.put(task)
        self._total_inferences += 1

        # 等待结果（简化版，实际应该使用异步）
        max_wait = 60.0  # 最大等待60秒
        start_time = time.time()

        while task_id not in self.completed_tasks:
            if time.time() - start_time > max_wait:
                self.logger.error(f"任务 {task_id} 超时")
                return None
            time.sleep(0.1)

        result = self.completed_tasks.pop(task_id)
        return result

    def predict_batch(self, sources: List[str], conf: float = 0.25, iou: float = 0.45, **kwargs) -> List[Any]:
        """
        批量推理

        Args:
            sources: 输入源列表
            conf: 置信度阈值
            iou: IoU阈值
            **kwargs: 其他参数

        Returns:
            推理结果列表
        """
        results = []
        for source in sources:
            result = self.predict(source, conf=conf, iou=iou, **kwargs)
            results.append(result)
        return results

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        gpu_stats = {}
        for gpu_id, worker in self.gpu_workers.items():
            avg_time = worker.total_time / max(worker.total_inferences, 1)
            gpu_stats[gpu_id] = {
                "status": worker.status.value,
                "total_inferences": worker.total_inferences,
                "error_count": worker.error_count,
                "average_inference_time": avg_time,
            }

        return {
            "total_inferences": self._total_inferences,
            "successful_inferences": self._successful_inferences,
            "failed_inferences": self._failed_inferences,
            "failover_count": self._failover_count,
            "gpu_statistics": gpu_stats,
            "load_balancer_stats": self.load_balancer.get_statistics(),
        }

    def cleanup(self):
        """清理资源"""
        self.running = False

        # 停止所有工作器
        for worker in self.gpu_workers.values():
            worker.task_queue.put(None)  # 停止信号
            if worker.thread:
                worker.thread.join(timeout=5.0)

        self.logger.info("多GPU推理管理器已清理")


def create_multi_gpu_inference(
    model_path: str,
    num_gpus: Optional[int] = None,
    load_balancing: str = "performance",
    logger: Optional[logging.Logger] = None,
    enable_failover: bool = True,
) -> EnhancedMultiGPUInference:
    """
    创建多GPU推理管理器实例

    Args:
        model_path: 模型路径
        num_gpus: GPU数量
        load_balancing: 负载均衡策略
        logger: 日志记录器
        enable_failover: 是否启用故障转移

    Returns:
        EnhancedMultiGPUInference实例
    """
    return EnhancedMultiGPUInference(
        model_path=model_path,
        num_gpus=num_gpus,
        load_balancing=load_balancing,
        logger=logger,
        enable_failover=enable_failover,
    )




    def predict(
        self, source: str, conf: float = 0.25, iou: float = 0.45, callback: Optional[Callable] = None, **kwargs
    ) -> Optional[Any]:
        """
        执行推理

        Args:
            source: 输入源（图像路径、视频路径等）
            conf: 置信度阈值
            iou: IoU阈值
            callback: 回调函数
            **kwargs: 其他参数

        Returns:
            推理结果
        """
        # 创建任务
        self.task_counter += 1
        task_id = f"task_{self.task_counter}"

        task = InferenceTask(task_id=task_id, source=source, conf=conf, iou=iou, callback=callback)

        self.pending_tasks[task_id] = task

        # 选择GPU
        available_workers = [w for w in self.gpu_workers.values() if w.status == GPUStatus.AVAILABLE]

        if not available_workers:
            self.logger.error("没有可用的GPU工作器")
            return None

        # 使用负载均衡器选择GPU
        if self.load_balancing == "round_robin":
            worker = available_workers[self._total_inferences % len(available_workers)]
        elif self.load_balancing == "least_loaded":
            worker = min(available_workers, key=lambda w: w.error_count)
        else:  # performance
            gpu_ids = [w.gpu_id for w in available_workers]
            best_gpu_id = self.load_balancer.select_best_gpu(gpu_ids)
            worker = self.gpu_workers[best_gpu_id]

        # 提交任务
        worker.task_queue.put(task)
        self._total_inferences += 1

        # 等待结果（简化版，实际应该使用异步）
        max_wait = 60.0  # 最大等待60秒
        start_time = time.time()

        while task_id not in self.completed_tasks:
            if time.time() - start_time > max_wait:
                self.logger.error(f"任务 {task_id} 超时")
                return None
            time.sleep(0.1)

        result = self.completed_tasks.pop(task_id)
        return result

    def predict_batch(self, sources: List[str], conf: float = 0.25, iou: float = 0.45, **kwargs) -> List[Any]:
        """
        批量推理

        Args:
            sources: 输入源列表
            conf: 置信度阈值
            iou: IoU阈值
            **kwargs: 其他参数

        Returns:
            推理结果列表
        """
        results = []
        for source in sources:
            result = self.predict(source, conf=conf, iou=iou, **kwargs)
            results.append(result)
        return results

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        gpu_stats = {}
        for gpu_id, worker in self.gpu_workers.items():
            avg_time = worker.total_time / max(worker.total_inferences, 1)
            gpu_stats[gpu_id] = {
                "status": worker.status.value,
                "total_inferences": worker.total_inferences,
                "error_count": worker.error_count,
                "average_inference_time": avg_time,
            }

        return {
            "total_inferences": self._total_inferences,
            "successful_inferences": self._successful_inferences,
            "failed_inferences": self._failed_inferences,
            "failover_count": self._failover_count,
            "gpu_statistics": gpu_stats,
            "load_balancer_stats": self.load_balancer.get_statistics(),
        }

    def cleanup(self):
        """清理资源"""
        self.running = False

        # 停止所有工作器
        for worker in self.gpu_workers.values():
            worker.task_queue.put(None)  # 停止信号
            if worker.thread:
                worker.thread.join(timeout=5.0)

        self.logger.info("多GPU推理管理器已清理")


def create_multi_gpu_inference(
    model_path: str,
    num_gpus: Optional[int] = None,
    load_balancing: str = "performance",
    logger: Optional[logging.Logger] = None,
    enable_failover: bool = True,
) -> EnhancedMultiGPUInference:
    """
    创建多GPU推理管理器实例

    Args:
        model_path: 模型路径
        num_gpus: GPU数量
        load_balancing: 负载均衡策略
        logger: 日志记录器
        enable_failover: 是否启用故障转移

    Returns:
        EnhancedMultiGPUInference实例
    """
    return EnhancedMultiGPUInference(
        model_path=model_path,
        num_gpus=num_gpus,
        load_balancing=load_balancing,
        logger=logger,
        enable_failover=enable_failover,
    )
