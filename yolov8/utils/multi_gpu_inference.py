"""Concurrent multi-GPU inference with load balancing and failover."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.multi_gpu_inference_config import (
    MultiGPUInferenceSettings,
    canonicalize_load_balancing,
    load_multi_gpu_inference_settings,
)
from yolov8.utils.multi_gpu_inference_types import GPUStatus, GPUWorker, InferenceTask
from yolov8.utils.smart_load_balancer import GPULoadInfo, SmartLoadBalancer

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return number


class EnhancedMultiGPUInference:
    """Manage one inference worker per CUDA device."""

    def __init__(
        self,
        model_path: str | None = None,
        num_gpus: int | None = None,
        load_balancing: str | None = None,
        logger: logging.Logger | None = None,
        enable_failover: bool | None = None,
        health_check_interval: float | None = None,
        *,
        config: Any = None,
        settings: MultiGPUInferenceSettings | None = None,
        model_factory: Callable[[str | None], Any] | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        self.logger = logger or get_logger(__name__)
        self.settings = settings or load_multi_gpu_inference_settings(config)
        self._config = config
        self._requested_model_path = self._validate_model_path(model_path)
        self.model_path = self._validate_model_path(model_path)
        self.load_balancing = canonicalize_load_balancing(
            load_balancing or self.settings.load_balancing
        )
        self.enable_failover = self._resolve_boolean(
            enable_failover,
            self.settings.enable_failover,
            "enable_failover",
        )
        self.health_check_interval = _positive_float(
            health_check_interval
            if health_check_interval is not None
            else self.settings.health_check_interval_seconds,
            "health_check_interval",
        )
        self._validate_num_gpus(num_gpus)
        self._runtime_factory = runtime_factory
        self._model_factory = model_factory

        self._state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self.running = False
        self.task_counter = 0
        self.pending_tasks: dict[str, InferenceTask] = {}
        self.completed_tasks: dict[str, Any] = {}
        self.gpu_workers: dict[int, GPUWorker] = {}
        self.health_check_thread: threading.Thread | None = None
        self._total_inferences = 0
        self._successful_inferences = 0
        self._failed_inferences = 0
        self._failover_count = 0

        self.load_balancer = SmartLoadBalancer(logger=self.logger)
        self.load_balancer.strategy = self.load_balancing
        self.available_gpus = self._detect_gpus(num_gpus)
        if not self.available_gpus:
            raise RuntimeError("未检测到可用的GPU")

        self._initialize_workers()
        if not self.gpu_workers:
            raise RuntimeError("所有GPU工作器初始化失败")

        self.available_gpus = sorted(self.gpu_workers)
        self.running = True
        self._start_workers()
        if self.enable_failover:
            self._start_health_check()
        self.logger.info(
            "多GPU推理已启动: devices=%s strategy=%s",
            self.available_gpus,
            self.load_balancing,
        )

    @staticmethod
    def _validate_model_path(model_path: Any) -> str | None:
        if model_path is None:
            return None
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("model_path must be a non-empty string or None")
        return model_path.strip()

    @staticmethod
    def _validate_num_gpus(num_gpus: int | None) -> None:
        if num_gpus is None:
            return
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus <= 0:
            raise ValueError("num_gpus must be a positive integer")

    @staticmethod
    def _resolve_boolean(value: Any, fallback: bool, name: str) -> bool:
        resolved = fallback if value is None else value
        if not isinstance(resolved, bool):
            raise ValueError(f"{name} must be a boolean")
        return resolved

    @staticmethod
    def _default_model_factory(
        model_path: str | None,
        *,
        config: Any = None,
        device: str | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> RawInferenceRuntime:
        return load_raw_inference_runtime(
            model_path,
            config,
            device=device,
            runtime_factory=runtime_factory,
        )

    @staticmethod
    def _close_model(model: Any) -> None:
        close = getattr(model, "close", None) or getattr(model, "release", None)
        if callable(close):
            close()

    def _detect_gpus(self, num_gpus: int | None) -> list[int]:
        if not TORCH_AVAILABLE:
            self.logger.warning("PyTorch未安装，无法使用GPU")
            return []
        if not torch.cuda.is_available():
            self.logger.warning("CUDA不可用")
            return []
        available_count = int(torch.cuda.device_count())
        selected_count = available_count if num_gpus is None else min(num_gpus, available_count)
        return list(range(selected_count))

    def _initialize_workers(self) -> None:
        for gpu_id in self.available_gpus:
            model = None
            try:
                device = f"cuda:{gpu_id}"
                model = (
                    self._model_factory(self._requested_model_path)
                    if self._model_factory is not None
                    else self._default_model_factory(
                        self._requested_model_path,
                        config=self._config,
                        device=device,
                        runtime_factory=self._runtime_factory,
                    )
                )
                move = getattr(model, "to", None)
                if callable(move):
                    moved_model = move(device)
                    if moved_model is not None:
                        model = moved_model
                active_model_path = getattr(model, "active_model_path", None)
                if self.model_path is None and active_model_path:
                    self.model_path = str(active_model_path)
                self.gpu_workers[gpu_id] = GPUWorker(gpu_id=gpu_id, model=model)
            except Exception as exc:
                try:
                    self._close_model(model)
                except Exception:
                    self.logger.debug(
                        "释放初始化失败的 GPU %s 模型时出错",
                        gpu_id,
                        exc_info=True,
                    )
                self.logger.error("初始化GPU %s 失败: %s", gpu_id, exc)

    def _start_workers(self) -> None:
        for worker in self.gpu_workers.values():
            worker.thread = threading.Thread(
                target=self._worker_loop,
                args=(worker,),
                name=f"multi-gpu-worker-{worker.gpu_id}",
                daemon=True,
            )
            worker.thread.start()

    def _worker_loop(self, worker: GPUWorker) -> None:
        while not self._stop_event.is_set():
            try:
                task = worker.task_queue.get(
                    timeout=self.settings.worker_queue_timeout_seconds
                )
            except queue.Empty:
                continue

            try:
                if task is None:
                    return
                if task.cancelled:
                    continue
                self._run_task(worker, task)
            except Exception as exc:
                self.logger.exception("GPU %s 工作器错误: %s", worker.gpu_id, exc)
                self._handle_failed_attempt(worker, task, str(exc))
            finally:
                worker.task_queue.task_done()

    def _run_task(self, worker: GPUWorker, task: InferenceTask) -> None:
        with self._state_lock:
            worker.status = GPUStatus.BUSY
            worker.current_task = task
            task.current_gpu_id = worker.gpu_id

        started_at = time.monotonic()
        try:
            result = worker.model.predict(
                source=task.source,
                conf=task.conf,
                iou=task.iou,
                device=f"cuda:{worker.gpu_id}",
                verbose=False,
                **task.kwargs,
            )
        except Exception as exc:
            self.logger.error("GPU %s 推理失败: %s", worker.gpu_id, exc)
            self._handle_failed_attempt(worker, task, str(exc))
            return

        elapsed = time.monotonic() - started_at
        with self._state_lock:
            worker.total_inferences += 1
            worker.total_time += elapsed
            worker.status = (
                GPUStatus.AVAILABLE if self.running else GPUStatus.OFFLINE
            )
            worker.current_task = None
        self._finish_task(task, result=result)

    def _handle_failed_attempt(
        self,
        worker: GPUWorker,
        task: InferenceTask | None,
        error: str,
    ) -> None:
        with self._state_lock:
            worker.total_inferences += 1
            worker.error_count += 1
            worker.status = (
                GPUStatus.AVAILABLE if self.running else GPUStatus.OFFLINE
            )
            worker.current_task = None
        if task is None or task.cancelled:
            return
        if self.enable_failover and task.retry_count < task.max_retries:
            task.retry_count += 1
            if self._schedule_task(task, excluded_gpu_id=worker.gpu_id):
                with self._state_lock:
                    self._failover_count += 1
                return
        self._finish_task(task, error=error)

    def _available_workers(self) -> list[GPUWorker]:
        return [
            worker
            for worker in self.gpu_workers.values()
            if worker.status == GPUStatus.AVAILABLE
            and worker.thread is not None
            and worker.thread.is_alive()
        ]

    def _select_worker(
        self,
        workers: list[GPUWorker],
        excluded_gpu_id: int | None = None,
    ) -> GPUWorker | None:
        if excluded_gpu_id is not None:
            alternatives = [worker for worker in workers if worker.gpu_id != excluded_gpu_id]
            if alternatives:
                workers = alternatives
        if not workers:
            return None
        if self.load_balancing == "round_robin":
            return workers[self._total_inferences % len(workers)]
        if self.load_balancing == "least_loaded":
            return min(
                workers,
                key=lambda worker: (worker.task_queue.qsize(), worker.error_count),
            )
        minimum_queue_size = min(worker.task_queue.qsize() for worker in workers)
        workers = [
            worker
            for worker in workers
            if worker.task_queue.qsize() == minimum_queue_size
        ]
        gpu_ids = [worker.gpu_id for worker in workers]
        selected_gpu_id = self.load_balancer.select_best_gpu(gpu_ids)
        return self.gpu_workers.get(selected_gpu_id)

    def _schedule_task(
        self,
        task: InferenceTask,
        excluded_gpu_id: int | None = None,
    ) -> bool:
        with self._state_lock:
            if not self.running or task.cancelled:
                return False
            worker = self._select_worker(
                self._available_workers(),
                excluded_gpu_id=excluded_gpu_id,
            )
            if worker is None:
                return False
            worker.task_queue.put(task)
            return True

    def _finish_task(
        self,
        task: InferenceTask,
        *,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        callback = None
        with self._state_lock:
            if task.cancelled or task.completion_event.is_set():
                return
            task.result = result
            task.error = error
            self.pending_tasks.pop(task.task_id, None)
            self.completed_tasks[task.task_id] = result
            if error is None:
                self._successful_inferences += 1
                callback = task.callback
            else:
                self._failed_inferences += 1
            task.completion_event.set()
        if callback is not None:
            try:
                callback(result)
            except Exception as exc:
                self.logger.warning("回调函数执行失败: %s", exc)

    def predict(
        self,
        source: Any,
        conf: float | None = None,
        iou: float | None = None,
        callback: Callable[[Any], None] | None = None,
        **kwargs: Any,
    ) -> Any | None:
        if source is None or (isinstance(source, str) and not source.strip()):
            raise ValueError("source must not be empty")
        confidence = _probability(
            self.settings.default_confidence if conf is None else conf,
            "conf",
        )
        iou_threshold = _probability(
            self.settings.default_iou if iou is None else iou,
            "iou",
        )
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        reserved_kwargs = {"source", "conf", "iou", "device", "verbose"}
        duplicate_kwargs = reserved_kwargs.intersection(kwargs)
        if duplicate_kwargs:
            raise ValueError(
                f"reserved prediction arguments: {sorted(duplicate_kwargs)}"
            )

        with self._state_lock:
            if not self.running:
                raise RuntimeError("multi-GPU inference manager is closed")
            self.task_counter += 1
            task_id = f"task_{self.task_counter}"
            task = InferenceTask(
                task_id=task_id,
                source=source,
                conf=confidence,
                iou=iou_threshold,
                callback=callback,
                kwargs=dict(kwargs),
                max_retries=self.settings.max_retries,
            )
            self.pending_tasks[task_id] = task
            self._total_inferences += 1

        if not self._schedule_task(task):
            self._finish_task(task, error="没有可用的GPU工作器")

        completed = task.completion_event.wait(
            timeout=self.settings.prediction_timeout_seconds
        )
        if not completed:
            with self._state_lock:
                if not task.completion_event.is_set():
                    task.cancelled = True
                    task.error = "推理超时"
                    self.pending_tasks.pop(task.task_id, None)
                    self.completed_tasks.pop(task.task_id, None)
                    self._failed_inferences += 1
                    task.completion_event.set()
                    self.logger.error("任务 %s 超时", task.task_id)

        with self._state_lock:
            self.completed_tasks.pop(task.task_id, None)
            return None if task.error is not None else task.result

    def predict_batch(
        self,
        sources: list[Any],
        conf: float | None = None,
        iou: float | None = None,
        **kwargs: Any,
    ) -> list[Any | None]:
        if not isinstance(sources, list):
            raise TypeError("sources must be a list")
        if not sources:
            return []
        with ThreadPoolExecutor(
            max_workers=min(len(sources), len(self.gpu_workers)),
            thread_name_prefix="multi-gpu-batch",
        ) as executor:
            futures = [
                executor.submit(
                    self.predict,
                    source,
                    conf=conf,
                    iou=iou,
                    **kwargs,
                )
                for source in sources
            ]
            return [future.result() for future in futures]

    def _start_health_check(self) -> None:
        self.health_check_thread = threading.Thread(
            target=self._health_check_loop,
            name="multi-gpu-health-check",
            daemon=True,
        )
        self.health_check_thread.start()

    def _health_check_loop(self) -> None:
        while not self._stop_event.wait(self.health_check_interval):
            try:
                self._check_gpu_health()
            except Exception as exc:
                self.logger.error("健康检查错误: %s", exc)

    def _check_gpu_health(self) -> None:
        if not TORCH_AVAILABLE:
            return
        for gpu_id, worker in self.gpu_workers.items():
            try:
                if not torch.cuda.is_available() or gpu_id >= torch.cuda.device_count():
                    worker.status = GPUStatus.OFFLINE
                    continue
                properties = torch.cuda.get_device_properties(gpu_id)
                memory_total = float(properties.total_memory) / (1024**2)
                memory_allocated = float(torch.cuda.memory_allocated(gpu_id)) / (1024**2)
                load_info = GPULoadInfo(
                    gpu_id=gpu_id,
                    utilization=0.0,
                    memory_used_mb=memory_allocated,
                    memory_total_mb=memory_total,
                    performance_score=1.0
                    - (memory_allocated / max(memory_total, 1.0)),
                )
                with self._state_lock:
                    self.load_balancer.update_gpu_load(gpu_id, load_info)
                    if worker.error_count >= self.settings.gpu_error_threshold:
                        worker.status = GPUStatus.ERROR
                    elif worker.current_task is None:
                        worker.status = GPUStatus.AVAILABLE
            except Exception as exc:
                self.logger.warning("检查GPU %s 健康状态失败: %s", gpu_id, exc)
                worker.status = GPUStatus.ERROR

    def get_statistics(self) -> dict[str, Any]:
        with self._state_lock:
            gpu_stats = {
                gpu_id: {
                    "status": worker.status.value,
                    "total_inferences": worker.total_inferences,
                    "error_count": worker.error_count,
                    "average_inference_time": worker.total_time
                    / max(worker.total_inferences, 1),
                    "queued_tasks": worker.task_queue.qsize(),
                }
                for gpu_id, worker in self.gpu_workers.items()
            }
            return {
                "running": self.running,
                "total_inferences": self._total_inferences,
                "successful_inferences": self._successful_inferences,
                "failed_inferences": self._failed_inferences,
                "failover_count": self._failover_count,
                "pending_tasks": len(self.pending_tasks),
                "gpu_statistics": gpu_stats,
                "load_balancer_stats": self.load_balancer.get_statistics(),
            }

    def cleanup(self) -> None:
        with self._state_lock:
            was_running = self.running
            self.running = False
            self._stop_event.set()
            pending = list(self.pending_tasks.values())
            self.pending_tasks.clear()
            self._failed_inferences += len(pending)
            for task in pending:
                task.cancelled = True
                task.error = "推理管理器已关闭"
                task.completion_event.set()

        if was_running:
            for worker in self.gpu_workers.values():
                worker.task_queue.put(None)

        current_thread = threading.current_thread()
        worker_liveness: dict[int, bool] = {}
        for worker in self.gpu_workers.values():
            if worker.thread is not None and worker.thread is not current_thread:
                worker.thread.join(timeout=self.settings.shutdown_timeout_seconds)
            worker_alive = worker.thread is not None and worker.thread.is_alive()
            worker_liveness[worker.gpu_id] = worker_alive
            if worker_alive:
                self.logger.warning(
                    "GPU %s 工作器未在关闭超时内退出",
                    worker.gpu_id,
                )

        if (
            self.health_check_thread is not None
            and self.health_check_thread is not current_thread
        ):
            self.health_check_thread.join(
                timeout=self.settings.shutdown_timeout_seconds
            )
        for worker in self.gpu_workers.values():
            worker.status = GPUStatus.OFFLINE
            worker.current_task = None
            if not worker_liveness[worker.gpu_id]:
                try:
                    self._close_model(worker.model)
                except Exception:
                    self.logger.warning(
                        "释放 GPU %s 推理模型失败",
                        worker.gpu_id,
                        exc_info=True,
                    )
                worker.model = None
        self.logger.info("多GPU推理管理器已清理")

    close = cleanup

    def __enter__(self) -> "EnhancedMultiGPUInference":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.cleanup()


def create_multi_gpu_inference(
    model_path: str | None = None,
    num_gpus: int | None = None,
    load_balancing: str | None = None,
    logger: logging.Logger | None = None,
    enable_failover: bool | None = None,
    health_check_interval: float | None = None,
    *,
    config: Any = None,
    settings: MultiGPUInferenceSettings | None = None,
    model_factory: Callable[[str | None], Any] | None = None,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> EnhancedMultiGPUInference:
    return EnhancedMultiGPUInference(
        model_path=model_path,
        num_gpus=num_gpus,
        load_balancing=load_balancing,
        logger=logger,
        enable_failover=enable_failover,
        health_check_interval=health_check_interval,
        config=config,
        settings=settings,
        model_factory=model_factory,
        runtime_factory=runtime_factory,
    )


__all__ = [
    "EnhancedMultiGPUInference",
    "GPUStatus",
    "GPUWorker",
    "InferenceTask",
    "create_multi_gpu_inference",
]
