"""Thread-safe online model A/B routing and metric collection."""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.ai.ab_testing_config import (
    ABTestingSettings,
    SUPPORTED_SUCCESS_METRICS,
)
from yolov8.utils.ai.ab_testing_evaluation import find_runtime_winner
from yolov8.utils.ai.ab_testing_support import (
    build_prediction_params,
    close_model,
    confidence_values,
    percentile,
    positive_int,
    utc_timestamp,
    validate_id,
    validate_variants,
    write_report,
)
from yolov8.utils.ai.ab_testing_types import (
    ABTestConfig,
    ModelVariant,
    TestMetrics,
    TestStatus,
)
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings
from yolov8.utils.config import get_config_manager

def _default_model_loader(
    model_path: str,
    config: Any = None,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> RawInferenceRuntime:
    return load_raw_inference_runtime(
        model_path,
        config,
        runtime_factory=runtime_factory,
    )


class ModelABTester:
    """Manage validated A/B tests without leaking model or thread resources."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        config_manager: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
        switch_callback: Callable[[str, ModelVariant], None] | None = None,
        random_generator: random.Random | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._config_manager = (
            config_manager if config_manager is not None else get_config_manager()
        )
        self.settings = ABTestingSettings.from_config(self._config_manager)
        self._filesystem_retry_settings = load_filesystem_retry_settings(
            self._config_manager
        )
        self._model_loader = model_loader or (
            lambda path: _default_model_loader(
                path,
                self._config_manager,
                runtime_factory,
            )
        )
        self._switch_callback = switch_callback
        self._rng = random_generator or random.Random(  # noqa: S311 - traffic allocation
            self.settings.random_seed
        )
        self._monotonic = monotonic
        self._lock = threading.RLock()

        self.tests: dict[str, ABTestConfig] = {}
        self.test_status: dict[str, TestStatus] = {}
        self.test_metrics: dict[str, dict[str, TestMetrics]] = {}
        self.test_threads: dict[str, threading.Thread] = {}
        self.report_paths: dict[str, Path] = {}
        self._test_models: dict[str, dict[str, Any]] = {}
        self._model_locks: dict[str, dict[str, threading.Lock]] = {}
        self._cleanup_threads: dict[str, threading.Thread] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._started_at: dict[str, float] = {}
        self._winner_ids: dict[str, str] = {}
        self._started_test_ids: set[str] = set()
        self._total_tests = 0
        self._completed_tests = 0
        self._auto_switches = 0

    @property
    def model_instances(self) -> dict[str, Any]:
        """Compatibility snapshot keyed by model id."""
        with self._lock:
            return {
                model_id: model
                for models in self._test_models.values()
                for model_id, model in models.items()
            }

    def _new_metrics(self, model_id: str) -> TestMetrics:
        size = self.settings.metrics_history_size
        return TestMetrics(
            model_id=model_id,
            inference_times=deque(maxlen=size),
            confidences=deque(maxlen=size),
            timestamps=deque(maxlen=size),
        )

    def _load_models(self, variants: list[ModelVariant]) -> dict[str, Any]:
        loaded: dict[str, Any] = {}
        try:
            for variant in variants:
                loaded[variant.model_id] = self._model_loader(variant.model_path)
            return loaded
        except Exception:
            for model in loaded.values():
                try:
                    close_model(model)
                except Exception:
                    self.logger.debug("回滚 A/B 模型加载时释放资源失败", exc_info=True)
            raise

    def create_test(
        self,
        test_id: str,
        model_variants: list[ModelVariant],
        duration: float | None = None,
        min_requests: int | None = None,
        success_metric: str | None = None,
        success_threshold: float | None = None,
        auto_switch: bool = True,
    ) -> bool:
        try:
            normalized_test_id = validate_id(test_id, "test_id")
            normalized_variants = validate_variants(list(model_variants))
            resolved_min_requests = positive_int(
                self.settings.default_min_requests
                if min_requests is None
                else min_requests,
                "min_requests",
            )
            resolved_metric = success_metric or self.settings.default_success_metric
            if resolved_metric not in SUPPORTED_SUCCESS_METRICS:
                raise ValueError(f"不支持的 A/B 成功指标: {resolved_metric}")
            raw_threshold = (
                self.settings.default_success_threshold
                if success_threshold is None
                else success_threshold
            )
            if isinstance(raw_threshold, bool):
                raise ValueError("success_threshold 必须为有限非负数")
            resolved_threshold = float(raw_threshold)
            if not math.isfinite(resolved_threshold) or resolved_threshold < 0:
                raise ValueError("success_threshold 必须为有限非负数")
            if duration is not None and (
                isinstance(duration, bool)
                or not math.isfinite(float(duration))
                or float(duration) <= 0
            ):
                raise ValueError("duration 必须为有限正数或 None")
            if not isinstance(auto_switch, bool):
                raise ValueError("auto_switch 必须为布尔值")
            with self._lock:
                if normalized_test_id in self.tests:
                    raise ValueError(f"A/B 测试 ID 已存在: {normalized_test_id}")

            loaded_models = self._load_models(normalized_variants)
            config = ABTestConfig(
                test_id=normalized_test_id,
                model_variants=normalized_variants,
                duration=None if duration is None else float(duration),
                min_requests=resolved_min_requests,
                success_metric=resolved_metric,
                success_threshold=resolved_threshold,
                auto_switch=auto_switch,
            )
            with self._lock:
                if normalized_test_id in self.tests:
                    for model in loaded_models.values():
                        close_model(model)
                    raise ValueError(f"A/B 测试 ID 已存在: {normalized_test_id}")
                self.tests[normalized_test_id] = config
                self.test_status[normalized_test_id] = TestStatus.PAUSED
                self.test_metrics[normalized_test_id] = {
                    variant.model_id: self._new_metrics(variant.model_id)
                    for variant in normalized_variants
                }
                self._test_models[normalized_test_id] = loaded_models
                self._model_locks[normalized_test_id] = {
                    variant.model_id: threading.Lock()
                    for variant in normalized_variants
                }
                self._stop_events[normalized_test_id] = threading.Event()
            self.logger.info(
                "A/B 测试已创建: %s (%d 个模型)",
                normalized_test_id,
                len(normalized_variants),
            )
            return True
        except Exception as exc:
            self.logger.error("创建 A/B 测试失败: %s", exc)
            return False

    def start_test(self, test_id: str, *, monitor: bool = True) -> bool:
        with self._lock:
            if test_id not in self.tests:
                self.logger.error("A/B 测试不存在: %s", test_id)
                return False
            if self.test_status[test_id] != TestStatus.PAUSED:
                return False
            if test_id not in self._test_models:
                self.logger.error("A/B 测试模型资源已释放: %s", test_id)
                return False
            stop_event = threading.Event()
            self._stop_events[test_id] = stop_event
            self.test_status[test_id] = TestStatus.RUNNING
            self._started_at[test_id] = self._monotonic()
            if test_id not in self._started_test_ids:
                self._started_test_ids.add(test_id)
                self._total_tests += 1
            if monitor:
                thread = threading.Thread(
                    target=self._run_test,
                    args=(test_id, stop_event),
                    name=f"ABTestMonitor-{test_id}",
                    daemon=True,
                )
                self.test_threads[test_id] = thread
                thread.start()
        self.logger.info("A/B 测试已启动: %s", test_id)
        return True

    def _run_test(self, test_id: str, stop_event: threading.Event) -> None:
        try:
            while not stop_event.wait(self.settings.monitor_interval_seconds):
                with self._lock:
                    if self.test_status.get(test_id) != TestStatus.RUNNING:
                        return
                    config = self.tests[test_id]
                    metrics = self.test_metrics[test_id]
                    elapsed = self._monotonic() - self._started_at[test_id]
                    enough_requests = all(
                        item.total_requests >= config.min_requests
                        for item in metrics.values()
                    )
                    duration_reached = (
                        config.duration is not None and elapsed >= config.duration
                    )
                    request_target_reached = config.duration is None and enough_requests
                if duration_reached or request_target_reached:
                    self.complete_test(test_id)
                    return
        except Exception as exc:
            self.logger.exception("A/B 测试监控失败: %s", exc)
            self._schedule_failed_cleanup(test_id)

    def _require_running(self, test_id: str) -> ABTestConfig:
        config = self.tests.get(test_id)
        if config is None:
            raise ValueError(f"A/B 测试不存在: {test_id}")
        if self.test_status.get(test_id) != TestStatus.RUNNING:
            raise ValueError(f"A/B 测试未运行: {test_id}")
        return config

    def _select_model_by_weight(self, test_id: str) -> ModelVariant:
        config = self.tests[test_id]
        target = self._rng.random()
        cumulative = 0.0
        for variant in config.model_variants:
            cumulative += variant.weight
            if target < cumulative:
                return variant
        return config.model_variants[-1]

    def predict(
        self,
        test_id: str,
        image_data: Any,
        conf: float | None = None,
        iou: float | None = None,
        device: Any | None = None,
        imgsz: int | None = None,
        half: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_running(test_id)
            variant = self._select_model_by_weight(test_id)
        return self.predict_variant(
            test_id,
            variant.model_id,
            image_data,
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            half=half,
        )

    def predict_variant(
        self,
        test_id: str,
        model_id: str,
        image_data: Any,
        *,
        conf: float | None = None,
        iou: float | None = None,
        device: Any | None = None,
        imgsz: int | None = None,
        half: bool | None = None,
    ) -> dict[str, Any]:
        prediction = self._build_prediction_params(
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            half=half,
        )

        with self._lock:
            self._require_running(test_id)
            model_lock = self._model_locks.get(test_id, {}).get(model_id)
            if model_lock is None:
                raise ValueError(f"A/B 测试中不存在模型: {model_id}")
        model_lock.acquire()
        with self._lock:
            try:
                self._require_running(test_id)
                model = self._test_models.get(test_id, {}).get(model_id)
                if model is None:
                    raise ValueError(f"A/B 模型资源已释放: {model_id}")
            except Exception:
                model_lock.release()
                raise
        started = self._monotonic()
        try:
            results = model.predict(image_data, **prediction)
            inference_time = max(0.0, self._monotonic() - started)
            with self._lock:
                self._update_metrics(test_id, model_id, inference_time, results)
            return {
                "model_id": model_id,
                "results": results,
                "inference_time": inference_time,
                "test_id": test_id,
            }
        except Exception:
            with self._lock:
                metrics = self.test_metrics[test_id][model_id]
                metrics.total_requests += 1
                metrics.failed_requests += 1
                metrics.error_rate = metrics.failed_requests / metrics.total_requests
            self.logger.exception(
                "A/B 模型预测失败: test=%s model=%s", test_id, model_id
            )
            raise
        finally:
            model_lock.release()

    def warmup_variant(
        self,
        test_id: str,
        model_id: str,
        image_data: Any,
        *,
        conf: float | None = None,
        iou: float | None = None,
        device: Any | None = None,
        imgsz: int | None = None,
        half: bool | None = None,
    ) -> None:
        """Warm up a paused variant without contaminating measured metrics."""
        prediction = self._build_prediction_params(
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            half=half,
        )
        with self._lock:
            if test_id not in self.tests:
                raise ValueError(f"A/B 测试不存在: {test_id}")
            if self.test_status.get(test_id) != TestStatus.PAUSED:
                raise ValueError(f"A/B 测试预热要求暂停状态: {test_id}")
            model_lock = self._model_locks.get(test_id, {}).get(model_id)
            if model_lock is None:
                raise ValueError(f"A/B 测试中不存在模型: {model_id}")
        model_lock.acquire()
        try:
            with self._lock:
                if self.test_status.get(test_id) != TestStatus.PAUSED:
                    raise ValueError(f"A/B 测试预热状态已变化: {test_id}")
                model = self._test_models.get(test_id, {}).get(model_id)
                if model is None:
                    raise ValueError(f"A/B 模型资源已释放: {model_id}")
            model.predict(image_data, **prediction)
        finally:
            model_lock.release()

    def _build_prediction_params(
        self,
        *,
        conf: float | None,
        iou: float | None,
        device: Any | None,
        imgsz: int | None,
        half: bool | None,
    ) -> dict[str, Any]:
        return build_prediction_params(
            self._config_manager,
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            half=half,
        )

    def _update_metrics(
        self,
        test_id: str,
        model_id: str,
        inference_time: float,
        results: Any,
    ) -> None:
        metrics = self.test_metrics[test_id][model_id]
        metrics.total_requests += 1
        metrics.successful_requests += 1
        metrics.error_rate = metrics.failed_requests / metrics.total_requests
        metrics.inference_times.append(float(inference_time))
        metrics.timestamps.append(time.time())
        metrics.avg_inference_time = sum(metrics.inference_times) / len(
            metrics.inference_times
        )
        metrics.p50_inference_time = percentile(metrics.inference_times, 0.50)
        metrics.p95_inference_time = percentile(metrics.inference_times, 0.95)
        metrics.p99_inference_time = percentile(metrics.inference_times, 0.99)

        confidences = confidence_values(results)
        if confidences:
            metrics.confidences.extend(confidences)
            metrics.total_detections += len(confidences)
            metrics.avg_confidence = sum(metrics.confidences) / len(metrics.confidences)

    def _find_best_model(
        self,
        test_id: str,
        config: ABTestConfig | None = None,
    ) -> ModelVariant | None:
        with self._lock:
            resolved = config or self.tests[test_id]
            return find_runtime_winner(resolved, self.test_metrics[test_id])

    def complete_test(self, test_id: str) -> bool:
        with self._lock:
            if self.test_status.get(test_id) != TestStatus.RUNNING:
                return False
            self.test_status[test_id] = TestStatus.COMPLETING
            self._stop_events[test_id].set()
            config = self.tests[test_id]
        if not self._join_monitor(test_id):
            self.logger.error("A/B 测试监控线程未在超时内结束: %s", test_id)
            self._schedule_failed_cleanup(test_id)
            return False
        if not self._wait_for_inflight(test_id):
            self.logger.error("A/B 测试收尾等待在途推理超时: %s", test_id)
            self._schedule_failed_cleanup(test_id)
            return False
        with self._lock:
            winner = self._find_best_model(test_id, config)
            if winner is not None:
                self._winner_ids[test_id] = winner.model_id

        if (
            config.auto_switch
            and winner is not None
            and winner.model_id != config.model_variants[0].model_id
            and self._switch_callback is not None
        ):
            try:
                self._switch_callback(test_id, winner)
                with self._lock:
                    self._auto_switches += 1
            except Exception:
                self.logger.exception("A/B 最佳模型自动切换失败: %s", test_id)

        report_path = self._generate_report(
            test_id,
            status_override=TestStatus.COMPLETED,
        )
        self._release_models(test_id)
        with self._lock:
            if report_path is None:
                self.test_status[test_id] = TestStatus.FAILED
                return False
            self.test_status[test_id] = TestStatus.COMPLETED
            self._completed_tests += 1
        return True

    def stop_test(self, test_id: str) -> bool:
        with self._lock:
            if self.test_status.get(test_id) != TestStatus.RUNNING:
                return False
            self.test_status[test_id] = TestStatus.PAUSED
            self._stop_events[test_id].set()
        if not self._join_monitor(test_id):
            self.logger.error("A/B 监控线程未在超时内结束: %s", test_id)
            self._schedule_failed_cleanup(test_id)
            return False
        if not self._wait_for_inflight(test_id):
            self.logger.error("A/B 测试暂停等待在途推理超时: %s", test_id)
            self._schedule_failed_cleanup(test_id)
            return False
        return True

    def _join_monitor(self, test_id: str) -> bool:
        with self._lock:
            thread = self.test_threads.get(test_id)
        if thread is None or thread is threading.current_thread():
            return True
        thread.join(self.settings.thread_join_timeout_seconds)
        return not thread.is_alive()

    def _wait_for_inflight(self, test_id: str, *, wait_forever: bool = False) -> bool:
        with self._lock:
            locks = list(self._model_locks.get(test_id, {}).values())
        deadline = (
            None
            if wait_forever
            else self._monotonic() + self.settings.thread_join_timeout_seconds
        )
        for model_lock in locks:
            if deadline is None:
                model_lock.acquire()
            else:
                remaining = max(0.0, deadline - self._monotonic())
                if not model_lock.acquire(timeout=remaining):
                    return False
            model_lock.release()
        return True

    def _schedule_failed_cleanup(self, test_id: str) -> None:
        with self._lock:
            if test_id not in self.tests:
                return
            self.test_status[test_id] = TestStatus.FAILED
            existing = self._cleanup_threads.get(test_id)
            if existing is not None and existing.is_alive():
                return
            thread = threading.Thread(
                target=self._finish_failed_cleanup,
                args=(test_id,),
                name=f"ABTestCleanup-{test_id}",
                daemon=True,
            )
            self._cleanup_threads[test_id] = thread
            thread.start()

    def _finish_failed_cleanup(self, test_id: str) -> None:
        try:
            self._wait_for_inflight(test_id, wait_forever=True)
            self._generate_report(test_id, status_override=TestStatus.FAILED)
            self._release_models(test_id)
        finally:
            with self._lock:
                if self._cleanup_threads.get(test_id) is threading.current_thread():
                    self._cleanup_threads.pop(test_id, None)

    def get_test_metrics(
        self, test_id: str
    ) -> dict[str, dict[str, int | float]] | None:
        with self._lock:
            metrics = self.test_metrics.get(test_id)
            if metrics is None:
                return None
            return {model_id: item.as_dict() for model_id, item in metrics.items()}

    def get_winner(self, test_id: str) -> ModelVariant | None:
        with self._lock:
            winner_id = self._winner_ids.get(test_id)
            config = self.tests.get(test_id)
            if winner_id is None or config is None:
                return None
            return next(
                (item for item in config.model_variants if item.model_id == winner_id),
                None,
            )

    def _generate_report(
        self,
        test_id: str,
        *,
        status_override: TestStatus | None = None,
    ) -> Path | None:
        try:
            with self._lock:
                config = self.tests[test_id]
                report = {
                    "test_id": test_id,
                    "status": (status_override or self.test_status[test_id]).value,
                    "winner_model_id": self._winner_ids.get(test_id, ""),
                    "config": {
                        "model_variants": [
                            {
                                "model_id": item.model_id,
                                "model_path": item.model_path,
                                "weight": item.weight,
                                "metadata": item.metadata,
                            }
                            for item in config.model_variants
                        ],
                        "duration": config.duration,
                        "min_requests_per_variant": config.min_requests,
                        "success_metric": config.success_metric,
                        "success_threshold": config.success_threshold,
                        "auto_switch": config.auto_switch,
                    },
                    "metrics": self.get_test_metrics(test_id),
                    "timestamp": utc_timestamp(),
                }
            report_path = write_report(
                self.logger,
                self.settings.report_directory,
                test_id,
                report,
                self._filesystem_retry_settings,
            )
            if report_path is None:
                return None
            with self._lock:
                self.report_paths[test_id] = report_path
            return report_path
        except Exception:
            self.logger.exception("生成 A/B 测试报告失败: %s", test_id)
            return None

    def _release_models(self, test_id: str) -> None:
        with self._lock:
            models = self._test_models.pop(test_id, {})
            model_locks = self._model_locks.pop(test_id, {})
        for model_id, model in models.items():
            try:
                model_lock = model_locks.get(model_id)
                if model_lock is None:
                    close_model(model)
                else:
                    with model_lock:
                        close_model(model)
            except Exception:
                self.logger.debug("释放 A/B 模型资源失败", exc_info=True)

    def shutdown(self) -> None:
        with self._lock:
            running_ids = [
                test_id
                for test_id, status in self.test_status.items()
                if status == TestStatus.RUNNING
            ]
        for test_id in running_ids:
            self.stop_test(test_id)
        with self._lock:
            test_ids = list(self._test_models)
        for test_id in test_ids:
            self._release_models(test_id)
        with self._lock:
            cleanup_threads = list(self._cleanup_threads.values())
        for thread in cleanup_threads:
            if thread is not threading.current_thread():
                thread.join(self.settings.thread_join_timeout_seconds)

    def get_statistics(self) -> dict[str, int]:
        with self._lock:
            return {
                "total_tests": self._total_tests,
                "completed_tests": self._completed_tests,
                "auto_switches": self._auto_switches,
                "active_tests": sum(
                    status == TestStatus.RUNNING for status in self.test_status.values()
                ),
            }


def create_ab_tester(
    logger: logging.Logger | None = None,
    **kwargs: Any,
) -> ModelABTester:
    return ModelABTester(logger=logger, **kwargs)


__all__ = ["ModelABTester", "create_ab_tester"]
