"""Offline, paired-image model A/B comparison compatibility API."""

from __future__ import annotations

import logging
import math
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from yolov8.utils.ai.ab_testing_config import SUPPORTED_EVALUATION_CRITERIA
from yolov8.utils.ai.ab_testing_evaluation import choose_offline_winner
from yolov8.utils.ai.ab_testing_runtime import ModelABTester
from yolov8.utils.ai.ab_testing_types import ABTestResult, ModelVariant, TestStatus
from yolov8.utils.config import get_config_manager

class ModelABTesting:
    """Run a deterministic paired comparison without loading models twice."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        test_data: list[str] | None = None,
        *,
        config_manager: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.test_data = list(test_data or [])
        self._config = (
            config_manager if config_manager is not None else get_config_manager()
        )
        tester_options = {}
        if monotonic is not None:
            tester_options["monotonic"] = monotonic
        self.tester = ModelABTester(
            logger=self.logger,
            config_manager=self._config,
            model_loader=model_loader,
            **tester_options,
        )
        self._current_test_id: str | None = None
        self._run_lock = threading.Lock()

    @staticmethod
    def _validated_images(images: list[str]) -> list[str]:
        if not images:
            raise ValueError("没有提供 A/B 测试图像")
        resolved = [Path(item).expanduser().resolve() for item in images]
        missing = [str(path) for path in resolved if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"A/B 测试图像不存在: {missing[0]}")
        return [str(path) for path in resolved]

    def run_ab_test(
        self,
        model_a_path: str,
        model_b_path: str,
        test_images: list[str] | None = None,
        conf: float | None = None,
        iou: float | None = None,
        evaluation_criteria: str | None = None,
    ) -> ABTestResult:
        with self._run_lock:
            return self._run_ab_test(
                model_a_path,
                model_b_path,
                test_images=test_images,
                conf=conf,
                iou=iou,
                evaluation_criteria=evaluation_criteria,
            )

    def _run_ab_test(
        self,
        model_a_path: str,
        model_b_path: str,
        test_images: list[str] | None = None,
        conf: float | None = None,
        iou: float | None = None,
        evaluation_criteria: str | None = None,
    ) -> ABTestResult:
        images = self._validated_images(
            list(self.test_data if test_images is None else test_images)
        )
        criteria = (
            evaluation_criteria or self.tester.settings.default_evaluation_criteria
        )
        if criteria not in SUPPORTED_EVALUATION_CRITERIA:
            raise ValueError(f"不支持的 A/B 评判标准: {criteria}")
        raw_conf = self._config.get("prediction.conf", 0.25) if conf is None else conf
        raw_iou = self._config.get("prediction.iou", 0.45) if iou is None else iou
        try:
            resolved_conf = float(raw_conf)
            resolved_iou = float(raw_iou)
        except (TypeError, ValueError) as exc:
            raise ValueError("A/B 推理 conf 和 iou 必须位于 0 到 1 之间") from exc
        if (
            isinstance(raw_conf, bool)
            or isinstance(raw_iou, bool)
            or not math.isfinite(resolved_conf)
            or not math.isfinite(resolved_iou)
            or not 0 <= resolved_conf <= 1
            or not 0 <= resolved_iou <= 1
        ):
            raise ValueError("A/B 推理 conf 和 iou 必须位于 0 到 1 之间")

        resolved_model_a = str(Path(model_a_path).expanduser().resolve())
        resolved_model_b = str(Path(model_b_path).expanduser().resolve())
        if os.path.normcase(resolved_model_a) == os.path.normcase(resolved_model_b):
            raise ValueError("A/B 测试必须使用两个不同的模型文件")

        test_id = f"ab_test_{uuid.uuid4().hex}"
        self._current_test_id = test_id
        variants = [
            ModelVariant("model_a", model_a_path, 0.5),
            ModelVariant("model_b", model_b_path, 0.5),
        ]
        success_metric = {
            "speed": "avg_inference_time",
            "confidence": "avg_confidence",
            "accuracy": "avg_confidence",
            "comprehensive": "avg_confidence",
        }[criteria]
        if not self.tester.create_test(
            test_id,
            variants,
            min_requests=len(images),
            success_metric=success_metric,
            auto_switch=False,
        ):
            raise RuntimeError("创建 A/B 测试失败")
        for round_index in range(self.tester.settings.offline_warmup_rounds):
            warmup_order = ["model_a", "model_b"]
            if self.tester.settings.offline_alternate_order and round_index % 2:
                warmup_order.reverse()
            for model_id in warmup_order:
                try:
                    self.tester.warmup_variant(
                        test_id,
                        model_id,
                        images[round_index % len(images)],
                        conf=resolved_conf,
                        iou=resolved_iou,
                    )
                except Exception as exc:
                    self.logger.warning(
                        "A/B 模型预热失败: test=%s model=%s error=%s",
                        test_id,
                        model_id,
                        exc,
                    )
        if not self.tester.start_test(test_id, monitor=False):
            self.tester.shutdown()
            raise RuntimeError("启动 A/B 测试失败")

        prediction_failures: list[str] = []
        try:
            for image_index, image_path in enumerate(images):
                model_order = ["model_a", "model_b"]
                if self.tester.settings.offline_alternate_order and image_index % 2:
                    model_order.reverse()
                for model_id in model_order:
                    try:
                        self.tester.predict_variant(
                            test_id,
                            model_id,
                            image_path,
                            conf=resolved_conf,
                            iou=resolved_iou,
                        )
                    except Exception as exc:
                        failure = f"{model_id}@{image_path}: {exc}"
                        prediction_failures.append(failure)
                        self.logger.warning("A/B paired prediction failed: %s", failure)
            if prediction_failures:
                raise RuntimeError(
                    f"A/B paired comparison aborted after {len(prediction_failures)} prediction failure(s): "
                    f"{prediction_failures[0]}"
                )
            if not self.tester.complete_test(test_id):
                raise RuntimeError("A/B 测试收尾失败")
            metrics = self.tester.get_test_metrics(test_id)
            if not metrics:
                raise RuntimeError("无法获取 A/B 测试指标")
            metrics_a = metrics["model_a"]
            metrics_b = metrics["model_b"]
            if (
                min(
                    int(metrics_a["successful_requests"]),
                    int(metrics_b["successful_requests"]),
                )
                <= 0
            ):
                raise RuntimeError("A/B 测试至少有一个模型未产生成功结果")
            winner, confidence = choose_offline_winner(
                resolved_model_a,
                resolved_model_b,
                metrics_a,
                metrics_b,
                criteria,
                self.tester.settings,
            )
            return ABTestResult(
                winner=winner,
                confidence=max(0.0, min(1.0, confidence)),
                test_id=test_id,
                metrics={"model_a": metrics_a, "model_b": metrics_b},
                evaluation_criteria=criteria,
            )
        finally:
            if self.tester.test_status.get(test_id) == TestStatus.RUNNING:
                self.tester.stop_test(test_id)
            self.tester.shutdown()


__all__ = ["ModelABTesting"]
