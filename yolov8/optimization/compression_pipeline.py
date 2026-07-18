"""Verified multi-stage model compression pipeline."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from yolov8.optimization.compression_pipeline_config import (
    load_compression_pipeline_config,
)
from yolov8.optimization.compression_types import (
    CompressionMethod,
    CompressionPipelineConfig,
    CompressionStage,
)
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.standardized_logger import get_logger


MetricMap = dict[str, float]


class CompressionPipeline:
    """Run validated pruning and quantization stages in sequence."""

    def __init__(
        self,
        model_path: str,
        config: Optional[CompressionPipelineConfig] = None,
        logger: Optional[logging.Logger] = None,
        *,
        config_manager: Any = None,
        evaluator_factory: Optional[Callable[[Any], Any]] = None,
        optimizer_factory: Optional[Callable[[str, Any], Any]] = None,
    ) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        self.model_path = str(path.resolve())
        self.config = config or load_compression_pipeline_config(config_manager)
        self.logger = logger or get_logger(__name__)
        self._config_manager = config_manager
        self._evaluator_factory = evaluator_factory
        self._optimizer_factory = optimizer_factory

        self.stages: list[CompressionStage] = []
        self.current_model_path = self.model_path
        self._total_compressions = 0
        self._successful_compressions = 0
        self._failed_compressions = 0
        self._total_compression_time = 0.0
        self._best_stage: Optional[CompressionStage] = None

    @staticmethod
    def _get_model_size(model_path: str | Path) -> float:
        path = Path(model_path)
        if not path.is_file():
            return 0.0
        return path.stat().st_size / (1024 * 1024)

    def _get_config_manager(self) -> Any:
        if self._config_manager is None:
            self._config_manager = get_config_manager()
        return self._config_manager

    def _create_evaluator(self) -> Any:
        config_manager = self._get_config_manager()
        if self._evaluator_factory is not None:
            return self._evaluator_factory(config_manager)

        from yolov8.core.evaluator import ModelEvaluator

        return ModelEvaluator(config_manager)

    def _create_optimizer(self, model_path: str) -> Any:
        config_manager = self._get_config_manager()
        if self._optimizer_factory is not None:
            return self._optimizer_factory(model_path, config_manager)

        from yolov8.optimization.optimizer import ModelOptimizer

        return ModelOptimizer(
            model_path,
            logger=self.logger,
            config_manager=config_manager,
        )

    @staticmethod
    def _metric_value(
        payloads: list[Mapping[str, Any]],
        aliases: tuple[str, ...],
    ) -> Optional[float]:
        for payload in payloads:
            for alias in aliases:
                if alias not in payload:
                    continue
                value = payload[alias]
                if isinstance(value, bool) or not isinstance(
                    value,
                    (int, float),
                ):
                    continue
                number = float(value)
                if math.isfinite(number):
                    return number
        return None

    @classmethod
    def _extract_metrics(cls, results: Any) -> MetricMap:
        if not isinstance(results, Mapping):
            raise RuntimeError("模型评估未返回结构化结果")
        nested = results.get("metrics")
        payloads = [
            payload
            for payload in (nested, results)
            if isinstance(payload, Mapping)
        ]
        map50 = cls._metric_value(
            payloads,
            ("mAP50", "map50", "metrics/mAP50(B)"),
        )
        if map50 is None:
            raise RuntimeError("模型评估结果缺少 mAP50")

        aliases = {
            "map50_95": (
                "mAP50-95",
                "mAP50_95",
                "map50_95",
                "metrics/mAP50-95(B)",
            ),
            "precision": (
                "precision",
                "metrics/precision(B)",
            ),
            "recall": (
                "recall",
                "metrics/recall(B)",
            ),
        }
        metrics: MetricMap = {"map50": map50}
        for key, names in aliases.items():
            value = cls._metric_value(payloads, names)
            metrics[key] = 0.0 if value is None else value
        return metrics

    def _evaluate_model(
        self,
        model_path: str,
        data_config: Optional[str] = None,
    ) -> MetricMap:
        evaluator = self._create_evaluator()
        results = evaluator.evaluate_model(
            model_path=model_path,
            data_config=data_config,
            **self.config.evaluation_config,
        )
        return self._extract_metrics(results)

    def _apply_quantization(
        self,
        model_path: str,
        data_config: Optional[str] = None,
    ) -> tuple[str, dict[str, Any]]:
        self.logger.info("应用量化压缩...")
        optimizer = self._create_optimizer(model_path)
        quant_type = self.config.quantization_config["type"]
        imgsz = self.config.quantization_config["imgsz"]
        if quant_type == "int8":
            output_path = optimizer.quantize_int8(
                imgsz=imgsz,
                calibration_data=data_config,
            )
        else:
            output_path = optimizer.quantize_fp16(imgsz=imgsz)
        return str(output_path), {
            "method": CompressionMethod.QUANTIZATION.value,
            "type": quant_type,
        }

    def _apply_pruning(
        self,
        model_path: str,
        data_config: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> tuple[str, dict[str, Any]]:
        self.logger.info("应用剪枝压缩...")
        optimizer = self._create_optimizer(model_path)
        pruning_ratio = self.config.pruning_config["ratio"]
        pruning_type = self.config.pruning_config["type"]
        pruning_method = self.config.pruning_config["method"]
        result = optimizer.pruning_pipeline(
            pruning_ratio=pruning_ratio,
            pruning_type=pruning_type,
            pruning_method=pruning_method,
            data_config=data_config,
            output_path=output_path,
        )
        if not isinstance(result, Mapping):
            raise RuntimeError("剪枝器未返回结构化验证结果")
        if result.get("verified") is not True:
            raise RuntimeError("剪枝器未证明产物经过语义验证")
        if data_config is not None and result.get("quality_verified") is not True:
            raise RuntimeError("剪枝器未证明产物通过数据集质量门禁")
        output_path = result.get("pruned_model_path")
        if not output_path:
            raise RuntimeError("剪枝器未返回产物路径")
        return str(output_path), {
            "method": CompressionMethod.PRUNING.value,
            "ratio": pruning_ratio,
            "type": pruning_type,
            "method_type": pruning_method,
            "verified": True,
            "quality_verified": result.get("quality_verified") is True,
            "baseline_map50": result.get("baseline_map50"),
            "pruned_map50": result.get("pruned_map50"),
            "map50_retention": result.get("map50_retention"),
            "original_parameters": result.get("original_parameters"),
            "pruned_parameters": result.get("pruned_parameters"),
            "parameter_reduction_ratio": result.get(
                "parameter_reduction_ratio"
            ),
            "original_macs": result.get("original_macs"),
            "pruned_macs": result.get("pruned_macs"),
            "macs_reduction_ratio": result.get("macs_reduction_ratio"),
            "file_reduction_ratio": result.get("file_reduction_ratio"),
        }

    def _apply_distillation(
        self,
        _model_path: str,
    ) -> tuple[str, dict[str, Any]]:
        raise RuntimeError(
            "联合压缩流水线不执行蒸馏训练，请使用独立知识蒸馏流程"
        )

    @staticmethod
    def _validate_artifact(
        output_path: str | Path,
        input_path: str | Path,
    ) -> Path:
        artifact = Path(output_path).expanduser()
        if not artifact.is_file():
            raise RuntimeError(f"压缩阶段未生成模型文件: {artifact}")
        if artifact.stat().st_size <= 0:
            raise RuntimeError(f"压缩阶段生成了空模型文件: {artifact}")
        if artifact.resolve() == Path(input_path).resolve():
            raise RuntimeError("压缩阶段返回了原模型，未生成新模型")
        return artifact.resolve()

    def _materialize_artifact(
        self,
        artifact: Path,
        output_dir: Path,
        stage_num: int,
        method: CompressionMethod,
    ) -> Path:
        if not self.config.copy_artifacts_to_output:
            return artifact
        destination = (
            output_dir
            / f"stage_{stage_num:02d}_{method.value}{artifact.suffix}"
        )
        if artifact.resolve() != destination.resolve():
            shutil.copy2(artifact, destination)
        return destination.resolve()

    @staticmethod
    def _validate_stage_reduction(
        method: CompressionMethod,
        stage_config: Mapping[str, Any],
        input_size: float,
        output_size: float,
    ) -> None:
        if input_size <= 0 or output_size <= 0:
            raise RuntimeError("压缩阶段模型大小无效")
        if output_size >= input_size:
            raise RuntimeError(
                "压缩阶段产物未减小文件大小，不能标记为成功"
            )
        if method != CompressionMethod.PRUNING:
            return
        if stage_config.get("verified") is not True:
            raise RuntimeError("剪枝阶段缺少产物验证标记")
        for key in (
            "parameter_reduction_ratio",
            "macs_reduction_ratio",
            "file_reduction_ratio",
        ):
            value = stage_config.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError(f"剪枝阶段缺少有效指标: {key}")
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise RuntimeError(f"剪枝阶段未证明真实压缩: {key}")

    @staticmethod
    def _stage_payload(stage: CompressionStage) -> dict[str, Any]:
        return {
            "stage": stage.stage,
            "method": stage.method.value,
            "model_path": stage.model_path,
            "compression_ratio": stage.compression_ratio,
            "accuracy_drop": stage.accuracy_drop,
            "metrics_before": stage.metrics_before,
            "metrics_after": stage.metrics_after,
            "time_taken": stage.time_taken,
            "config": stage.config,
        }

    @staticmethod
    def _target_reached(
        config: CompressionPipelineConfig,
        current_size: float,
        compression_ratio: float,
    ) -> bool:
        size_reached = (
            config.target_size_mb is not None
            and current_size <= config.target_size_mb
        )
        ratio_reached = (
            config.target_compression_ratio is not None
            and compression_ratio >= config.target_compression_ratio
        )
        return size_reached or ratio_reached

    def _write_report(
        self,
        result: dict[str, Any],
        output_dir: Path,
    ) -> bool:
        try:
            report_path = output_dir / "compression_report.json"
            with open(report_path, "w", encoding="utf-8") as report_file:
                json.dump(
                    result,
                    report_file,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            result["report_path"] = str(report_path.resolve())
            self.logger.info("报告已保存: %s", report_path)
            return True
        except OSError as exc:
            message = f"无法写入压缩报告到 {output_dir}: {exc}"
            self.logger.error(message)
            result.setdefault("errors", []).append(message)
            return False

    def _build_result(
        self,
        *,
        output_dir: Path,
        original_size: float,
        original_metrics: MetricMap,
        current_model: str,
        current_metrics: MetricMap,
        stage_events: list[dict[str, Any]],
        errors: list[str],
        pipeline_time: float,
        target_reached: bool,
        cancelled: bool,
    ) -> dict[str, Any]:
        final_size = self._get_model_size(current_model)
        total_ratio = (
            1.0 - (final_size / original_size)
            if original_size > 0
            else 0.0
        )
        completed = len(self.stages)
        failed_or_rejected = sum(
            event["status"] in {"failed", "rejected"}
            for event in stage_events
        )
        success = (
            not cancelled
            and not errors
            and (completed > 0 or target_reached)
        )
        return {
            "success": success,
            "partial_success": completed > 0 and failed_or_rejected > 0,
            "cancelled": cancelled,
            "original_model": self.model_path,
            "original_size_mb": original_size,
            "original_metrics": original_metrics,
            "final_model": current_model,
            "final_size_mb": final_size,
            "final_metrics": current_metrics,
            "total_compression_ratio": total_ratio,
            "total_accuracy_drop": (
                original_metrics.get("map50", 0.0)
                - current_metrics.get("map50", 0.0)
            ),
            "requested_stages": len(self.config.methods),
            "completed_stages": completed,
            "failed_stages": failed_or_rejected,
            "target_reached": target_reached,
            "stages": [self._stage_payload(stage) for stage in self.stages],
            "stage_events": stage_events,
            "errors": errors,
            "best_stage": (
                {
                    "stage": self._best_stage.stage,
                    "method": self._best_stage.method.value,
                    "model_path": self._best_stage.model_path,
                    "metrics": self._best_stage.metrics_after,
                }
                if self._best_stage
                else None
            ),
            "pipeline_time": pipeline_time,
            "output_dir": str(output_dir.resolve()),
        }

    def run_pipeline(
        self,
        data_config: Optional[str] = None,
        output_dir: Optional[str] = None,
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """Run configured stages and return a truthful structured result."""
        pipeline_start = time.monotonic()
        self._total_compressions += 1
        self.stages = []
        self._best_stage = None
        self.current_model_path = self.model_path
        stage_events: list[dict[str, Any]] = []
        errors: list[str] = []
        original_metrics: MetricMap = {}
        current_metrics: MetricMap = {}
        original_size = self._get_model_size(self.model_path)
        current_model = self.model_path
        target_reached = False
        cancelled = False

        if output_dir:
            destination = Path(output_dir).expanduser()
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            destination = Path(self.config.output_root) / timestamp

        try:
            destination.mkdir(parents=True, exist_ok=True)
            if data_config is not None and not Path(data_config).is_file():
                raise FileNotFoundError(
                    f"数据集配置文件不存在: {data_config}"
                )
            if original_size <= 0:
                raise RuntimeError("原模型文件为空，无法执行压缩")

            self.logger.info("=" * 60)
            self.logger.info("开始模型压缩管道")
            self.logger.info("评估原始模型...")
            original_metrics = self._evaluate_model(
                self.model_path,
                data_config,
            )
            current_metrics = dict(original_metrics)

            for stage_num, method in enumerate(self.config.methods, start=1):
                if should_stop is not None and should_stop():
                    cancelled = True
                    break

                current_size = self._get_model_size(current_model)
                current_ratio = 1.0 - (current_size / original_size)
                if self._target_reached(
                    self.config,
                    current_size,
                    current_ratio,
                ):
                    target_reached = True
                    break

                stage_start = time.monotonic()
                event: dict[str, Any] = {
                    "stage": stage_num,
                    "method": method.value,
                }
                try:
                    if method == CompressionMethod.QUANTIZATION:
                        artifact_path, stage_config = (
                            self._apply_quantization(
                                current_model,
                                data_config,
                            )
                        )
                    elif method == CompressionMethod.PRUNING:
                        pruning_output = (
                            destination
                            / f"stage_{stage_num:02d}_{method.value}.pt"
                        )
                        artifact_path, stage_config = self._apply_pruning(
                            current_model,
                            data_config,
                            str(pruning_output),
                        )
                    else:
                        artifact_path, stage_config = (
                            self._apply_distillation(current_model)
                        )

                    artifact = self._validate_artifact(
                        artifact_path,
                        current_model,
                    )
                    artifact = self._materialize_artifact(
                        artifact,
                        destination,
                        stage_num,
                        method,
                    )
                    input_size = self._get_model_size(current_model)
                    output_size = self._get_model_size(artifact)
                    self._validate_stage_reduction(
                        method,
                        stage_config,
                        input_size,
                        output_size,
                    )
                    compressed_metrics = self._evaluate_model(
                        str(artifact),
                        data_config,
                    )
                    if compressed_metrics["map50"] < self.config.min_accuracy:
                        event.update(
                            status="rejected",
                            reason=(
                                "压缩后 mAP50 "
                                f"{compressed_metrics['map50']:.4f} "
                                "低于最低要求 "
                                f"{self.config.min_accuracy:.4f}"
                            ),
                            model_path=str(artifact),
                            metrics=compressed_metrics,
                        )
                        stage_events.append(event)
                        self.logger.warning(event["reason"])
                        continue

                    stage_ratio = (
                        1.0 - output_size / input_size
                        if input_size > 0
                        else 0.0
                    )
                    stage_config.update(
                        original_size_mb=input_size,
                        compressed_size_mb=output_size,
                        compression_ratio=stage_ratio,
                    )
                    stage = CompressionStage(
                        stage=stage_num,
                        method=method,
                        config=stage_config,
                        model_path=str(artifact),
                        metrics_before=dict(current_metrics),
                        metrics_after=dict(compressed_metrics),
                        compression_ratio=stage_ratio,
                        accuracy_drop=(
                            current_metrics.get("map50", 0.0)
                            - compressed_metrics.get("map50", 0.0)
                        ),
                        time_taken=time.monotonic() - stage_start,
                    )
                    self.stages.append(stage)
                    current_model = str(artifact)
                    current_metrics = dict(compressed_metrics)
                    self.current_model_path = current_model
                    event.update(
                        status="completed",
                        model_path=current_model,
                    )
                    stage_events.append(event)

                    if self._best_stage is None or (
                        stage.metrics_after.get("map50", 0.0),
                        stage.compression_ratio,
                    ) > (
                        self._best_stage.metrics_after.get("map50", 0.0),
                        self._best_stage.compression_ratio,
                    ):
                        self._best_stage = stage
                except Exception as exc:
                    message = f"压缩阶段 {stage_num} ({method.value}) 失败: {exc}"
                    self.logger.error(message, exc_info=True)
                    event.update(status="failed", reason=str(exc))
                    stage_events.append(event)
                    errors.append(message)
                    if not self.config.continue_on_stage_error:
                        break
        except Exception as exc:
            message = f"模型压缩管道初始化失败: {exc}"
            self.logger.error(message, exc_info=True)
            errors.append(message)

        pipeline_time = time.monotonic() - pipeline_start
        self._total_compression_time += pipeline_time
        result = self._build_result(
            output_dir=destination,
            original_size=original_size,
            original_metrics=original_metrics,
            current_model=current_model,
            current_metrics=current_metrics,
            stage_events=stage_events,
            errors=errors,
            pipeline_time=pipeline_time,
            target_reached=target_reached,
            cancelled=cancelled,
        )
        if destination.is_dir() and not self._write_report(
            result,
            destination,
        ):
            result["success"] = False

        if result["success"]:
            self._successful_compressions += 1
        else:
            self._failed_compressions += 1
        self.logger.info(
            "模型压缩管道结束: success=%s completed=%d failed=%d",
            result["success"],
            result["completed_stages"],
            result["failed_stages"],
        )
        return result

    def get_statistics(self) -> dict[str, Any]:
        return {
            "total_compressions": self._total_compressions,
            "successful_compressions": self._successful_compressions,
            "failed_compressions": self._failed_compressions,
            "total_compression_time": self._total_compression_time,
            "average_compression_time": (
                self._total_compression_time / self._total_compressions
                if self._total_compressions > 0
                else 0.0
            ),
            "total_stages": len(self.stages),
        }


def create_compression_pipeline(
    model_path: str,
    config: Optional[CompressionPipelineConfig] = None,
    logger: Optional[logging.Logger] = None,
) -> CompressionPipeline:
    return CompressionPipeline(model_path, config, logger)


__all__ = ["CompressionPipeline", "create_compression_pipeline"]
