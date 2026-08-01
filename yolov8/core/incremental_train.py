#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增量学习支持模块
支持模型增量学习，防止灾难性遗忘
"""

import logging
import math
import os
from pathlib import Path
from typing import Dict, Optional, Any
import time

# ✅ 统一初始化通用模块（配置、日志、路径）
from yolov8.utils.common_init import init_common_modules

# ✅ 统一可选依赖处理：使用safe_import
from yolov8.utils.unified_error_handler import safe_import
from yolov8.utils.training_dataset_guard import (
    enforce_training_dataset_guard,
)

# ✅ 统一初始化通用模块
config, logger, path_helper = init_common_modules()
_MODULE_LOGGER = logger or logging.getLogger(__name__)

_yolo_module = safe_import("ultralytics", "ultralytics")
if _yolo_module:
    YOLO = _yolo_module.YOLO
    YOLO_AVAILABLE = True
else:
    YOLO = None
    YOLO_AVAILABLE = False


class IncrementalTrainer:
    """
    增量学习训练器
    支持持续训练新数据，防止灾难性遗忘
    """

    def __init__(
        self,
        model_path: str,
        use_knowledge_distillation: bool = True,
        distillation_weight: float = 0.5,
        logger: Optional[logging.Logger] = None,
        config_manager=None,
    ):
        """
        初始化增量学习训练器

        Args:
            model_path: 基础模型路径
            use_knowledge_distillation: 是否使用知识蒸馏
            distillation_weight: 知识蒸馏权重
            logger: 日志记录器（None则使用全局logger）
            config_manager: 配置管理器（None则使用全局config）
        """
        # ✅ 使用统一初始化机制
        self.config = config_manager if config_manager is not None else config
        self.logger = logger or _MODULE_LOGGER
        self.path_helper = path_helper

        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics未安装，无法使用增量学习功能")

        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("model_path must be a non-empty string")
        if not math.isfinite(distillation_weight) or not 0 <= distillation_weight <= 1:
            raise ValueError("distillation_weight must be a finite value between zero and one")

        self.model_path = model_path
        self.use_knowledge_distillation = use_knowledge_distillation
        self.distillation_weight = distillation_weight

        # 加载基础模型
        self.base_model = YOLO(model_path)
        self.current_model = YOLO(model_path)

        # 保存基础模型用于知识蒸馏
        if use_knowledge_distillation:
            self.teacher_model = YOLO(model_path)
            self.teacher_model.model.eval()  # 教师模型设为评估模式

        # ✅ 新增：增量训练统计
        self._total_incremental_trains = 0
        self._baseline_performance = None
        self._current_performance = None
        self._forgetting_detected_count = 0
        self._total_training_time = 0.0

    @property
    def baseline_performance(self) -> Optional[Dict[str, Any]]:
        """Backward-compatible access to the baseline performance snapshot."""
        return self._baseline_performance

    @baseline_performance.setter
    def baseline_performance(self, value: Optional[Dict[str, Any]]) -> None:
        self._baseline_performance = value

    @property
    def current_performance(self) -> Optional[Dict[str, Any]]:
        """Backward-compatible access to the latest performance snapshot."""
        return self._current_performance

    @current_performance.setter
    def current_performance(self, value: Optional[Dict[str, Any]]) -> None:
        self._current_performance = value

    def _read_config_value(self, key_path: str, default: Any = None) -> Any:
        try:
            if self.config is not None and hasattr(self.config, "get"):
                return self.config.get(key_path, default)
        except Exception:
            return default
        return default

    def _required_config_float(self, key_path: str, *, minimum: float, maximum: float | None = None) -> float:
        raw_value = self._read_config_value(key_path)
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"configuration value {key_path!r} must be numeric") from exc
        if not math.isfinite(value) or value < minimum or (maximum is not None and value > maximum):
            range_text = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
            raise ValueError(f"configuration value {key_path!r} must be in {range_text}")
        return value

    def _required_config_bool(self, key_path: str) -> bool:
        raw_value = self._read_config_value(key_path)
        if isinstance(raw_value, bool):
            return raw_value
        if isinstance(raw_value, str):
            normalized = raw_value.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off"}:
                return False
        raise ValueError(f"configuration value {key_path!r} must be boolean")

    def _required_config_int(self, key_path: str, *, minimum: int) -> int:
        raw_value = self._read_config_value(key_path)
        if isinstance(raw_value, bool):
            raise ValueError(f"configuration value {key_path!r} must be an integer")
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"configuration value {key_path!r} must be an integer") from exc
        if value < minimum:
            raise ValueError(f"configuration value {key_path!r} must be >= {minimum}")
        return value

    def _configured_device(self) -> Any:
        from yolov8.utils.device_resolution import resolve_validation_device

        raw_device = self._read_config_value("incremental_training.device")
        if raw_device in (None, ""):
            raise ValueError("configuration value 'incremental_training.device' must not be empty")
        return resolve_validation_device(raw_device)

    def _required_config_text(self, key_path: str) -> str:
        value = str(self._read_config_value(key_path) or "").strip()
        if not value:
            raise ValueError(f"configuration value {key_path!r} must not be empty")
        return value

    def _configured_project_path(self) -> str:
        configured = Path(self._required_config_text("incremental_training.project")).expanduser()
        if not configured.is_absolute():
            project_root = getattr(self.path_helper, "project_root", Path.cwd())
            configured = Path(project_root) / configured
        return str(configured.resolve())

    @staticmethod
    def _model_task(model: Any) -> str:
        task = getattr(model, "task", None) or getattr(getattr(model, "model", None), "task", None) or "detect"
        normalized = str(task).strip().lower()
        aliases = {"detection": "detect", "classification": "classify", "segmentation": "segment"}
        return aliases.get(normalized, normalized)

    @staticmethod
    def _result_metrics(results: Any) -> Dict[str, Any]:
        metrics = getattr(results, "results_dict", None)
        if not isinstance(metrics, dict) or not metrics:
            raise RuntimeError("model evaluation did not return a non-empty results_dict")
        return dict(metrics)

    @classmethod
    def _primary_metric(cls, metrics: Dict[str, Any], task: str) -> tuple[str, float]:
        configured_label = metrics.get("primary_metric_label")
        configured_value = metrics.get("primary_metric_value")
        if configured_value is not None:
            try:
                value = float(configured_value)
            except (TypeError, ValueError):
                value = math.nan
            if math.isfinite(value):
                return str(configured_label or "primary_metric"), value

        metric_keys = {
            "classify": (("metrics/accuracy_top1", "accuracy_top1", "top1", "Top1"), "Top1"),
            "segment": (("metrics/mAP50(M)", "metrics/mAP50(B)", "mAP50"), "Seg mAP50"),
            "pose": (("metrics/mAP50(P)", "metrics/mAP50(B)", "mAP50"), "Pose mAP50"),
            "obb": (("metrics/mAP50(B)", "metrics/mAP50", "mAP50"), "OBB mAP50"),
            "detect": (("metrics/mAP50(B)", "metrics/mAP50", "mAP50"), "mAP50"),
        }
        keys, label = metric_keys.get(task, metric_keys["detect"])
        for key in keys:
            raw_value = metrics.get(key)
            if raw_value is None:
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return label, value
        raise RuntimeError(f"model evaluation did not return a usable primary metric for task {task!r}")

    def _evaluate_model(self, model: Any, data_config: str) -> Dict[str, Any]:
        from yolov8.utils.device_resolution import preserve_torch_cuda_runtime_state

        validation_kwargs = {
            "data": data_config,
            "verbose": self._required_config_bool("incremental_training.validation_verbose"),
            "device": self._configured_device(),
            "imgsz": self._required_config_int("incremental_training.imgsz", minimum=1),
            "batch": self._required_config_int("incremental_training.validation_batch", minimum=1),
            "workers": self._required_config_int("incremental_training.workers", minimum=0),
            "plots": self._required_config_bool("incremental_training.plots"),
        }
        with preserve_torch_cuda_runtime_state():
            results = model.val(**validation_kwargs)
        metrics = self._result_metrics(results)
        task = self._model_task(model)
        label, value = self._primary_metric(metrics, task)
        metrics.update(
            {
                "task_type": task,
                "primary_metric_label": label,
                "primary_metric_value": value,
            }
        )
        return metrics

    def _distillation_trainer_factory(self):
        if self._model_task(self.current_model) != "detect" or self._model_task(self.teacher_model) != "detect":
            raise ValueError("incremental knowledge distillation currently supports detection models only")

        from yolov8.core.distillation_runtime import DetectionDistillationSettings, make_distillation_trainer

        temperature = self._required_config_float(
            "incremental_training.distillation.temperature",
            minimum=float.fromhex("0x0.0000000000001p-1022"),
        )
        feature_matching = self._required_config_bool("incremental_training.distillation.feature_matching")
        settings = DetectionDistillationSettings(
            temperature=temperature,
            alpha=self.distillation_weight,
            beta=1.0 - self.distillation_weight,
            feature_matching=feature_matching,
        )
        return make_distillation_trainer(self.teacher_model.model, settings)

    def _distillation_summary(self) -> Dict[str, Any]:
        trainer = getattr(self.current_model, "trainer", None)
        trained_model = getattr(trainer, "model", None)
        summary_factory = getattr(trained_model, "distillation_summary", None)
        summary = summary_factory() if callable(summary_factory) else None
        if not isinstance(summary, dict) or not summary.get("applied") or int(summary.get("batches", 0)) <= 0:
            raise RuntimeError("training finished without executing any knowledge-distillation batches")
        return dict(summary)

    def _trained_weights_path(self, save_path: Optional[str]) -> str:
        if save_path:
            return str(save_path)
        trainer = getattr(self.current_model, "trainer", None)
        for candidate in (
            getattr(trainer, "best", None),
            getattr(trainer, "last", None),
            getattr(self.current_model, "ckpt_path", None),
        ):
            if candidate:
                return str(candidate)
        raise RuntimeError("training finished without exposing a checkpoint path")

    def _forgetting_threshold_pct(self) -> float:
        raw_value = self._read_config_value("incremental_training.forgetting_threshold_pct")
        if raw_value is None:
            env_value = os.getenv("YOLOV8_INCREMENTAL_FORGETTING_THRESHOLD_PCT")
            raw_value = env_value if env_value not in (None, "") else None
        if raw_value is None:
            alert_threshold = self._read_config_value("performance_tracking.alert_threshold")
            if alert_threshold is not None:
                try:
                    return float(alert_threshold) * 100.0
                except (TypeError, ValueError):
                    pass
            return float("inf")
        try:
            return float(raw_value)
        except (TypeError, ValueError):
            return float("inf")

    @staticmethod
    def _extract_map50(metrics: Optional[Dict[str, Any]]) -> Optional[float]:
        if not metrics:
            return None
        for key in ("primary_metric_value", "mAP50", "metrics/mAP50(B)", "metrics/mAP50"):
            value = metrics.get(key)
            if value is not None:
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                return numeric if math.isfinite(numeric) else None
        return None

    def _detect_forgetting(self) -> bool:
        baseline_map = self._extract_map50(self._baseline_performance)
        current_map = self._extract_map50(self._current_performance)
        if baseline_map is None or current_map is None or baseline_map <= 0:
            return False
        forgetting_rate = (baseline_map - current_map) / baseline_map * 100.0
        return forgetting_rate >= self._forgetting_threshold_pct()

    def train_incremental(
        self,
        new_data_config: str,
        epochs: int = 50,
        batch_size: int = 16,
        learning_rate: float = 0.001,
        freeze: int = 0,
        save_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        增量训练

        Args:
            new_data_config: 新数据集配置文件
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率（通常比从头训练小）
            freeze: 冻结前 N 层（阶段二防遗忘关键参数，0=不冻结）
            save_path: 保存路径

        Returns:
            训练结果
        """
        training_start = time.time()
        try:
            if not isinstance(new_data_config, str) or not new_data_config.strip():
                raise ValueError("new_data_config must be a non-empty string")
            if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
                raise ValueError("epochs must be a positive integer")
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
                raise ValueError("batch_size must be a positive integer")
            if not math.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError("learning_rate must be a finite value greater than zero")
            if isinstance(freeze, bool) or not isinstance(freeze, int) or freeze < 0:
                raise ValueError("freeze must be a non-negative integer")

            enforce_training_dataset_guard(
                new_data_config,
                epochs,
                self.config,
            )

            self.logger.info("Starting incremental training")
            self.logger.info("Dataset configuration: %s", new_data_config)
            self.logger.info("Knowledge distillation enabled: %s", self.use_knowledge_distillation)

            if self.baseline_performance is None:
                self.logger.info("Evaluating baseline model performance")
                try:
                    self.baseline_performance = self._evaluate_model(self.base_model, new_data_config)
                except Exception as exc:
                    if self._required_config_bool("incremental_training.require_baseline_evaluation"):
                        raise RuntimeError(f"baseline model evaluation failed: {exc}") from exc
                    self.logger.warning("Baseline model evaluation failed; forgetting detection is disabled: %s", exc)

            learning_rate_scale = self._required_config_float(
                "incremental_training.learning_rate_scale",
                minimum=float.fromhex("0x0.0000000000001p-1022"),
                maximum=1.0,
            )
            train_kwargs = dict(
                data=new_data_config,
                epochs=epochs,
                batch=batch_size,
                lr0=learning_rate * learning_rate_scale,
                verbose=self._required_config_bool("incremental_training.training_verbose"),
                device=self._configured_device(),
                imgsz=self._required_config_int("incremental_training.imgsz", minimum=1),
                workers=self._required_config_int("incremental_training.workers", minimum=0),
                plots=self._required_config_bool("incremental_training.plots"),
                project=self._configured_project_path(),
                name=self._required_config_text("incremental_training.run_name"),
                exist_ok=self._required_config_bool("incremental_training.exist_ok"),
                optimizer=self._required_config_text("incremental_training.optimizer"),
            )
            if freeze > 0:
                train_kwargs["freeze"] = freeze
                self.logger.info("Freezing the first %d layers", freeze)
            if self.use_knowledge_distillation:
                train_kwargs["trainer"] = self._distillation_trainer_factory()

            from yolov8.utils.device_resolution import preserve_torch_cuda_runtime_state

            with preserve_torch_cuda_runtime_state():
                results = self.current_model.train(**train_kwargs)
            distillation_summary = self._distillation_summary() if self.use_knowledge_distillation else None

            if save_path:
                self.current_model.save(save_path)
                self.logger.info("Incremental model saved to %s", save_path)

            try:
                current_metrics = self._result_metrics(results)
                task = self._model_task(self.current_model)
                metric_label, metric_value = self._primary_metric(current_metrics, task)
                current_metrics.update(
                    {
                        "task_type": task,
                        "primary_metric_label": metric_label,
                        "primary_metric_value": metric_value,
                    }
                )
            except RuntimeError:
                current_metrics = self._evaluate_model(self.current_model, new_data_config)
            self.current_performance = current_metrics

            model_path = self._trained_weights_path(save_path)
            training_time = time.time() - training_start
            self._total_incremental_trains += 1
            self._total_training_time += training_time

            training_result: Dict[str, Any] = {
                "success": True,
                "metrics": current_metrics,
                "model_path": model_path,
                "new_weights_path": model_path,
                "training_time": training_time,
            }
            if distillation_summary is not None:
                training_result["distillation"] = distillation_summary
            if self.baseline_performance is not None:
                forgetting_detected = self._detect_forgetting()
                training_result["forgetting_detected"] = forgetting_detected
                if forgetting_detected:
                    self._forgetting_detected_count += 1
                    self.logger.warning("Model forgetting detected; review the incremental-training strategy")

            return training_result

        except Exception as exc:
            self.logger.error("Incremental training failed: %s", exc, exc_info=True)
            return {"success": False, "error": str(exc)}

    def evaluate_forgetting(self, test_data_config: str) -> Dict[str, Any]:
        """
        评估遗忘程度（在旧数据上的性能）

        Args:
            test_data_config: 测试数据集配置

        Returns:
            性能指标字典
        """
        if not isinstance(test_data_config, str) or not test_data_config.strip():
            raise ValueError("test_data_config must be a non-empty string")

        self.logger.info("Evaluating model forgetting")
        try:
            baseline = self._evaluate_model(self.base_model, test_data_config)
            current = self._evaluate_model(self.current_model, test_data_config)
            baseline_label, baseline_value = self._primary_metric(
                baseline,
                str(baseline["task_type"]),
            )
            current_label, current_value = self._primary_metric(
                current,
                str(current["task_type"]),
            )
            if baseline_label != current_label:
                raise RuntimeError(
                    f"base and current models expose different primary metrics: {baseline_label} != {current_label}"
                )
            if baseline_value <= 0:
                raise RuntimeError("baseline primary metric must be greater than zero to calculate forgetting")

            forgetting_rate = (baseline_value - current_value) / baseline_value * 100.0
            baseline["forgetting_rate"] = 0.0
            current["forgetting_rate"] = forgetting_rate
            self.baseline_performance = baseline
            self.current_performance = current
            return {
                "success": True,
                "metric_label": baseline_label,
                "base_metric": baseline_value,
                "current_metric": current_value,
                "base_map50": baseline_value,
                "current_map50": current_value,
                "forgetting_rate": forgetting_rate,
                "performance_maintained": forgetting_rate < self._forgetting_threshold_pct(),
            }
        except Exception as exc:
            self.logger.error("Forgetting evaluation failed: %s", exc, exc_info=True)
            raise RuntimeError(f"forgetting evaluation failed: {exc}") from exc

    def get_training_recommendations(self) -> Dict[str, Any]:
        """
        获取训练建议

        Returns:
            建议字典
        """
        recommendations = {
            "learning_rate": "建议使用较小的学习率（原学习率的10-20%）",
            "epochs": "建议使用较少的训练轮数（20-50轮）",
            "batch_size": "建议使用较小的批次大小（8-16）",
            "data_mixing": "建议将新数据与部分旧数据混合训练",
            "regularization": "建议使用权重衰减防止过拟合",
        }

        return recommendations

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取增量训练统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_incremental_trains": self._total_incremental_trains,
            "forgetting_detected_count": self._forgetting_detected_count,
            "total_training_time": self._total_training_time,
            "average_training_time": (
                self._total_training_time / self._total_incremental_trains
                if self._total_incremental_trains > 0
                else 0.0
            ),
            "has_baseline_performance": self._baseline_performance is not None,
            "use_knowledge_distillation": self.use_knowledge_distillation,
        }
        return stats

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_incremental_trains = 0
        self._baseline_performance = None
        self._current_performance = None
        self._forgetting_detected_count = 0
        self._total_training_time = 0.0

    def cleanup(self):
        """清理资源（增强版：新增功能）"""
        # 清理模型引用
        if hasattr(self, "base_model"):
            del self.base_model
        if hasattr(self, "current_model"):
            del self.current_model
        if hasattr(self, "teacher_model"):
            del self.teacher_model

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        self.cleanup()
        return False


def create_incremental_trainer(
    model_path: str,
    use_knowledge_distillation: bool = True,
    distillation_weight: float = 0.5,
    logger: Optional[logging.Logger] = None,
) -> IncrementalTrainer:
    """
    创建增量学习训练器实例

    Args:
        model_path: 基础模型路径
        use_knowledge_distillation: 是否使用知识蒸馏
        distillation_weight: 知识蒸馏权重
        logger: 日志记录器

    Returns:
        IncrementalTrainer实例
    """
    return IncrementalTrainer(
        model_path=model_path,
        use_knowledge_distillation=use_knowledge_distillation,
        distillation_weight=distillation_weight,
        logger=logger,
    )
