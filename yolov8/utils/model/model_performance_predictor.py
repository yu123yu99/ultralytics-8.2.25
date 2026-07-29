"""Evidence-based training, inference, and resource prediction facade."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional

from yolov8.utils.common.env_config import get_config_manager

from .performance_prediction_config import PerformancePredictionSettings
from .performance_prediction_history import (
    PerformanceHistoryStore,
    TrainingRunRecord,
)
from .performance_prediction_resources import ResourceEstimator
from .performance_prediction_training import TrainingTimeEstimator


class ModelPerformancePredictor:
    """Blend declared hardware baselines with validated completed runs."""

    def __init__(
        self,
        history_file: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._config = config if config is not None else get_config_manager()
        self.settings = PerformancePredictionSettings.from_config(self._config)
        self._clock = clock
        configured_history = (
            Path(history_file).expanduser()
            if history_file
            else self.settings.history_file.expanduser()
        )
        self.history_file = self._resolve_history_path(configured_history)
        self._history = PerformanceHistoryStore(
            self.history_file,
            self.settings.history_max_records,
            self.logger,
        )
        self._training_estimator = TrainingTimeEstimator(
            self.settings,
            self._history,
            self._clock,
        )
        self._resource_estimator = ResourceEstimator(self.settings)
        self.history_data = self._history.as_dicts()
        self._active_training_request: dict[str, Any] | None = None
        self._last_training_request: dict[str, Any] | None = None

    def _resolve_history_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path.resolve()
        try:
            from yolov8.utils.path import get_path_helper

            return (Path(get_path_helper().base_dir) / path).resolve()
        except Exception as exc:
            self.logger.debug(
                "PathHelper 无法解析性能历史路径，使用当前工作目录: %s",
                exc,
            )
            return (Path.cwd() / path).resolve()

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} 必须是正整数")
        try:
            normalized = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须是正整数") from exc
        if normalized <= 0 or normalized != value:
            raise ValueError(f"{name} 必须是正整数")
        return normalized

    @staticmethod
    def _artifact_path(model_size: str | Path | None) -> Path | None:
        if model_size is None:
            return None
        candidate = Path(str(model_size)).expanduser()
        return candidate if candidate.is_file() else None

    def resolve_model_profile(
        self,
        model_size: str | Path | None,
        *,
        allow_default: bool = False,
    ) -> str:
        if model_size is None:
            return self.settings.default_model_profile
        raw_value = str(model_size).strip()
        if not raw_value:
            raise ValueError("model_size 不能为空")
        stem = Path(raw_value).stem.lower()
        for profile_name in sorted(
            self.settings.model_profiles,
            key=len,
            reverse=True,
        ):
            if stem == profile_name or stem.startswith(profile_name):
                return profile_name
        if allow_default:
            self.logger.warning(
                "模型 %s 无法映射到性能档案，使用显式默认档案 %s",
                raw_value,
                self.settings.default_model_profile,
            )
            return self.settings.default_model_profile
        raise ValueError(f"不支持的模型性能档案: {raw_value}")

    def resolve_device(self, device: Any = None) -> str:
        value = (
            self.settings.default_device
            if device is None
            else str(device).strip().lower()
        )
        if value == "auto":
            try:
                import torch

                value = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                value = "cpu"
        elif value == "cpu":
            value = "cpu"
        elif value.startswith("cuda") or value.replace(",", "").isdigit():
            value = "cuda"
        if value not in self.settings.supported_devices:
            raise ValueError(f"不支持的性能预测设备: {device}")
        return value

    def _normalize_request(
        self,
        dataset_size: Any,
        epochs: Any,
        batch_size: Any,
        model_size: str | Path | None,
        device: Any,
        input_size: Any,
    ) -> dict[str, Any]:
        return {
            "dataset_size": self._positive_int(dataset_size, "dataset_size"),
            "epochs": self._positive_int(epochs, "epochs"),
            "batch_size": self._positive_int(batch_size, "batch_size"),
            "model_size": self.resolve_model_profile(
                model_size,
                allow_default=self._artifact_path(model_size) is not None,
            ),
            "device": self.resolve_device(device),
            "input_size": self._positive_int(
                self.settings.reference_input_size
                if input_size is None
                else input_size,
                "input_size",
            ),
        }

    def predict_training_time(
        self,
        dataset_size: int,
        epochs: int,
        batch_size: int,
        model_size: str | Path | None = None,
        device: Any = None,
        input_size: int | None = None,
    ) -> dict[str, Any]:
        """Predict duration and expose the exact evidence used."""

        request = self._normalize_request(
            dataset_size,
            epochs,
            batch_size,
            model_size,
            device,
            input_size,
        )
        return self._training_estimator.predict(request)

    def begin_training_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Predict a run and retain its normalized context for completion."""

        prediction = self.predict_training_time(*args, **kwargs)
        self._active_training_request = {
            key: prediction[key]
            for key in (
                "dataset_size",
                "epochs",
                "batch_size",
                "model_size",
                "device",
                "input_size",
            )
        }
        self._last_training_request = dict(self._active_training_request)
        return prediction

    def restart_training_run(self, **overrides: Any) -> dict[str, Any]:
        """Start another run from the most recently configured dataset context."""

        base_request = (
            self._active_training_request or self._last_training_request
        )
        if base_request is None:
            raise RuntimeError("没有可复用的性能预测训练上下文")
        request = dict(base_request)
        request.update(
            {
                key: value
                for key, value in overrides.items()
                if value is not None
            }
        )
        return self.begin_training_run(**request)

    def record_training_run(
        self,
        *,
        dataset_size: int,
        epochs: int,
        batch_size: int,
        model_size: str | Path | None,
        device: Any,
        input_size: int | None,
        total_seconds: float,
    ) -> TrainingRunRecord:
        request = self._normalize_request(
            dataset_size,
            epochs,
            batch_size,
            model_size,
            device,
            input_size,
        )
        if isinstance(total_seconds, bool):
            raise ValueError("total_seconds 必须是正有限数值")
        normalized_seconds = float(total_seconds)
        if not math.isfinite(normalized_seconds) or normalized_seconds <= 0.0:
            raise ValueError("total_seconds 必须是正有限数值")
        record = TrainingRunRecord(
            timestamp=self._clock(),
            total_seconds=normalized_seconds,
            **request,
        )
        self._history.append(record)
        self.history_data = self._history.as_dicts()
        return record

    def complete_training_run(
        self,
        total_seconds: float,
        *,
        batch_size: int | None = None,
        epochs: int | None = None,
        input_size: int | None = None,
        device: Any = None,
    ) -> TrainingRunRecord:
        if self._active_training_request is None:
            raise RuntimeError("没有待完成的性能预测训练上下文")
        request = dict(self._active_training_request)
        overrides = {
            "batch_size": batch_size,
            "epochs": epochs,
            "input_size": input_size,
            "device": device,
        }
        request.update(
            {
                key: value
                for key, value in overrides.items()
                if value is not None
            }
        )
        record = self.record_training_run(
            total_seconds=total_seconds,
            **request,
        )
        self._active_training_request = None
        return record

    def predict_model_size(
        self,
        model_size: str | Path | None = None,
        input_size: int | None = None,
    ) -> dict[str, Any]:
        """Return real artifact size when available, otherwise profile evidence."""

        normalized_input = self._positive_int(
            self.settings.reference_input_size
            if input_size is None
            else input_size,
            "input_size",
        )
        artifact = self._artifact_path(model_size)
        profile_name = self.resolve_model_profile(
            model_size,
            allow_default=artifact is not None,
        )
        return self._resource_estimator.predict_model_size(
            profile_name,
            normalized_input,
            artifact,
        )

    def predict_inference_speed(
        self,
        model_size: str | Path | None = None,
        device: Any = None,
        input_size: int | None = None,
        batch_size: int = 1,
    ) -> dict[str, Any]:
        profile_name = self.resolve_model_profile(model_size)
        normalized_device = self.resolve_device(device)
        normalized_input = self._positive_int(
            self.settings.reference_input_size
            if input_size is None
            else input_size,
            "input_size",
        )
        normalized_batch = self._positive_int(batch_size, "batch_size")
        return self._resource_estimator.predict_inference_speed(
            profile_name,
            normalized_device,
            normalized_input,
            normalized_batch,
        )

    def predict_resource_requirements(
        self,
        dataset_size: int,
        epochs: int,
        batch_size: int,
        model_size: str | Path | None = None,
        device: Any = None,
        input_size: int | None = None,
    ) -> dict[str, Any]:
        request = self._normalize_request(
            dataset_size,
            epochs,
            batch_size,
            model_size,
            device,
            input_size,
        )
        model_size_result = self.predict_model_size(
            model_size,
            request["input_size"],
        )
        training_prediction = self._training_estimator.predict(request)
        return self._resource_estimator.predict_requirements(
            request,
            model_size_result,
            training_prediction,
        )

    def _recommend_gpu(self, memory_gb: float, device: str = "cuda") -> str:
        return self._resource_estimator.recommend_gpu(memory_gb, device)

    def _estimate_cost(
        self,
        dataset_size: int,
        epochs: int,
        device: Any,
        batch_size: int | None = None,
        model_size: str | Path | None = None,
        input_size: int | None = None,
    ) -> dict[str, Any]:
        prediction = self.predict_training_time(
            dataset_size,
            epochs,
            self.settings.reference_batch_size
            if batch_size is None
            else batch_size,
            model_size,
            device,
            input_size,
        )
        return self._resource_estimator.estimate_cost(prediction)

    def get_comprehensive_prediction(
        self,
        dataset_size: int,
        epochs: int,
        batch_size: int,
        model_size: str | Path | None = None,
        device: Any = None,
        input_size: int | None = None,
    ) -> dict[str, Any]:
        profile_name = self.resolve_model_profile(
            model_size,
            allow_default=self._artifact_path(model_size) is not None,
        )
        normalized_device = self.resolve_device(device)
        return {
            "training_time": self.predict_training_time(
                dataset_size,
                epochs,
                batch_size,
                model_size,
                normalized_device,
                input_size,
            ),
            "model_size": self.predict_model_size(model_size, input_size),
            "inference_speed": self.predict_inference_speed(
                profile_name,
                normalized_device,
                input_size,
                batch_size,
            ),
            "resource_requirements": self.predict_resource_requirements(
                dataset_size,
                epochs,
                batch_size,
                model_size,
                normalized_device,
                input_size,
            ),
            "recommendations": self._generate_recommendations(
                dataset_size,
                batch_size,
                profile_name,
                normalized_device,
            ),
        }

    def _generate_recommendations(
        self,
        dataset_size: int,
        batch_size: int,
        model_size: str,
        device: str,
    ) -> list[str]:
        recommendations = []
        if batch_size < self.settings.small_batch_threshold:
            recommendations.append("建议在显存允许时增加批次大小并重新实测")
        elif batch_size > self.settings.large_batch_threshold:
            recommendations.append("批次较大，请用峰值显存实测确认余量")
        if (
            device == "cpu"
            and dataset_size > self.settings.cpu_dataset_threshold
        ):
            recommendations.append("数据集规模已超过 CPU 建议阈值，可评估 GPU 训练")
        if (
            dataset_size < self.settings.small_dataset_threshold
            and model_size in self.settings.large_model_profiles
        ):
            recommendations.append("小数据集使用大模型时应加强验证与过拟合监控")
        return recommendations

    def get_statistics(self) -> dict[str, Any]:
        return {
            **self._history.statistics(),
            "active_training_request": (
                dict(self._active_training_request)
                if self._active_training_request is not None
                else None
            ),
            "last_training_request": (
                dict(self._last_training_request)
                if self._last_training_request is not None
                else None
            ),
        }


__all__ = ["ModelPerformancePredictor"]
