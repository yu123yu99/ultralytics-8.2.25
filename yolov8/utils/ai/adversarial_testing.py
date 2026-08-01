"""Evidence-backed adversarial robustness testing for YOLO-compatible models."""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.ai.adversarial_attacks import (
    GradientAttackEngine,
    resolve_torch_device,
)
from yolov8.utils.ai.adversarial_config import AdversarialSettings
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.file import atomic_write


@dataclass(frozen=True)
class PredictionEvidence:
    """Comparable prediction evidence from an in-memory image."""

    confidence: float
    class_ids: tuple[int, ...]
    detection_count: int


@dataclass
class AdversarialResult:
    """One clean/adversarial comparison with perturbation evidence."""

    original_image_path: str
    adversarial_image_path: str
    attack_success: bool
    original_confidence: float
    adversarial_confidence: float
    perturbation_norm: float
    attack_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RobustnessReport:
    """Aggregate robustness evidence for one attack configuration."""

    total_samples: int
    successful_attacks: int
    attack_success_rate: float
    average_perturbation_norm: float
    robustness_score: float
    attack_results: list[AdversarialResult]
    recommendations: list[str]
    attempted_samples: int = 0
    failed_samples: int = 0
    coverage_rate: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)


class AdversarialTester:
    """Generate real gradient attacks and evaluate model behavior consistently."""

    def __init__(
        self,
        model_path: str | None = None,
        logger: Optional[logging.Logger] = None,
        device: str | None = None,
        *,
        config: Any = None,
        model_loader: Callable[[str | None], Any] | None = None,
        attack_engine_factory: Callable[
            [torch.nn.Module, AdversarialSettings, torch.device],
            GradientAttackEngine,
        ]
        | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        if model_path is not None and (
            not isinstance(model_path, str) or not model_path.strip()
        ):
            raise ValueError("model_path 必须是非空字符串或 None")
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path.strip() if model_path is not None else None
        self._config = config if config is not None else get_config_manager()
        self.settings = AdversarialSettings.from_config(self._config)
        self.device = self.settings.device if device is None else str(device)
        self.torch_device = resolve_torch_device(self.device)
        self._model_loader = (
            model_loader
            if model_loader is not None
            else lambda path: self._default_model_loader(
                path,
                config=self._config,
                runtime_factory=runtime_factory,
            )
        )
        self._attack_engine_factory = (
            attack_engine_factory
            if attack_engine_factory is not None
            else GradientAttackEngine
        )
        self.model: Any = None
        self._attack_engine: GradientAttackEngine | None = None
        self._closed = False
        self._total_tests = 0
        self._successful_attacks = 0
        self._failed_tests = 0

    @staticmethod
    def _default_model_loader(
        model_path: str | None,
        *,
        config: Any = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> RawInferenceRuntime:
        return load_raw_inference_runtime(
            model_path,
            config,
            runtime_factory=runtime_factory,
        )

    @staticmethod
    def _close_model(model: Any) -> None:
        close = getattr(model, "close", None) or getattr(model, "release", None)
        if callable(close):
            close()

    def _load_model(self) -> None:
        if self._closed:
            raise RuntimeError("AdversarialTester 已关闭")
        if self.model is not None:
            return
        model = None
        try:
            model = self._model_loader(self.model_path)
            raw_model = getattr(model, "model", model)
            if not isinstance(raw_model, torch.nn.Module):
                raw_model = getattr(raw_model, "model", raw_model)
            if not isinstance(raw_model, torch.nn.Module):
                raise TypeError(
                    "加载结果没有可微的 torch.nn.Module 模型"
                )
            self.model = model
            active_model_path = getattr(model, "active_model_path", None)
            if active_model_path:
                self.model_path = str(active_model_path)
            self._attack_engine = self._attack_engine_factory(
                raw_model,
                self.settings,
                self.torch_device,
            )
            self.logger.info("模型已加载: %s", self.model_path)
        except Exception:
            loaded_model = self.model if self.model is not None else model
            self.model = None
            self._attack_engine = None
            try:
                self._close_model(loaded_model)
            except Exception:
                self.logger.exception("释放失败的对抗测试模型时出错")
            self.logger.exception("加载对抗测试模型失败: %s", self.model_path)
            raise

    def _discover_images(self, images_path: Path) -> list[Path]:
        if not images_path.exists():
            raise FileNotFoundError(f"对抗测试图像目录不存在: {images_path}")
        if not images_path.is_dir():
            raise NotADirectoryError(f"对抗测试路径不是目录: {images_path}")
        iterator = (
            images_path.rglob("*")
            if self.settings.recursive_images
            else images_path.glob("*")
        )
        extensions = set(self.settings.image_extensions)
        return sorted(
            (
                path
                for path in iterator
                if path.is_file() and path.suffix.lower() in extensions
            ),
            key=lambda path: str(path).lower(),
        )

    def test_robustness(
        self,
        images_dir: str,
        attack_type: str | None = None,
        epsilon: float | None = None,
        num_samples: Optional[int] = None,
        output_dir: Optional[str] = None,
    ) -> RobustnessReport:
        """Run one configured attack over a deterministic image sample."""

        attack = self.settings.resolve_attack(attack_type)
        resolved_epsilon = self.settings.resolve_epsilon(epsilon)
        sample_limit = self.settings.resolve_num_samples(num_samples)
        resolved_output = self.settings.resolve_output_directory(output_dir)
        images_path = Path(images_dir).expanduser().resolve()
        image_files = self._discover_images(images_path)
        if sample_limit is not None and len(image_files) > sample_limit:
            rng = random.Random(self.settings.random_seed)
            image_files = sorted(
                rng.sample(image_files, sample_limit),
                key=lambda path: str(path).lower(),
            )

        self.logger.info(
            "开始对抗样本测试: attack=%s epsilon=%.6f samples=%d",
            attack,
            resolved_epsilon,
            len(image_files),
        )
        if image_files:
            self._load_model()

        attack_results: list[AdversarialResult] = []
        errors: list[dict[str, str]] = []
        for image_file in image_files:
            self._total_tests += 1
            try:
                result = self._generate_adversarial_sample(
                    image_file,
                    attack,
                    resolved_epsilon,
                    resolved_output,
                )
                attack_results.append(result)
                if result.attack_success:
                    self._successful_attacks += 1
            except Exception as exc:
                self._failed_tests += 1
                error = {
                    "image_path": str(image_file),
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
                errors.append(error)
                self.logger.warning(
                    "生成对抗样本失败 %s: %s",
                    image_file,
                    exc,
                )

        report = self._generate_report(
            attack_results,
            attempted_samples=len(image_files),
            errors=errors,
        )
        self.logger.info(
            "对抗样本测试完成: coverage=%.2f%% success=%.2f%%",
            report.coverage_rate * 100.0,
            report.attack_success_rate * 100.0,
        )
        return report

    def _preprocess_image(self, image_rgb: np.ndarray) -> torch.Tensor:
        if not isinstance(image_rgb, np.ndarray):
            raise TypeError("图像必须是 numpy.ndarray")
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("图像必须是 HWC 三通道数据")
        resized = cv2.resize(
            image_rgb,
            (self.settings.image_size, self.settings.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        normalized = resized.astype(np.float32) / 255.0
        return torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)

    @staticmethod
    def _postprocess_image(image_tensor: torch.Tensor) -> np.ndarray:
        if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
            raise ValueError("后处理输入必须是单样本 BCHW 张量")
        image = (
            image_tensor.detach()
            .clamp(0.0, 1.0)
            .squeeze(0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return np.rint(image * 255.0).astype(np.uint8)

    def _quantize_bounded_adversarial(
        self,
        clean_rgb: np.ndarray,
        adversarial_tensor: torch.Tensor,
        epsilon: float,
    ) -> tuple[np.ndarray, dict[str, float]]:
        adversarial_rgb = self._postprocess_image(adversarial_tensor)
        pixel_budget = int(np.floor(epsilon * 255.0))
        clean_int = clean_rgb.astype(np.int16)
        adversarial_int = adversarial_rgb.astype(np.int16)
        adversarial_int = np.clip(
            adversarial_int,
            clean_int - pixel_budget,
            clean_int + pixel_budget,
        )
        adversarial_rgb = np.clip(
            adversarial_int,
            0,
            255,
        ).astype(np.uint8)
        perturbation = (
            adversarial_rgb.astype(np.float32)
            - clean_rgb.astype(np.float32)
        ) / 255.0
        metrics = {
            "perturbation_linf": float(np.max(np.abs(perturbation))),
            "perturbation_l2": float(np.linalg.norm(perturbation)),
            "perturbation_rms": float(
                np.sqrt(np.mean(np.square(perturbation), dtype=np.float64))
            ),
        }
        if metrics["perturbation_linf"] == 0.0:
            raise ValueError(
                "epsilon 在8位图像量化后未产生可测扰动"
            )
        return adversarial_rgb, metrics

    def _predict(self, image_rgb: np.ndarray) -> PredictionEvidence:
        if self.model is None or not callable(getattr(self.model, "predict", None)):
            raise TypeError("对抗测试模型没有 predict 接口")
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            source=image_bgr,
            imgsz=self.settings.image_size,
            conf=self.settings.prediction_confidence,
            device=str(self.torch_device),
            verbose=False,
        )
        return self._extract_prediction_evidence(results)

    def _extract_prediction_evidence(
        self,
        results: Any,
    ) -> PredictionEvidence:
        if not results:
            return PredictionEvidence(0.0, (), 0)
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            confidence_value = getattr(boxes, "conf", None)
            if confidence_value is None:
                raise ValueError("预测框缺少置信度")
            confidence_array = np.asarray(
                confidence_value.detach().cpu().numpy()
                if isinstance(confidence_value, torch.Tensor)
                else confidence_value,
                dtype=np.float64,
            ).reshape(-1)
            confidence_array = confidence_array[np.isfinite(confidence_array)]
            if confidence_array.size == 0:
                raise ValueError("预测置信度全部无效")
            confidence_array = np.clip(confidence_array, 0.0, 1.0)
            confidence = (
                float(confidence_array.max())
                if self.settings.confidence_metric == "max"
                else float(confidence_array.mean())
            )
            class_value = getattr(boxes, "cls", None)
            if class_value is None:
                class_ids: tuple[int, ...] = ()
            else:
                class_array = np.asarray(
                    class_value.detach().cpu().numpy()
                    if isinstance(class_value, torch.Tensor)
                    else class_value,
                    dtype=np.float64,
                ).reshape(-1)
                class_ids = tuple(
                    sorted(
                        {
                            int(item)
                            for item in class_array
                            if np.isfinite(item) and item >= 0
                        }
                    )
                )
            return PredictionEvidence(
                confidence=confidence,
                class_ids=class_ids,
                detection_count=int(confidence_array.size),
            )

        probabilities = getattr(result, "probs", None)
        if probabilities is not None:
            top1 = getattr(probabilities, "top1", None)
            top1_confidence = getattr(probabilities, "top1conf", None)
            if top1 is not None and top1_confidence is not None:
                confidence = float(
                    top1_confidence.item()
                    if hasattr(top1_confidence, "item")
                    else top1_confidence
                )
                if not np.isfinite(confidence):
                    raise ValueError("分类置信度不是有限值")
                return PredictionEvidence(
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                    class_ids=(int(top1),),
                    detection_count=1,
                )
        return PredictionEvidence(0.0, (), 0)

    def _attack_succeeded(
        self,
        original: PredictionEvidence,
        adversarial: PredictionEvidence,
    ) -> tuple[bool, dict[str, Any]]:
        absolute_drop = original.confidence - adversarial.confidence
        relative_drop = (
            absolute_drop / original.confidence
            if original.confidence > 0.0
            else 0.0
        )
        eligible = (
            original.confidence
            >= self.settings.minimum_original_confidence
        )
        detection_disappeared = (
            eligible
            and original.detection_count > 0
            and adversarial.detection_count == 0
        )
        class_changed = (
            eligible
            and self.settings.class_change_counts_as_success
            and bool(original.class_ids)
            and bool(adversarial.class_ids)
            and original.class_ids != adversarial.class_ids
        )
        confidence_reduced = eligible and (
            relative_drop >= self.settings.relative_confidence_drop
            or absolute_drop >= self.settings.absolute_confidence_drop
        )
        return (
            detection_disappeared or class_changed or confidence_reduced,
            {
                "eligible_original_prediction": eligible,
                "absolute_confidence_drop": absolute_drop,
                "relative_confidence_drop": relative_drop,
                "detection_disappeared": detection_disappeared,
                "class_changed": class_changed,
                "confidence_reduced": confidence_reduced,
            },
        )

    def _save_adversarial_image(
        self,
        image_rgb: np.ndarray,
        original_path: Path,
        output_directory: Path | None,
    ) -> str:
        if output_directory is None:
            return ""
        output_directory = output_directory.expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            str(original_path.resolve()).encode("utf-8")
        ).hexdigest()[:12]
        destination = output_directory / (
            f"{self.settings.output_prefix}{original_path.stem}_{digest}"
            f"{self.settings.output_extension}"
        )
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(destination), image_bgr):
            raise OSError(f"保存对抗样本失败: {destination}")
        return str(destination)

    def _generate_adversarial_sample(
        self,
        image_path: Path,
        attack_type: str,
        epsilon: float,
        output_directory: Path | None,
    ) -> AdversarialResult:
        if self._attack_engine is None:
            raise RuntimeError("对抗攻击引擎尚未初始化")
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"无法解码图像: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        clean_tensor = self._preprocess_image(image_rgb)
        clean_rgb = self._postprocess_image(clean_tensor)
        attack = self._attack_engine.generate(
            clean_tensor,
            attack_type,
            epsilon,
        )
        adversarial_rgb, realized_perturbation = (
            self._quantize_bounded_adversarial(
                clean_rgb,
                attack.image,
                epsilon,
            )
        )
        # Predictor inference may cache head tensors under inference_mode.
        # Generate gradients first so those caches cannot poison autograd.
        original_prediction = self._predict(clean_rgb)
        adversarial_prediction = self._predict(adversarial_rgb)
        attack_success, success_evidence = self._attack_succeeded(
            original_prediction,
            adversarial_prediction,
        )
        saved_path = self._save_adversarial_image(
            adversarial_rgb,
            image_path,
            output_directory,
        )

        metadata = {
            "epsilon": epsilon,
            "iterations": attack.iterations,
            **realized_perturbation,
            "continuous_perturbation_linf": attack.perturbation_linf,
            "continuous_perturbation_l2": attack.perturbation_l2,
            "continuous_perturbation_rms": attack.perturbation_rms,
            "gradient_linf": attack.gradient_linf,
            "attack_loss_before": attack.attack_loss_before,
            "attack_loss_after": attack.attack_loss_after,
            "original_detection_count": original_prediction.detection_count,
            "adversarial_detection_count": adversarial_prediction.detection_count,
            "original_class_ids": list(original_prediction.class_ids),
            "adversarial_class_ids": list(adversarial_prediction.class_ids),
            **success_evidence,
        }
        return AdversarialResult(
            original_image_path=str(image_path.resolve()),
            adversarial_image_path=saved_path,
            attack_success=attack_success,
            original_confidence=original_prediction.confidence,
            adversarial_confidence=adversarial_prediction.confidence,
            perturbation_norm=realized_perturbation["perturbation_linf"],
            attack_type=attack_type,
            metadata=metadata,
        )

    def _generate_report(
        self,
        attack_results: list[AdversarialResult],
        *,
        attempted_samples: int,
        errors: list[dict[str, str]],
    ) -> RobustnessReport:
        processed = len(attack_results)
        failed = len(errors)
        coverage = processed / attempted_samples if attempted_samples else 0.0
        if not attack_results:
            recommendations = (
                ["没有成功处理的样本，无法评估模型鲁棒性"]
                if attempted_samples
                else ["图像目录中没有符合配置的测试样本"]
            )
            return RobustnessReport(
                total_samples=0,
                successful_attacks=0,
                attack_success_rate=0.0,
                average_perturbation_norm=0.0,
                robustness_score=0.0,
                attack_results=[],
                recommendations=recommendations,
                attempted_samples=attempted_samples,
                failed_samples=failed,
                coverage_rate=coverage,
                errors=errors,
            )

        successful_attacks = sum(
            1 for result in attack_results if result.attack_success
        )
        attack_success_rate = successful_attacks / processed
        average_perturbation = float(
            np.mean(
                [result.perturbation_norm for result in attack_results],
                dtype=np.float64,
            )
        )
        robustness_score = (
            (1.0 - attack_success_rate) * coverage * 100.0
        )
        recommendations: list[str] = []
        if attack_success_rate > self.settings.low_robustness_attack_rate:
            recommendations.append(
                "模型鲁棒性较低，建议加入经过验证的对抗训练与再评估"
            )
        if (
            attack_success_rate
            < self.settings.strong_robustness_attack_rate
        ):
            recommendations.append(
                "当前攻击成功率较低，仍需扩展攻击类型和epsilon范围验证"
            )
        if coverage < 1.0:
            recommendations.append(
                "部分样本攻击失败，需先解决报告中的梯度或输入错误"
            )
        return RobustnessReport(
            total_samples=processed,
            successful_attacks=successful_attacks,
            attack_success_rate=attack_success_rate,
            average_perturbation_norm=average_perturbation,
            robustness_score=robustness_score,
            attack_results=attack_results,
            recommendations=recommendations,
            attempted_samples=attempted_samples,
            failed_samples=failed,
            coverage_rate=coverage,
            errors=errors,
        )

    def export_report(
        self,
        report: RobustnessReport,
        output_path: str | Path,
    ) -> Path:
        """Atomically export all report and per-sample evidence as JSON."""

        if not isinstance(report, RobustnessReport):
            raise TypeError("report 必须是 RobustnessReport")
        target = Path(output_path).expanduser().resolve()
        payload = json.dumps(
            asdict(report),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        if not atomic_write(target, payload, encoding="utf-8"):
            raise OSError(f"鲁棒性报告写入失败: {target}")
        self.logger.info("鲁棒性报告已导出: %s", target)
        return target

    def get_statistics(self) -> dict[str, Any]:
        """Return cumulative attempted, failed, and successful attack counts."""

        completed_tests = self._total_tests - self._failed_tests
        return {
            "total_tests": self._total_tests,
            "successful_attacks": self._successful_attacks,
            "failed_tests": self._failed_tests,
            "completed_tests": completed_tests,
            "attack_success_rate": (
                self._successful_attacks / completed_tests
                if completed_tests > 0
                else 0.0
            ),
            "coverage_rate": (
                completed_tests / self._total_tests
                if self._total_tests > 0
                else 0.0
            ),
        }

    def close(self) -> None:
        """Release the loaded inference runtime and gradient attack engine."""

        if self._closed:
            return
        self._closed = True
        model = self.model
        self.model = None
        self._attack_engine = None
        self._close_model(model)

    release = close

    def __enter__(self) -> "AdversarialTester":
        if self._closed:
            raise RuntimeError("AdversarialTester 已关闭")
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def create_adversarial_tester(
    model_path: str | None = None,
    logger: Optional[logging.Logger] = None,
    device: str | None = None,
    *,
    config: Any = None,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> AdversarialTester:
    """Create an adversarial tester using the unified runtime configuration."""

    return AdversarialTester(
        model_path,
        logger,
        device,
        config=config,
        runtime_factory=runtime_factory,
    )


__all__ = [
    "AdversarialResult",
    "AdversarialTester",
    "PredictionEvidence",
    "RobustnessReport",
    "create_adversarial_tester",
]
