"""Model-agnostic active-learning rounds with transactional pool updates."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn

from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.utils.ai.active_learning_evidence import (
    PredictionEvidence,
    classification_evidence,
    confidences_from_detection_results,
    detection_evidence,
    farthest_first_selection,
)
from yolov8.utils.common.file import atomic_write


class SamplingStrategy(Enum):
    UNCERTAINTY = "uncertainty"
    MARGIN = "margin"
    ENTROPY = "entropy"
    RANDOM = "random"
    DIVERSE = "diverse"


@dataclass
class Sample:
    """One active-learning candidate and its measured evidence."""

    image_path: str
    features: Optional[np.ndarray] = None
    prediction: Optional[np.ndarray] = None
    confidence: float = 0.0
    uncertainty: float = 0.0
    margin: float = 0.0
    entropy: float = 0.0
    label: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


PredictionAdapter = Callable[[Any, str, str], PredictionEvidence | np.ndarray]
DatasetUpdateCallback = Callable[[list[Sample]], Any]
RetrainCallback = Callable[[Any, Any, list[Sample]], Any]


class ActiveLearningSystem:
    """Coordinate scoring, selection, labeling, pool updates, and retraining."""

    def __init__(
        self,
        model: Any,
        initial_labeled_data: Any,
        unlabeled_pool: list[str],
        strategy: SamplingStrategy = SamplingStrategy.UNCERTAINTY,
        budget_per_round: Optional[int] = None,
        *,
        config: Any = None,
        prediction_adapter: Optional[PredictionAdapter] = None,
        dataset_update_callback: Optional[DatasetUpdateCallback] = None,
        retrain_callback: Optional[RetrainCallback] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.settings = ActiveLearningSettings.from_config(config)
        self.model = model
        self.labeled_data = initial_labeled_data
        self.unlabeled_pool = list(dict.fromkeys(str(path) for path in unlabeled_pool))
        self.strategy = (
            strategy
            if isinstance(strategy, SamplingStrategy)
            else SamplingStrategy(str(strategy))
        )
        self.budget = self._validated_budget(
            self.settings.budget
            if budget_per_round is None
            else budget_per_round
        )
        self.prediction_adapter = prediction_adapter
        self.dataset_update_callback = dataset_update_callback
        self.retrain_callback = retrain_callback
        self.logger = logger or logging.getLogger(self.__class__.__name__)

        self.current_round = 0
        self.labeling_history: list[dict[str, Any]] = []
        self.newly_labeled_samples: list[Sample] = []
        self.round_history: list[dict[str, Any]] = []
        self.last_round_report: Optional[dict[str, Any]] = None

    @staticmethod
    def _validated_budget(value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("budget_per_round 必须是正整数")
        try:
            normalized = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("budget_per_round 必须是正整数") from exc
        if normalized != value or normalized <= 0:
            raise ValueError("budget_per_round 必须是正整数")
        return normalized

    def _classification_prediction(
        self,
        image_path: str,
        device: str,
    ) -> PredictionEvidence:
        from PIL import Image
        import torchvision.transforms as transforms

        transform = transforms.Compose(
            [
                transforms.Resize(
                    (
                        self.settings.classification_input_size,
                        self.settings.classification_input_size,
                    )
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=self.settings.classification_mean,
                    std=self.settings.classification_std,
                ),
            ]
        )
        with Image.open(image_path) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

        output = self.model(tensor)
        if isinstance(output, dict):
            output = output.get("logits")
        elif isinstance(output, (tuple, list)):
            output = output[0] if output else None
        if not torch.is_tensor(output):
            raise TypeError("分类模型必须返回 logits 张量")
        logits = output.reshape(output.shape[0], -1)
        if logits.shape[0] != 1:
            raise ValueError("主动学习单图预测必须返回一个批次结果")
        probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
        return classification_evidence(
            probabilities,
            epsilon=self.settings.entropy_epsilon,
        )

    def _detector_prediction(self, image_path: str) -> PredictionEvidence:
        results = self.model.predict(
            image_path,
            verbose=False,
            conf=self.settings.inference_conf,
            device=self.settings.inference_device,
        )
        return detection_evidence(
            confidences_from_detection_results(results),
            no_detection_uncertainty=self.settings.no_detection_uncertainty,
            epsilon=self.settings.entropy_epsilon,
        )

    def _predict_sample(self, image_path: str, device: str) -> PredictionEvidence:
        if self.prediction_adapter is not None:
            output = self.prediction_adapter(self.model, image_path, device)
            if isinstance(output, PredictionEvidence):
                return output
            return classification_evidence(
                np.asarray(output),
                epsilon=self.settings.entropy_epsilon,
            )
        if hasattr(self.model, "predict") and callable(self.model.predict):
            return self._detector_prediction(image_path)
        return self._classification_prediction(image_path, device)

    def compute_uncertainty(
        self,
        samples: list[Sample],
        device: Optional[str] = None,
    ) -> list[Sample]:
        """Populate evidence while retaining explicit per-sample failure details."""
        resolved_device = device or self.settings.classification_device
        original_training = getattr(self.model, "training", None)
        if isinstance(self.model, nn.Module):
            self.model.eval()
            self.model.to(resolved_device)

        try:
            with torch.no_grad():
                for sample in samples:
                    sample.metadata.pop("scoring_error", None)
                    try:
                        evidence = self._predict_sample(
                            sample.image_path,
                            resolved_device,
                        )
                        sample.prediction = evidence.prediction
                        sample.features = (
                            evidence.prediction.copy()
                            if evidence.prediction.size
                            else None
                        )
                        sample.confidence = evidence.confidence
                        sample.uncertainty = evidence.uncertainty
                        sample.margin = evidence.margin
                        sample.entropy = evidence.entropy
                        sample.metadata.update(
                            {
                                "scoring_status": "ok",
                                "task": evidence.task,
                                "detection_count": evidence.detection_count,
                            }
                        )
                    except Exception as exc:
                        sample.metadata.update(
                            {
                                "scoring_status": "failed",
                                "scoring_error": str(exc),
                            }
                        )
                        self.logger.warning(
                            "样本评分失败 %s: %s",
                            sample.image_path,
                            exc,
                        )
        finally:
            if isinstance(self.model, nn.Module) and original_training is not None:
                self.model.train(bool(original_training))
        return samples

    def select_samples(self, samples: list[Sample]) -> list[Sample]:
        """Select no more than the configured round budget."""
        candidates = [
            sample
            for sample in samples
            if sample.metadata.get("scoring_status") != "failed"
        ]
        if self.strategy == SamplingStrategy.UNCERTAINTY:
            ordered = sorted(
                candidates,
                key=lambda sample: (-sample.uncertainty, sample.image_path),
            )
        elif self.strategy == SamplingStrategy.MARGIN:
            ordered = sorted(
                candidates,
                key=lambda sample: (sample.margin, sample.image_path),
            )
        elif self.strategy == SamplingStrategy.ENTROPY:
            ordered = sorted(
                candidates,
                key=lambda sample: (-sample.entropy, sample.image_path),
            )
        elif self.strategy == SamplingStrategy.RANDOM:
            ordered = candidates.copy()
            rng = np.random.default_rng(
                self.settings.random_seed + self.current_round
            )
            rng.shuffle(ordered)
        elif self.strategy == SamplingStrategy.DIVERSE:
            ordered = self._diverse_selection(candidates)
        else:
            raise ValueError(f"不支持的采样策略: {self.strategy}")
        return ordered[: self.budget]

    def _diverse_selection(
        self,
        samples: list[Sample],
        k: Optional[int] = None,
    ) -> list[Sample]:
        target = min(self.budget if k is None else self._validated_budget(k), len(samples))
        if target <= 0:
            return []

        valid: list[tuple[Sample, np.ndarray]] = []
        feature_shape: Optional[tuple[int, ...]] = None
        for sample in samples:
            feature = sample.features
            if feature is None:
                feature = sample.prediction
            if feature is None:
                continue
            normalized = np.asarray(feature, dtype=np.float32).reshape(-1)
            if normalized.size == 0 or not np.all(np.isfinite(normalized)):
                continue
            if feature_shape is None:
                feature_shape = normalized.shape
            if normalized.shape == feature_shape:
                valid.append((sample, normalized))

        selected_samples: list[Sample] = []
        if valid:
            matrix = np.vstack([feature for _, feature in valid])
            norm = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.maximum(norm, self.settings.entropy_epsilon)
            selected = farthest_first_selection(matrix, budget=target)
            selected_samples.extend(valid[index][0] for index, _, _ in selected)

        if len(selected_samples) < target:
            selected_ids = {id(sample) for sample in selected_samples}
            remaining = [
                sample for sample in samples if id(sample) not in selected_ids
            ]
            rng = np.random.default_rng(
                self.settings.random_seed + self.current_round
            )
            rng.shuffle(remaining)
            selected_samples.extend(remaining[: target - len(selected_samples)])
        return selected_samples

    def request_labels(
        self,
        samples: list[Sample],
        labeling_func: Optional[Callable[[str], Any]] = None,
    ) -> list[Sample]:
        """Return only samples that received a non-null label."""
        if labeling_func is None:
            self.logger.warning(
                "未提供标注回调，%d 个样本保持在未标注池中",
                len(samples),
            )
            return []

        labeled: list[Sample] = []
        for sample in samples:
            sample.metadata.pop("labeling_error", None)
            try:
                label = labeling_func(sample.image_path)
                if label is None:
                    raise ValueError("标注回调返回空标签")
                sample.label = label
                sample.metadata["labeling_status"] = "ok"
                labeled.append(sample)
            except Exception as exc:
                sample.metadata.update(
                    {
                        "labeling_status": "failed",
                        "labeling_error": str(exc),
                    }
                )
                self.logger.warning(
                    "样本标注失败 %s: %s",
                    sample.image_path,
                    exc,
                )
        return labeled

    @staticmethod
    def _serializable_label(label: Any) -> Any:
        if hasattr(label, "item"):
            return label.item()
        return label

    def add_to_labeled_pool(
        self,
        samples: list[Sample],
        *,
        round_id: Optional[int] = None,
    ) -> list[Sample]:
        """Commit valid labels after the optional dataset adapter succeeds."""
        valid = [sample for sample in samples if sample.label is not None]
        if not valid:
            return []
        if self.dataset_update_callback is not None:
            result = self.dataset_update_callback(valid)
            if result is False:
                raise RuntimeError("数据集更新回调拒绝了新标注样本")

        committed_round = (
            self.current_round if round_id is None else int(round_id)
        )
        self.newly_labeled_samples.extend(valid)
        for sample in valid:
            self.labeling_history.append(
                {
                    "round": committed_round,
                    "image_path": sample.image_path,
                    "label": self._serializable_label(sample.label),
                    "uncertainty": sample.uncertainty,
                    "confidence": sample.confidence,
                }
            )
        return valid

    def retrain_model(
        self,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        *,
        new_samples: Optional[list[Sample]] = None,
    ) -> Any:
        """Run an injected detector retrainer or a validated classification loop."""
        selected_epochs = self.settings.retrain_epochs if epochs is None else epochs
        selected_lr = (
            self.settings.retrain_learning_rate
            if learning_rate is None
            else learning_rate
        )
        selected_epochs = self._validated_budget(selected_epochs)
        if isinstance(selected_lr, bool):
            raise ValueError("learning_rate 必须是正数")
        selected_lr = float(selected_lr)
        if not np.isfinite(selected_lr) or selected_lr <= 0:
            raise ValueError("learning_rate 必须是正数")

        current_samples = list(new_samples or [])
        if self.retrain_callback is not None:
            return self.retrain_callback(
                self.model,
                self.labeled_data,
                current_samples,
            )
        if self.labeled_data is None:
            raise RuntimeError("未提供可训练数据或 retrain_callback")
        try:
            if len(self.labeled_data) == 0:
                raise RuntimeError("标注数据为空，无法执行增量训练")
        except TypeError:
            pass

        optimizer = torch.optim.Adam(self.model.parameters(), lr=selected_lr)
        criterion = nn.CrossEntropyLoss()
        try:
            model_device = next(self.model.parameters()).device
        except StopIteration:
            model_device = torch.device(self.settings.classification_device)

        epoch_losses: list[float] = []
        self.model.train()
        for _epoch in range(selected_epochs):
            total_loss = 0.0
            batch_count = 0
            for data, target in self.labeled_data:
                data = data.to(model_device)
                target = target.to(model_device)
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                batch_count += 1
            if batch_count == 0:
                raise RuntimeError("标注数据没有产生任何训练批次")
            epoch_losses.append(total_loss / batch_count)
        return epoch_losses

    def _round_candidates(self, round_id: int) -> list[str]:
        if len(self.unlabeled_pool) <= self.settings.max_candidates_per_round:
            return self.unlabeled_pool.copy()
        rng = np.random.default_rng(self.settings.random_seed + round_id)
        indices = rng.choice(
            len(self.unlabeled_pool),
            size=self.settings.max_candidates_per_round,
            replace=False,
        )
        return [self.unlabeled_pool[index] for index in sorted(indices.tolist())]

    def run_active_learning_round(
        self,
        labeling_func: Optional[Callable[[str], Any]] = None,
        retrain: bool = True,
        device: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute one round and mutate the pool only for committed labels."""
        round_id = self.current_round + 1
        candidate_paths = self._round_candidates(round_id)
        if not candidate_paths:
            report = {
                "round": round_id,
                "status": "no_candidates",
                "candidates": 0,
                "scored": 0,
                "selected": 0,
                "labeled": 0,
                "remaining_unlabeled": 0,
            }
            self.round_history.append(report)
            self.last_round_report = report
            return report

        candidates = self.compute_uncertainty(
            [Sample(image_path=path) for path in candidate_paths],
            device=device,
        )
        scored = [
            sample
            for sample in candidates
            if sample.metadata.get("scoring_status") == "ok"
        ]
        selected = self.select_samples(scored)
        labeled = self.request_labels(selected, labeling_func)
        committed = self.add_to_labeled_pool(labeled, round_id=round_id)

        committed_paths = {sample.image_path for sample in committed}
        self.unlabeled_pool = [
            path for path in self.unlabeled_pool if path not in committed_paths
        ]
        if committed:
            self.current_round = round_id

        report: dict[str, Any] = {
            "round": round_id,
            "status": "completed" if committed else "labeling_incomplete",
            "candidates": len(candidates),
            "scored": len(scored),
            "scoring_failed": len(candidates) - len(scored),
            "selected": len(selected),
            "labeled": len(committed),
            "remaining_unlabeled": len(self.unlabeled_pool),
            "retrained": False,
        }
        if retrain and committed:
            try:
                self.retrain_model(new_samples=committed)
                report["retrained"] = True
            except Exception as exc:
                report["status"] = "labels_committed_retrain_failed"
                report["retrain_error"] = str(exc)
                self.logger.error("主动学习增量训练失败: %s", exc)

        self.round_history.append(report)
        self.last_round_report = report
        return report

    def save_history(self, output_path: str) -> None:
        """Atomically persist JSON-safe labeling history."""
        target = Path(output_path)
        payload = json.dumps(
            self.labeling_history,
            ensure_ascii=False,
            indent=2,
        )
        if not atomic_write(target, payload + "\n", encoding="utf-8"):
            raise OSError(f"无法原子写入标注历史: {target}")

    def get_statistics(self) -> dict[str, Any]:
        return {
            "total_rounds": self.current_round,
            "total_labeled": len(self.labeling_history),
            "remaining_unlabeled": len(self.unlabeled_pool),
            "strategy": self.strategy.value,
            "budget_per_round": self.budget,
            "round_attempts": len(self.round_history),
        }


__all__ = ["ActiveLearningSystem", "Sample", "SamplingStrategy"]
