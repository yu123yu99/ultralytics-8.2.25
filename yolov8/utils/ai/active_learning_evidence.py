"""Evidence extraction and deterministic selection for active learning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class PredictionEvidence:
    prediction: np.ndarray
    confidence: float
    uncertainty: float
    margin: float
    entropy: float
    detection_count: int
    task: str


def confidences_from_detection_results(results: Any) -> np.ndarray:
    if not results:
        return np.empty(0, dtype=np.float32)
    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.empty(0, dtype=np.float32)
    confidences = getattr(boxes, "conf", None)
    if confidences is None:
        raise ValueError("检测结果缺少 boxes.conf")
    if hasattr(confidences, "detach"):
        confidences = confidences.detach()
    if hasattr(confidences, "cpu"):
        confidences = confidences.cpu()
    if hasattr(confidences, "numpy"):
        confidences = confidences.numpy()
    return np.asarray(confidences, dtype=np.float32).reshape(-1)


def classification_evidence(
    probabilities: Sequence[float] | np.ndarray,
    *,
    epsilon: float,
) -> PredictionEvidence:
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size == 0 or not np.all(np.isfinite(probs)):
        raise ValueError("分类概率必须是非空有限数组")
    if np.any(probs < 0):
        raise ValueError("分类概率不能为负数")
    total = float(probs.sum())
    if total <= 0:
        raise ValueError("分类概率之和必须大于 0")
    probs = probs / total
    sorted_probs = np.sort(probs)[::-1]
    confidence = float(sorted_probs[0])
    margin = (
        float(sorted_probs[0] - sorted_probs[1])
        if sorted_probs.size >= 2
        else confidence
    )
    raw_entropy = float(-np.sum(probs * np.log(np.clip(probs, epsilon, 1.0))))
    entropy_scale = math.log(probs.size) if probs.size > 1 else 1.0
    return PredictionEvidence(
        prediction=probs.astype(np.float32),
        confidence=confidence,
        uncertainty=1.0 - confidence,
        margin=margin,
        entropy=raw_entropy / entropy_scale,
        detection_count=0,
        task="classification",
    )


def detection_evidence(
    confidences: Sequence[float] | np.ndarray,
    *,
    no_detection_uncertainty: float,
    epsilon: float,
) -> PredictionEvidence:
    confs = np.asarray(confidences, dtype=np.float64).reshape(-1)
    if confs.size == 0:
        return PredictionEvidence(
            prediction=np.empty(0, dtype=np.float32),
            confidence=0.0,
            uncertainty=no_detection_uncertainty,
            margin=0.0,
            entropy=no_detection_uncertainty,
            detection_count=0,
            task="detection",
        )
    if not np.all(np.isfinite(confs)):
        raise ValueError("检测置信度包含非有限值")
    confs = np.clip(confs, 0.0, 1.0)
    binary_entropy = -(
        confs * np.log(np.clip(confs, epsilon, 1.0))
        + (1.0 - confs) * np.log(np.clip(1.0 - confs, epsilon, 1.0))
    ) / math.log(2.0)
    sorted_confs = np.sort(confs)[::-1]
    margin = (
        float(sorted_confs[0] - sorted_confs[1])
        if sorted_confs.size >= 2
        else float(abs(sorted_confs[0] - 0.5) * 2.0)
    )
    uncertainty = float(np.mean(binary_entropy))
    return PredictionEvidence(
        prediction=confs.astype(np.float32),
        confidence=float(np.mean(confs)),
        uncertainty=uncertainty,
        margin=margin,
        entropy=uncertainty,
        detection_count=int(confs.size),
        task="detection",
    )


def extract_visual_feature(
    image_path: str | Path,
    *,
    grid_size: int,
    histogram_bins: int,
    image_reader: Callable[[str], Any] = cv2.imread,
) -> np.ndarray:
    image = image_reader(str(image_path))
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("图像无法读取")
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("图像必须包含三个颜色通道")

    color = image[:, :, :3]
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    histogram_parts = []
    for channel in range(3):
        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [histogram_bins],
            [0, 256],
        ).reshape(-1)
        hist_total = float(hist.sum())
        histogram_parts.append(hist / hist_total if hist_total > 0 else hist)

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    thumbnail = cv2.resize(
        gray,
        (grid_size, grid_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    thumbnail /= 255.0

    feature = np.concatenate(
        [*(part.astype(np.float32) for part in histogram_parts), thumbnail.reshape(-1)]
    )
    norm = float(np.linalg.norm(feature))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("图像特征无效")
    return feature / norm


def distance_to_reference(
    features: np.ndarray,
    reference_features: np.ndarray | None,
) -> np.ndarray:
    if len(features) == 0:
        return np.empty(0, dtype=np.float32)
    if reference_features is not None and len(reference_features) > 0:
        distances = np.linalg.norm(
            features[:, None, :] - reference_features[None, :, :],
            axis=2,
        )
        return np.min(distances, axis=1)
    centroid = np.mean(features, axis=0, keepdims=True)
    return np.linalg.norm(features - centroid, axis=1)


def farthest_first_selection(
    features: np.ndarray,
    *,
    budget: int,
    reference_features: np.ndarray | None = None,
    base_scores: np.ndarray | None = None,
    base_weight: float = 0.0,
    diversity_weight: float = 1.0,
) -> list[tuple[int, float, float]]:
    """Select indices by deterministic MaxMin and return joint/diversity scores."""
    if budget <= 0 or len(features) == 0:
        return []
    if features.ndim != 2 or not np.all(np.isfinite(features)):
        raise ValueError("特征矩阵必须是二维有限数组")
    if base_scores is not None:
        base_scores = np.asarray(base_scores, dtype=np.float64).reshape(-1)
        if len(base_scores) != len(features) or not np.all(np.isfinite(base_scores)):
            raise ValueError("基础评分必须与特征数量一致")

    selected: list[int] = []
    available = np.ones(len(features), dtype=bool)
    reference = (
        np.asarray(reference_features, dtype=np.float32)
        if reference_features is not None and len(reference_features) > 0
        else None
    )

    output: list[tuple[int, float, float]] = []
    for _ in range(min(budget, len(features))):
        current_reference = reference
        if selected:
            selected_features = features[np.asarray(selected)]
            current_reference = (
                selected_features
                if current_reference is None
                else np.vstack([current_reference, selected_features])
            )
        diversity = distance_to_reference(features, current_reference)
        normalized_diversity = np.clip(diversity / 2.0, 0.0, 1.0)
        joint = diversity_weight * normalized_diversity
        if base_scores is not None:
            joint = joint + base_weight * base_scores
        joint[~available] = -np.inf
        index = int(np.argmax(joint))
        selected.append(index)
        available[index] = False
        output.append(
            (
                index,
                float(joint[index]),
                float(normalized_diversity[index]),
            )
        )
    return output


__all__ = [
    "PredictionEvidence",
    "classification_evidence",
    "confidences_from_detection_results",
    "detection_evidence",
    "distance_to_reference",
    "extract_visual_feature",
    "farthest_first_selection",
]
