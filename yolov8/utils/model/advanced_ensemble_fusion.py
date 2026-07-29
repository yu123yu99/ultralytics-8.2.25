"""Pure detection fusion and validation algorithms."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from ensemble_boxes import weighted_boxes_fusion

from yolov8.utils.model.advanced_ensemble_types import ModelPrediction


_EMPTY_BOXES = np.empty((0, 4), dtype=np.float32)
_EMPTY_SCORES = np.empty((0,), dtype=np.float32)
_EMPTY_CLASSES = np.empty((0,), dtype=np.int64)


def empty_detections() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _EMPTY_BOXES.copy(), _EMPTY_SCORES.copy(), _EMPTY_CLASSES.copy()


def _unit_interval(value: float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be in [0, 1]")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be in [0, 1]") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{label} must be in [0, 1]")
    return parsed


def _positive_integer(value: int, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return int(numeric)


def _validated_classes(values: np.ndarray, label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{label} classes must be one-dimensional")
    try:
        numeric = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} classes must be non-negative integers") from exc
    if (
        not np.all(np.isfinite(numeric))
        or np.any(numeric < 0)
        or not np.all(numeric == np.floor(numeric))
    ):
        raise ValueError(f"{label} classes must be non-negative integers")
    return np.ascontiguousarray(numeric.astype(np.int64))


def _validated_detection_arrays(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    *,
    label: str,
    image_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parsed_boxes = np.asarray(boxes, dtype=np.float32)
    parsed_scores = np.asarray(scores, dtype=np.float32)
    parsed_classes = _validated_classes(classes, label)
    if parsed_boxes.ndim != 2 or parsed_boxes.shape[1:] != (4,):
        raise ValueError(f"{label} boxes must have shape (N, 4)")
    if parsed_scores.ndim != 1:
        raise ValueError(f"{label} scores must be one-dimensional")
    if len(parsed_boxes) != len(parsed_scores) or len(parsed_boxes) != len(parsed_classes):
        raise ValueError(f"{label} detection array lengths do not match")
    if not np.all(np.isfinite(parsed_boxes)) or not np.all(np.isfinite(parsed_scores)):
        raise ValueError(f"{label} detections contain non-finite values")
    if np.any(parsed_scores < 0.0) or np.any(parsed_scores > 1.0):
        raise ValueError(f"{label} scores must be in [0, 1]")
    if len(parsed_boxes):
        invalid = (
            np.any(parsed_boxes[:, 0] < 0)
            or np.any(parsed_boxes[:, 1] < 0)
            or np.any(parsed_boxes[:, 2] <= parsed_boxes[:, 0])
            or np.any(parsed_boxes[:, 3] <= parsed_boxes[:, 1])
        )
        if image_shape is not None:
            height, width = image_shape
            invalid = invalid or np.any(parsed_boxes[:, 2] > width) or np.any(
                parsed_boxes[:, 3] > height
            )
        if invalid:
            raise ValueError(f"{label} boxes are outside the image or have zero area")
    return (
        np.ascontiguousarray(parsed_boxes),
        np.ascontiguousarray(parsed_scores),
        parsed_classes,
    )


def validate_prediction(prediction: ModelPrediction) -> ModelPrediction:
    model_id = str(prediction.model_id).strip()
    if not model_id:
        raise ValueError("Prediction model_id cannot be empty")

    try:
        shape = tuple(prediction.image_shape)
    except TypeError as exc:
        raise ValueError(
            f"{model_id} image_shape must contain height and width"
        ) from exc
    if len(shape) != 2 or any(isinstance(value, bool) for value in shape):
        raise ValueError(f"{model_id} image_shape must contain height and width")
    try:
        numeric_shape = (float(shape[0]), float(shape[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{model_id} image_shape must contain height and width") from exc
    if (
        not all(math.isfinite(value) and value.is_integer() for value in numeric_shape)
        or numeric_shape[0] <= 0
        or numeric_shape[1] <= 0
    ):
        raise ValueError(f"{model_id} image_shape values must be positive")
    height, width = int(numeric_shape[0]), int(numeric_shape[1])

    boxes, scores, classes = _validated_detection_arrays(
        prediction.boxes,
        prediction.scores,
        prediction.classes,
        label=model_id,
        image_shape=(height, width),
    )

    if isinstance(prediction.confidence, bool):
        raise ValueError(f"{model_id} confidence must be in [0, 1]")
    confidence = float(prediction.confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"{model_id} confidence must be in [0, 1]")

    return ModelPrediction(
        model_id=model_id,
        boxes=np.ascontiguousarray(boxes),
        scores=np.ascontiguousarray(scores),
        classes=np.ascontiguousarray(classes),
        confidence=confidence,
        image_shape=(height, width),
    )


def validate_predictions(
    predictions: Sequence[ModelPrediction],
) -> tuple[ModelPrediction, ...]:
    if not predictions:
        raise ValueError("At least one model prediction is required")
    validated = tuple(validate_prediction(prediction) for prediction in predictions)
    model_ids = [prediction.model_id for prediction in validated]
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Prediction model_id values must be unique")
    shapes = {prediction.image_shape for prediction in validated}
    if len(shapes) != 1:
        raise ValueError("All ensemble predictions must use the same image shape")
    return validated


def normalize_model_weights(
    model_ids: Sequence[str], weights: Mapping[str, float]
) -> dict[str, float]:
    if len(model_ids) != len(set(model_ids)) or not model_ids:
        raise ValueError("Model IDs must be non-empty and unique")
    expected = set(model_ids)
    if set(weights) != expected:
        raise ValueError("Model weights must contain every ensemble model exactly once")
    normalized: dict[str, float] = {}
    for model_id in model_ids:
        value = weights[model_id]
        if isinstance(value, bool):
            raise ValueError("Model weights must be finite non-negative numbers")
        parsed = float(value)
        if not math.isfinite(parsed) or parsed < 0:
            raise ValueError("Model weights must be finite non-negative numbers")
        normalized[model_id] = parsed
    total = sum(normalized.values())
    if total <= 0:
        raise ValueError("At least one model weight must be positive")
    return {model_id: value / total for model_id, value in normalized.items()}


def weighted_box_fusion(
    predictions: Sequence[ModelPrediction],
    model_weights: Mapping[str, float],
    *,
    iou_threshold: float,
    confidence_threshold: float,
    max_detections: int,
    class_weights: Mapping[int, Mapping[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iou_threshold = _unit_interval(iou_threshold, "Fusion IoU threshold")
    confidence_threshold = _unit_interval(
        confidence_threshold, "Fusion confidence threshold"
    )
    max_detections = _positive_integer(max_detections, "Fusion max_detections")
    validated = validate_predictions(predictions)
    base_weights = normalize_model_weights(
        [prediction.model_id for prediction in validated], model_weights
    )
    normalized_class_weights: dict[int, Mapping[str, float]] = {}
    if class_weights is not None:
        if not isinstance(class_weights, Mapping):
            raise ValueError("Fusion class_weights must be a mapping")
        model_ids = [prediction.model_id for prediction in validated]
        for raw_class_id, overrides in class_weights.items():
            if isinstance(raw_class_id, bool):
                raise ValueError("Fusion class IDs must be non-negative integers")
            try:
                numeric_class_id = float(raw_class_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("Fusion class IDs must be non-negative integers") from exc
            if (
                not math.isfinite(numeric_class_id)
                or not numeric_class_id.is_integer()
                or numeric_class_id < 0
            ):
                raise ValueError("Fusion class IDs must be non-negative integers")
            if not isinstance(overrides, Mapping):
                raise ValueError("Each fusion class weight entry must be a mapping")
            unknown = set(overrides) - set(model_ids)
            if unknown:
                raise ValueError(f"Unknown class-weight model IDs: {sorted(unknown)}")
            effective = {
                model_id: overrides.get(model_id, base_weights[model_id])
                for model_id in model_ids
            }
            normalize_model_weights(model_ids, effective)
            normalized_class_weights[int(numeric_class_id)] = overrides

    height, width = validated[0].image_shape
    class_ids = sorted(
        {int(class_id) for prediction in validated for class_id in prediction.classes}
    )
    if not class_ids:
        return empty_detections()

    fused_boxes: list[np.ndarray] = []
    fused_scores: list[np.ndarray] = []
    fused_classes: list[np.ndarray] = []
    scale = np.array([width, height, width, height], dtype=np.float32)

    for class_id in class_ids:
        boxes_list: list[np.ndarray] = []
        scores_list: list[np.ndarray] = []
        labels_list: list[np.ndarray] = []
        effective_weights: list[float] = []
        overrides = normalized_class_weights.get(class_id, {})
        for prediction in validated:
            mask = prediction.classes == class_id
            boxes_list.append(prediction.boxes[mask] / scale)
            scores_list.append(prediction.scores[mask])
            labels_list.append(
                np.full(int(np.count_nonzero(mask)), class_id, dtype=np.int64)
            )
            effective_weights.append(
                float(overrides.get(prediction.model_id, base_weights[prediction.model_id]))
            )
        effective = normalize_model_weights(
            [prediction.model_id for prediction in validated],
            dict(
                zip(
                    (prediction.model_id for prediction in validated),
                    effective_weights,
                    strict=True,
                )
            ),
        )
        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=[effective[prediction.model_id] for prediction in validated],
            iou_thr=iou_threshold,
            skip_box_thr=confidence_threshold,
            conf_type="avg",
            allows_overflow=False,
        )
        if len(boxes):
            keep = scores >= confidence_threshold
            fused_boxes.append(np.asarray(boxes[keep] * scale, dtype=np.float32))
            fused_scores.append(np.asarray(scores[keep], dtype=np.float32))
            fused_classes.append(np.asarray(labels[keep], dtype=np.int64))

    if not fused_boxes:
        return empty_detections()
    boxes = np.concatenate(fused_boxes, axis=0)
    scores = np.concatenate(fused_scores, axis=0)
    classes = np.concatenate(fused_classes, axis=0)
    order = np.argsort(scores, kind="stable")[::-1][:max_detections]
    return boxes[order], scores[order], classes[order]


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    *,
    iou_threshold: float,
    max_detections: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iou_threshold = _unit_interval(iou_threshold, "NMS IoU threshold")
    max_detections = _positive_integer(max_detections, "NMS max_detections")
    boxes, scores, classes = _validated_detection_arrays(
        boxes, scores, classes, label="NMS"
    )
    if not len(boxes):
        return empty_detections()

    import torch
    from torchvision.ops import batched_nms

    keep = batched_nms(
        torch.as_tensor(boxes, dtype=torch.float32),
        torch.as_tensor(scores, dtype=torch.float32),
        torch.as_tensor(classes, dtype=torch.int64),
        iou_threshold,
    ).cpu().numpy()[:max_detections]
    return boxes[keep], scores[keep], classes.astype(np.int64)[keep]


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32)
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.float32)
    top_left = np.maximum(np.asarray(box[:2], dtype=np.float32), boxes[:, :2])
    bottom_right = np.minimum(np.asarray(box[2:], dtype=np.float32), boxes[:, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0.0, None), axis=1)
    area = float(np.prod(np.clip(np.asarray(box[2:]) - np.asarray(box[:2]), 0.0, None)))
    areas = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0.0, None), axis=1)
    union = area + areas - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float32),
        where=union > 0,
    )


def consensus_filter(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    predictions: Sequence[ModelPrediction],
    *,
    iou_threshold: float,
    confidence_threshold: float,
    min_votes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    validated = validate_predictions(predictions)
    iou_threshold = _unit_interval(iou_threshold, "Consensus IoU threshold")
    confidence_threshold = _unit_interval(
        confidence_threshold, "Consensus confidence threshold"
    )
    min_votes = _positive_integer(min_votes, "Consensus min_votes")
    if min_votes > len(validated):
        raise ValueError("Consensus min_votes cannot exceed the model count")
    boxes, scores, classes = _validated_detection_arrays(
        boxes,
        scores,
        classes,
        label="Consensus",
        image_shape=validated[0].image_shape,
    )
    keep: list[int] = []
    for index, (fused_box, class_id) in enumerate(
        zip(boxes, classes, strict=True)
    ):
        votes = 0
        for prediction in validated:
            candidates = (
                (prediction.classes == int(class_id))
                & (prediction.scores >= confidence_threshold)
            )
            if np.any(box_iou(fused_box, prediction.boxes[candidates]) >= iou_threshold):
                votes += 1
        if votes >= min_votes:
            keep.append(index)
    selected = np.asarray(keep, dtype=np.int64)
    return boxes[selected], scores[selected], classes[selected]


def detection_f1(
    prediction: ModelPrediction,
    ground_truth_boxes: np.ndarray,
    ground_truth_classes: np.ndarray,
    *,
    iou_threshold: float,
    confidence_threshold: float,
) -> float:
    validated = validate_prediction(prediction)
    iou_threshold = _unit_interval(iou_threshold, "Evaluation IoU threshold")
    confidence_threshold = _unit_interval(
        confidence_threshold, "Evaluation confidence threshold"
    )
    gt_boxes = np.asarray(ground_truth_boxes, dtype=np.float32)
    gt_classes = _validated_classes(ground_truth_classes, "Ground-truth")
    if gt_boxes.ndim != 2 or gt_boxes.shape[1:] != (4,):
        raise ValueError("Ground-truth boxes must have shape (N, 4)")
    if gt_classes.ndim != 1 or len(gt_boxes) != len(gt_classes):
        raise ValueError("Ground-truth boxes and classes do not match")
    height, width = validated.image_shape
    if (
        not np.all(np.isfinite(gt_boxes))
        or (
            len(gt_boxes)
            and (
                np.any(gt_boxes[:, 0] < 0)
                or np.any(gt_boxes[:, 1] < 0)
                or np.any(gt_boxes[:, 2] > width)
                or np.any(gt_boxes[:, 3] > height)
                or np.any(gt_boxes[:, 2] <= gt_boxes[:, 0])
                or np.any(gt_boxes[:, 3] <= gt_boxes[:, 1])
            )
        )
    ):
        raise ValueError("Ground-truth detections are invalid")

    selected = np.flatnonzero(validated.scores >= confidence_threshold)
    selected = selected[np.argsort(validated.scores[selected], kind="stable")[::-1]]
    matched: set[int] = set()
    true_positives = 0
    for prediction_index in selected:
        candidates = np.flatnonzero(
            (gt_classes == validated.classes[prediction_index])
            & ~np.isin(np.arange(len(gt_classes)), list(matched))
        )
        if not len(candidates):
            continue
        overlaps = box_iou(validated.boxes[prediction_index], gt_boxes[candidates])
        best_local = int(np.argmax(overlaps))
        if float(overlaps[best_local]) >= iou_threshold:
            matched.add(int(candidates[best_local]))
            true_positives += 1

    false_positives = len(selected) - true_positives
    false_negatives = len(gt_boxes) - true_positives
    denominator = 2 * true_positives + false_positives + false_negatives
    return 1.0 if denominator == 0 else (2.0 * true_positives) / denominator


__all__ = [
    "box_iou",
    "class_aware_nms",
    "consensus_filter",
    "detection_f1",
    "empty_detections",
    "normalize_model_weights",
    "validate_prediction",
    "validate_predictions",
    "weighted_box_fusion",
]
