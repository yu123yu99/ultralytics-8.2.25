"""Detection error analysis for industrial defect experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from yolov8.experiments.industrial_manifest import load_manifest


@dataclass(slots=True)
class ErrorCounter:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    misclassification: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(slots=True)
class DetectionErrorResult:
    summary: ErrorCounter
    by_condition: dict[str, ErrorCounter] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "by_condition": {
                condition: counter.to_dict()
                for condition, counter in sorted(self.by_condition.items())
            },
        }


@dataclass(slots=True)
class _Box:
    class_id: int
    cx: float
    cy: float
    width: float
    height: float
    confidence: float = 0.0

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        half_w = self.width / 2.0
        half_h = self.height / 2.0
        return (
            self.cx - half_w,
            self.cy - half_h,
            self.cx + half_w,
            self.cy + half_h,
        )


def _load_dataset_yaml(data_config: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(data_config)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        payload = {}
    root = Path(str(payload.get("path", "") or ""))
    if not root.is_absolute():
        root = (path.parent / root).resolve() if str(root) else path.parent.resolve()
    return root, payload


def _resolve_label_dir(data_config: str | Path, split: str) -> Path:
    root, payload = _load_dataset_yaml(data_config)
    split_path = Path(str(payload.get(split, f"images/{split}") or f"images/{split}"))
    if split_path.is_absolute():
        image_dir = split_path
    else:
        image_dir = (root / split_path).resolve()
    parts = list(image_dir.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts)
    return image_dir.parent.parent / "labels" / image_dir.name


def _parse_yolo_label_line(line: str, *, prediction: bool) -> _Box | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        class_id = int(float(parts[0]))
        if prediction and len(parts) >= 6:
            confidence = float(parts[1])
            cx, cy, width, height = map(float, parts[2:6])
        else:
            cx, cy, width, height = map(float, parts[1:5])
            confidence = float(parts[5]) if prediction and len(parts) >= 6 else 0.0
    except ValueError:
        return None
    return _Box(class_id, cx, cy, width, height, confidence)


def _read_boxes(path: Path, *, prediction: bool) -> list[_Box]:
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        box = _parse_yolo_label_line(line, prediction=prediction)
        if box is not None:
            boxes.append(box)
    return boxes


def _iou(left: _Box, right: _Box) -> float:
    lx1, ly1, lx2, ly2 = left.xyxy
    rx1, ry1, rx2, ry2 = right.xyxy
    ix1 = max(lx1, rx1)
    iy1 = max(ly1, ry1)
    ix2 = min(lx2, rx2)
    iy2 = min(ly2, ry2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    intersection = inter_w * inter_h
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _condition_counter(by_condition: dict[str, ErrorCounter], condition: str) -> ErrorCounter:
    if condition not in by_condition:
        by_condition[condition] = ErrorCounter()
    return by_condition[condition]


def _apply(counter: ErrorCounter, field_name: str) -> None:
    setattr(counter, field_name, getattr(counter, field_name) + 1)


def _apply_event(summary: ErrorCounter, by_condition: dict[str, ErrorCounter], conditions: list[str], field_name: str) -> None:
    _apply(summary, field_name)
    for condition in conditions:
        _apply(_condition_counter(by_condition, condition), field_name)


def _conditions_for_stem(manifest_path: str | Path | None, default_condition: str) -> dict[str, list[str]]:
    if not manifest_path:
        return {}
    path = Path(manifest_path)
    if not path.is_file():
        return {}
    mapping = load_manifest(path).conditions_for_stem()
    return {stem: (conditions or [default_condition]) for stem, conditions in mapping.items()}


def analyze_detection_errors(
    *,
    data_config: str | Path,
    prediction_labels_dir: str | Path,
    manifest_path: str | Path | None = None,
    split: str,
    iou_threshold: float,
    default_condition: str,
) -> DetectionErrorResult:
    label_dir = _resolve_label_dir(data_config, split)
    pred_dir = Path(prediction_labels_dir)
    condition_map = _conditions_for_stem(manifest_path, default_condition)
    stems = {path.stem for path in label_dir.glob("*.txt")} | {path.stem for path in pred_dir.glob("*.txt")}
    summary = ErrorCounter()
    by_condition: dict[str, ErrorCounter] = {}

    for stem in sorted(stems):
        gt_boxes = _read_boxes(label_dir / f"{stem}.txt", prediction=False)
        pred_boxes = _read_boxes(pred_dir / f"{stem}.txt", prediction=True)
        conditions = condition_map.get(stem, [default_condition])
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()

        pairs: list[tuple[float, int, int]] = []
        for pred_index, pred_box in enumerate(pred_boxes):
            for gt_index, gt_box in enumerate(gt_boxes):
                score = _iou(pred_box, gt_box)
                if score >= iou_threshold:
                    pairs.append((score, pred_index, gt_index))
        pairs.sort(reverse=True)

        for _score, pred_index, gt_index in pairs:
            if pred_index in matched_pred or gt_index in matched_gt:
                continue
            matched_pred.add(pred_index)
            matched_gt.add(gt_index)
            if pred_boxes[pred_index].class_id == gt_boxes[gt_index].class_id:
                _apply_event(summary, by_condition, conditions, "true_positive")
            else:
                _apply_event(summary, by_condition, conditions, "misclassification")
                _apply_event(summary, by_condition, conditions, "false_positive")
                _apply_event(summary, by_condition, conditions, "false_negative")

        for pred_index, _pred_box in enumerate(pred_boxes):
            if pred_index not in matched_pred:
                _apply_event(summary, by_condition, conditions, "false_positive")
        for gt_index, _gt_box in enumerate(gt_boxes):
            if gt_index not in matched_gt:
                _apply_event(summary, by_condition, conditions, "false_negative")

    return DetectionErrorResult(summary=summary, by_condition=by_condition)


__all__ = ["DetectionErrorResult", "ErrorCounter", "analyze_detection_errors"]
