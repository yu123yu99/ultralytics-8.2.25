"""Teacher-model audit for YOLO detection labels."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import cv2

from yolov8.data.label_cleaner_config import (
    LabelCleanerSettings,
    load_label_cleaner_settings,
)
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)
DetectionBox = tuple[int, float, float, float, float]


class LabelCleaner:
    """Compare teacher detections with existing YOLO ground-truth boxes."""

    def __init__(
        self,
        teacher_model_path: str | None = None,
        device: str | None = None,
        *,
        model: Any = None,
        config: Any = None,
        settings: LabelCleanerSettings | None = None,
    ) -> None:
        self.settings = settings or load_label_cleaner_settings(config)
        resolved_device = self.settings.device if device is None else device
        if not isinstance(resolved_device, str) or not resolved_device.strip():
            raise ValueError("device must be a non-empty string")

        if model is not None:
            if not callable(model):
                raise TypeError("model must be callable")
            self.model = model
            return
        if not isinstance(teacher_model_path, str) or not teacher_model_path.strip():
            raise ValueError(
                "teacher_model_path is required when model is not provided"
            )
        from yolov8.utils.model_manager import model_manager

        logger.info(
            "[LabelCleaner] loading teacher model from pool: %s",
            teacher_model_path,
        )
        self.model = model_manager.get_model(
            teacher_model_path.strip(),
            device=resolved_device.strip(),
        )
        if not callable(self.model):
            raise TypeError("loaded teacher model must be callable")

    @staticmethod
    def _validate_threshold(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1")
        number = float(value)
        if not 0 <= number <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
        return number

    def _read_yolo_labels(
        self,
        txt_path: str | Path,
        img_w: int,
        img_h: int,
    ) -> list[DetectionBox]:
        gt_boxes: list[DetectionBox] = []
        path = Path(txt_path)
        if not path.is_file():
            return gt_boxes
        with path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    class_id = int(parts[0])
                    cx, cy, width, height = map(float, parts[1:5])
                except ValueError as exc:
                    logger.debug(
                        "Invalid YOLO label skipped at %s:%s: %s",
                        path,
                        line_no,
                        exc,
                    )
                    continue
                if (
                    class_id < 0
                    or not 0 <= cx <= 1
                    or not 0 <= cy <= 1
                    or not 0 < width <= 1
                    or not 0 < height <= 1
                ):
                    logger.debug(
                        "Out-of-range YOLO label skipped at %s:%s",
                        path,
                        line_no,
                    )
                    continue
                x1 = max(0.0, (cx - width / 2) * img_w)
                y1 = max(0.0, (cy - height / 2) * img_h)
                x2 = min(float(img_w), (cx + width / 2) * img_w)
                y2 = min(float(img_h), (cy + height / 2) * img_h)
                gt_boxes.append((class_id, x1, y1, x2, y2))
        return gt_boxes

    @staticmethod
    def _calculate_iou(box_a: DetectionBox, box_b: DetectionBox) -> float:
        intersection_width = max(
            0.0,
            min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]),
        )
        intersection_height = max(
            0.0,
            min(box_a[4], box_b[4]) - max(box_a[2], box_b[2]),
        )
        intersection = intersection_width * intersection_height
        area_a = max(0.0, box_a[3] - box_a[1]) * max(
            0.0,
            box_a[4] - box_a[2],
        )
        area_b = max(0.0, box_b[3] - box_b[1]) * max(
            0.0,
            box_b[4] - box_b[2],
        )
        denominator = area_a + area_b - intersection
        return intersection / denominator if denominator > 0 else 0.0

    @staticmethod
    def _label_path(
        image_path: Path,
        image_root: Path,
        label_root: Path,
    ) -> Path:
        relative_label = label_root / image_path.relative_to(image_root).with_suffix(
            ".txt"
        )
        if relative_label.is_file():
            return relative_label
        return label_root / f"{image_path.stem}.txt"

    @staticmethod
    def _prediction_boxes(results: Any, confidence: float) -> list[DetectionBox]:
        if not results:
            return []
        predictions: list[DetectionBox] = []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return predictions
        for box in boxes:
            score = float(box.conf.item())
            if score < confidence:
                continue
            coordinates = box.xyxy[0].cpu().numpy()
            if len(coordinates) != 4:
                continue
            predictions.append(
                (
                    int(box.cls.item()),
                    float(coordinates[0]),
                    float(coordinates[1]),
                    float(coordinates[2]),
                    float(coordinates[3]),
                )
            )
        return predictions

    def audit_dataset(
        self,
        img_dir: str | Path,
        label_dir: str | Path,
        conf_thres: float | None = None,
        iou_shift_thres: float | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        image_root = Path(img_dir).expanduser().resolve()
        label_root = Path(label_dir).expanduser().resolve()
        if not image_root.is_dir():
            raise FileNotFoundError(f"image directory does not exist: {image_root}")
        if not label_root.is_dir():
            raise FileNotFoundError(f"label directory does not exist: {label_root}")
        if should_stop is not None and not callable(should_stop):
            raise TypeError("should_stop must be callable")

        confidence = self._validate_threshold(
            self.settings.confidence_threshold
            if conf_thres is None
            else conf_thres,
            "conf_thres",
        )
        shift_threshold = self._validate_threshold(
            self.settings.iou_shift_threshold
            if iou_shift_thres is None
            else iou_shift_thres,
            "iou_shift_thres",
        )
        images = iter_image_files(image_root, recursive=True)
        report: dict[str, Any] = {
            "missing_labels": 0,
            "bounding_shift": 0,
            "class_confusion": 0,
            "findings_by_file": {},
            "errors_by_file": {},
            "total_images": len(images),
            "processed_images": 0,
            "skipped_images": 0,
            "cancelled": False,
        }

        for image_path in images:
            if should_stop is not None and should_stop():
                report["cancelled"] = True
                break
            image = cv2.imread(str(image_path))
            if image is None:
                report["skipped_images"] += 1
                report["errors_by_file"][str(image_path)] = "image read failed"
                continue
            try:
                image_height, image_width = image.shape[:2]
                labels = self._read_yolo_labels(
                    self._label_path(image_path, image_root, label_root),
                    image_width,
                    image_height,
                )
                results = self.model(
                    image,
                    stream=False,
                    verbose=False,
                    conf=confidence,
                )
                predictions = self._prediction_boxes(results, confidence)
            except Exception as exc:
                report["skipped_images"] += 1
                report["errors_by_file"][str(image_path)] = str(exc)
                logger.warning("Label audit failed for %s: %s", image_path, exc)
                continue

            report["processed_images"] += 1
            unmatched_labels = set(range(len(labels)))
            file_issues: list[dict[str, Any]] = []
            for prediction in predictions:
                best_index = -1
                best_iou = 0.0
                for label_index in unmatched_labels:
                    overlap = self._calculate_iou(
                        prediction,
                        labels[label_index],
                    )
                    if overlap > best_iou:
                        best_iou = overlap
                        best_index = label_index

                box = [float(value) for value in prediction[1:]]
                if (
                    best_index < 0
                    or best_iou < self.settings.missing_iou_threshold
                ):
                    file_issues.append(
                        {
                            "type": "missing",
                            "desc": f"possible missing class {prediction[0]}",
                            "box": box,
                        }
                    )
                    report["missing_labels"] += 1
                    continue

                unmatched_labels.remove(best_index)
                matched_label = labels[best_index]
                if (
                    prediction[0] != matched_label[0]
                    and best_iou >= self.settings.class_match_iou_threshold
                ):
                    file_issues.append(
                        {
                            "type": "class_conf",
                            "desc": (
                                f"class mismatch: label={matched_label[0]}, "
                                f"teacher={prediction[0]}"
                            ),
                            "box": box,
                        }
                    )
                    report["class_confusion"] += 1
                elif best_iou < shift_threshold:
                    file_issues.append(
                        {
                            "type": "shift",
                            "desc": f"bounding shift IoU={best_iou:.2f}",
                            "box": box,
                        }
                    )
                    report["bounding_shift"] += 1

            if file_issues:
                report["findings_by_file"][str(image_path)] = file_issues

        logger.info(
            "[LabelCleaner] completed: processed=%s skipped=%s findings=%s",
            report["processed_images"],
            report["skipped_images"],
            len(report["findings_by_file"]),
        )
        return report


__all__ = ["LabelCleaner"]
