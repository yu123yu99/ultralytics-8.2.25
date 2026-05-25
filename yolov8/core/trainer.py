"""Backward-compatible training facade."""

from yolov8.core.training.yolo_trainer import YOLOTrainer as UnifiedYOLOTrainer


class YOLOTrainer(UnifiedYOLOTrainer):
    """Compatibility shim that keeps the historical import path stable."""

    pass
