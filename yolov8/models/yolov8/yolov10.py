"""YOLOv10 Detection Model.

This module contains the YOLOv10DetectionModel class for YOLOv10 detection.
Migrated from yolov8.models.tasks to improve code organization.
"""
from yolov8.models.yolov8.detect import DetectionModel


class YOLOv10DetectionModel(DetectionModel):
    """YOLOv10 Detection Model."""

    def init_criterion(self):
        """Initialize the loss criterion for the YOLOv10DetectionModel."""
        from ultralytics.utils.loss import v10DetectLoss

        return v10DetectLoss(self)
