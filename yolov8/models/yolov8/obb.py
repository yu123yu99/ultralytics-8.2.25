"""YOLOv8 Oriented Bounding Box (OBB) model.

This module contains the OBBModel class for YOLOv8 oriented bounding box detection.
Migrated from yolov8.models.tasks to improve code organization.
"""
from yolov8.models.yolov8.detect import DetectionModel
from ultralytics.utils.loss import v8OBBLoss


class OBBModel(DetectionModel):
    """YOLOv8 Oriented Bounding Box (OBB) model."""

    def __init__(self, cfg="yolov8n-obb.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 OBB model with given config and parameters."""
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the model."""
        return v8OBBLoss(self)
