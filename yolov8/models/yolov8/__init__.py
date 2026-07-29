"""YOLOv8 specific models package.

This package re-exports selected classes from `yolov8.models.tasks` (the actual
model classes) and from submodules (migrated classes) so that we can incrementally
migrate symbols into this package while preserving backward compatibility.
"""
# Import from submodules (migrated classes) first
from yolov8.models.yolov8.base import BaseModel
from yolov8.models.yolov8.detect import DetectionModel
from yolov8.models.yolov8.segment import SegmentationModel
from yolov8.models.yolov8.pose import PoseModel
from yolov8.models.yolov8.classify import ClassificationModel
from yolov8.models.yolov8.obb import OBBModel
from yolov8.models.yolov8.rtdetr import RTDETRDetectionModel
from yolov8.models.yolov8.world import WorldModel
from yolov8.models.yolov8.yolov10 import YOLOv10DetectionModel

# Import modules and helpers
from .modules import (
    Detect,
    Segment,
    DFL,
    Proto,
)

from .helpers import build_yolo_strides, init_detect_biases, clip_augmented_predictions

__all__ = [
    # Model classes
    "DetectionModel",
    "SegmentationModel",
    "PoseModel",
    "ClassificationModel",
    "BaseModel",
    "OBBModel",
    "RTDETRDetectionModel",
    "WorldModel",
    "YOLOv10DetectionModel",
    # Modules
    "Detect",
    "Segment",
    "DFL",
    "Proto",
    # Helpers
    "build_yolo_strides",
    "init_detect_biases",
    "clip_augmented_predictions",
]
