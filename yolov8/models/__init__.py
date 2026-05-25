"""YOLOv8 models package.

This package contains model definitions for YOLOv8 and related architectures.
Models are organized by version in subpackages (yolov5, yolov8, yolov9, etc.).

Main entry points:
- `yolov8.models.tasks` - Legacy unified models interface (backward compatibility)
- `yolov8.models.yolov8` - YOLOv8 specific models (new modular structure)
"""

# Re-export from tasks.py for backward compatibility
from yolov8.models.tasks import (
    BaseModel,
    DetectionModel,
    SegmentationModel,
    PoseModel,
    ClassificationModel,
    OBBModel,
    RTDETRDetectionModel,
    WorldModel,
    YOLOv10DetectionModel,
    parse_model,
    yaml_model_load,
    guess_model_scale,
    guess_model_task,
    attempt_load_weights,
    attempt_load_one_weight,
    Ensemble,
)


# Re-export from yolov8 subpackage (new modular structure)
from yolov8.models.yolov8 import (
    BaseModel as YOLOv8BaseModel,
    DetectionModel as YOLOv8DetectionModel,
    SegmentationModel as YOLOv8SegmentationModel,
    PoseModel as YOLOv8PoseModel,
    ClassificationModel as YOLOv8ClassificationModel,
    OBBModel as YOLOv8OBBModel,
    RTDETRDetectionModel as YOLOv8RTDETRDetectionModel,
    WorldModel as YOLOv8WorldModel,
    YOLOv10DetectionModel as YOLOv8YOLOv10DetectionModel,
)

# Re-export utilities
from yolov8.models.utils import (
    compute_strides,
    make_grid,
    convert_detections,
    descale_predictions,
    clip_augmented_predictions,
)

# Re-export helpers
from yolov8.models.yolov8.helpers import (
    build_yolo_strides,
    init_detect_biases,
)

__all__ = [
    # Legacy exports (from tasks.py)
    "BaseModel",
    "DetectionModel",
    "SegmentationModel",
    "PoseModel",
    "ClassificationModel",
    "OBBModel",
    "RTDETRDetectionModel",
    "WorldModel",
    "YOLOv10DetectionModel",
    "parse_model",
    "yaml_model_load",
    "guess_model_scale",
    "guess_model_task",
    "attempt_load_weights",
    "attempt_load_one_weight",
    "Ensemble",
    # New modular exports (from yolov8 subpackage)
    "YOLOv8BaseModel",
    "YOLOv8DetectionModel",
    "YOLOv8SegmentationModel",
    "YOLOv8PoseModel",
    "YOLOv8ClassificationModel",
    "YOLOv8OBBModel",
    "YOLOv8RTDETRDetectionModel",
    "YOLOv8WorldModel",
    "YOLOv8YOLOv10DetectionModel",
    # Utilities
    "compute_strides",
    "make_grid",
    "convert_detections",
    "descale_predictions",
    "clip_augmented_predictions",
    # Helpers
    "build_yolo_strides",
    "init_detect_biases",
]
