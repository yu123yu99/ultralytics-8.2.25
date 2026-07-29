"""YOLOv8 pose model.

This module contains the PoseModel class for YOLOv8 pose estimation.
Migrated from yolov8.models.tasks to improve code organization.
"""

from yolov8.models.yolov8.detect import DetectionModel
from yolov8.models.yolov8.model_config import load_model_config
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8PoseLoss


class PoseModel(DetectionModel):
    """YOLOv8 pose model."""

    def __init__(
        self,
        cfg="yolov8n-pose.yaml",
        ch=3,
        nc=None,
        data_kpt_shape=(None, None),
        verbose=True,
    ):
        """Initialize YOLOv8 Pose model."""
        cfg = load_model_config(cfg)
        if any(data_kpt_shape) and list(data_kpt_shape) != list(cfg["kpt_shape"]):
            LOGGER.info(
                f"Overriding model.yaml kpt_shape={cfg['kpt_shape']} with kpt_shape={data_kpt_shape}"
            )
            cfg["kpt_shape"] = data_kpt_shape
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the PoseModel."""
        return v8PoseLoss(self)
