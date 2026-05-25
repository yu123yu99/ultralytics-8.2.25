"""YOLOv8 World Model.

This module contains the WorldModel class for YOLOv8 world detection.
Migrated from yolov8.models.tasks to improve code organization.
"""
import torch
import torch.nn as nn
from yolov8.models.yolov8.detect import DetectionModel
from ultralytics.utils import LOGGER
from ultralytics.nn.modules import Conv, DFL


class WorldModel(DetectionModel):
    """YOLOv8 World Model."""

    def __init__(self, cfg="yolov8n-world.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 world model with given config and parameters."""
        self.txt_feats = torch.randn(1, nc or 80, 512)  # placeholder
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def set_classes(self, text):
        """Set classes for the WorldModel."""
        from ultralytics.models.yolo.model import YOLO

        self.txt_feats = YOLO("yolov8n-world.pt").set_classes(text).txt_feats
        self.nc = self.txt_feats.shape[1]
        self.model[-1].nc = self.nc
        self.model[-1].no = self.nc + self.model[-1].reg_max * 4
        self.model[-1].cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(x, self.model[-1].c3, 3),
                Conv(self.model[-1].c3, self.model[-1].c3, 3),
                nn.Conv2d(self.model[-1].c3, self.nc, 1),
            )
            for x in self.model[-1].ch
        )
        self.model[-1].dfl = DFL(self.model[-1].reg_max) if self.model[-1].reg_max > 1 else nn.Identity()
        self.model[-1].bias_init()

    def init_criterion(self):
        """Initialize the loss criterion for the WorldModel."""
        from ultralytics.utils.loss import WorldLoss

        return WorldLoss(self)
