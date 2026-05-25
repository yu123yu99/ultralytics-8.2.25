"""YOLOv8 classification model.

This module contains the ClassificationModel class for YOLOv8 image classification.
Migrated from yolov8.models.tasks to improve code organization.
"""
import torch
import torch.nn as nn
from yolov8.models.yolov8.base import BaseModel
from yolov8.utils.compatibility_shim import yaml_load as yaml_model_load
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8ClassificationLoss
from ultralytics.nn.modules import Classify
from copy import deepcopy

# Import parse_model from tasks.py using lazy import to avoid circular dependency
def _get_parse_model():
    """Lazy import parse_model to avoid circular dependency."""
    from yolov8.models.tasks import parse_model
    return parse_model


class ClassificationModel(BaseModel):
    """YOLOv8 classification model."""

    def __init__(self, cfg="yolov8n-cls.yaml", ch=3, nc=None, verbose=True):
        """Init ClassificationModel with YAML, channels, number of classes, verbose flag."""
        super().__init__()
        self._from_yaml(cfg, ch, nc, verbose)

    def _from_yaml(self, cfg, ch, nc, verbose):
        """Create YOLOv8 classification model from YAML file."""
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        parse_model = _get_parse_model()
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict
        self.stride = torch.Tensor([32])  # no stride constraints
        self.batch = None  # no batch size constraints

        # Init weights, biases
        from ultralytics.utils.torch_utils import initialize_weights
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    def init_criterion(self):
        """Initialize the loss criterion for the ClassificationModel."""
        return v8ClassificationLoss(self)
