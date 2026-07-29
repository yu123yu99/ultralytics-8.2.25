"""YOLOv8 detection model.

This module contains the DetectionModel class for YOLOv8 object detection.
Migrated from yolov8.models.tasks to improve code organization.
"""

import torch
from copy import deepcopy

from ultralytics.nn.modules import Detect, Segment, Pose, OBB
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import initialize_weights, scale_img

from yolov8.models.yolov8.model_config import load_model_config

try:
    from yolocode.yolov10.nn.modules import v10Detect
except ImportError:
    v10Detect = None

# Import BaseModel from base.py (migrated to break circular dependency)
from yolov8.models.yolov8.base import BaseModel


# Import parse_model from tasks.py using lazy import to avoid circular dependency
def _get_parse_model():
    """Lazy import parse_model to avoid circular dependency."""
    from yolov8.models.tasks import parse_model

    return parse_model


class DetectionModel(BaseModel):
    """YOLOv8 detection model."""

    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):
        """Initialize the YOLOv8 detection model with the given config and parameters."""
        super().__init__()
        self.yaml = load_model_config(cfg)

        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        parse_model = _get_parse_model()
        self.model, self.save = parse_model(
            deepcopy(self.yaml), ch=ch, verbose=verbose
        )  # model, savelist
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict
        self.inplace = self.yaml.get("inplace", True)

        # Build strides
        m = self.model[-1]  # Detect()
        if isinstance(
            m, Detect
        ):  # includes all Detect subclasses like Segment, Pose, OBB, WorldDetect
            s = 256  # 2x min stride
            m.inplace = self.inplace

            def forward(x):
                output = self.forward(x)
                if isinstance(output, dict):
                    if v10Detect and isinstance(m, v10Detect):
                        output = output["one2many"]
                    if isinstance(output, dict):
                        output = output["feats"]
                if isinstance(m, (Segment, Pose, OBB)) and isinstance(output, tuple):
                    output = output[0]
                return output

            was_training = self.model.training
            self.model.eval()
            m.training = True
            try:
                stride_features = forward(torch.zeros(1, ch, s, s))
                m.stride = torch.tensor(
                    [s / feature.shape[-2] for feature in stride_features]
                )
            finally:
                self.model.train(was_training)
            self.stride = m.stride
            m.bias_init()  # only run once
        else:
            self.stride = torch.Tensor([32])  # default stride for i.e. RTDETR

        # Init weights, biases
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference and train outputs."""
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f, strict=True):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = super().predict(xi)[0]  # forward
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, -1), None  # augmented inference, train

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        """De-scale predictions following augmented inference (inverse operation)."""
        p[:, :4] /= scale  # de-scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        """Clip YOLO augmented inference tails."""
        from yolov8.models.yolov8.helpers import clip_augmented_predictions

        nl = self.model[-1].nl  # number of detection layers (P3-P5)
        return clip_augmented_predictions(y, nl, dim=-1)

    def init_criterion(self):
        """Initialize the loss criterion for the DetectionModel."""
        return v8DetectionLoss(self)
