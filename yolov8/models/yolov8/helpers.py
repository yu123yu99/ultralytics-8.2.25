"""YOLOv8 specific helper functions.

This module contains small utility functions specific to YOLOv8 models.
These helpers are extracted from the monolithic yolo.py to improve
maintainability and testability.
"""
import logging
import math
import torch
from typing import Callable, List

from yolov8.models.utils import compute_strides


logger = logging.getLogger(__name__)


def build_yolo_strides(
    ch: int,
    detect_module: torch.nn.Module,
    inplace: bool,
    forward_fn: Callable,
    base_size: int = 256,
) -> torch.Tensor:
    """
    Build stride tensor for YOLOv8 detection modules.

    This is a helper function that computes strides for Detect-like modules
    and initializes their bias values.

    Args:
        ch: Input channels
        detect_module: The Detect module to initialize (e.g., Detect, Segment)
        inplace: Whether to use inplace operations
        forward_fn: Function that performs forward pass and returns feature maps
        base_size: Base size used to compute stride (default 256)

    Returns:
        torch.Tensor: Computed stride tensor

    Note:
        This function also calls `bias_init()` on the detect_module if available.
        If `bias_init()` fails (e.g., in test environments), the error is silently
        ignored to maintain compatibility.
    """
    detect_module.inplace = inplace
    stride = compute_strides(ch, forward_fn, s=base_size)
    detect_module.stride = stride

    # Initialize bias if available
    if hasattr(detect_module, "bias_init"):
        try:
            detect_module.bias_init()
        except Exception as exc:
            logger.debug("Detect bias initialization failed; continuing for compatibility: %s", exc)

    return stride


def init_detect_biases(
    detect_module: torch.nn.Module,
    num_classes: int = 80,
    num_objects: float = 5.0,
    base_image_size: int = 640,
) -> None:
    """
    Initialize biases for YOLOv8 Detect module.

    This function initializes the bias values for the box and class prediction
    heads in a Detect module. The initialization follows the approach described
    in the YOLO paper.

    Args:
        detect_module: The Detect module to initialize (must have cv2 and cv3 attributes)
        num_classes: Number of classes (default 80)
        num_objects: Expected number of objects per image (default 5.0)
        base_image_size: Base image size used for normalization (default 640)

    Note:
        This function modifies the bias values of the Detect module in-place.
        The module must have:
        - `cv2`: ModuleList of box prediction heads
        - `cv3`: ModuleList of class prediction heads
        - `stride`: Tensor of stride values
        - `nc`: Number of classes attribute

    Example:
        >>> detect = Detect(nc=80, ch=[64, 128, 256])
        >>> # ... build strides first ...
        >>> init_detect_biases(detect, num_classes=80)
    """
    for a, b, s in zip(
        detect_module.cv2,
        detect_module.cv3,
        detect_module.stride,
        strict=True,
    ):
        # Initialize box bias to 1.0
        a[-1].bias.data[:] = 1.0

        # Initialize class bias based on number of objects and classes
        # Formula: log(num_objects / num_classes / (base_image_size / stride)^2)
        b[-1].bias.data[:num_classes] = math.log(
            num_objects / num_classes / (base_image_size / s) ** 2
        )


def clip_augmented_predictions(
    y: List[torch.Tensor],
    num_layers: int,
    dim: int = 1,
) -> List[torch.Tensor]:
    """
    Clip YOLO augmented inference tails.

    This function removes the augmented inference tails from the first and last
    detection layers to ensure consistent output shapes.

    Args:
        y: List of prediction tensors from augmented inference
        num_layers: Number of detection layers (e.g., 3 for P3-P5)
        dim: Dimension index to clip along (default 1 for [batch, features, ...],
             use -1 for [batch, ..., features])

    Returns:
        List[torch.Tensor]: Clipped prediction tensors

    Note:
        This function modifies the input tensors in-place.

    Example:
        >>> y = [torch.randn(1, 8400, 85), torch.randn(1, 2100, 85)]
        >>> clipped = clip_augmented_predictions(y, num_layers=3, dim=1)
    """
    g = sum(4**x for x in range(num_layers))  # grid points
    e = 1  # exclude layer count

    # Clip first layer (large scale)
    if dim == -1:
        # Use last dimension (for tasks.py style: [batch, ..., features])
        i = (y[0].shape[-1] // g) * sum(4**x for x in range(e))
        y[0] = y[0][..., :-i]
    else:
        # Use specified dimension (for yolo.py style: [batch, features, ...])
        i = (y[0].shape[dim] // g) * sum(4**x for x in range(e))
        if dim == 1:
            y[0] = y[0][:, :-i]
        else:
            # General case: slice along specified dimension
            slices = [slice(None)] * len(y[0].shape)
            slices[dim] = slice(None, -i)
            y[0] = y[0][tuple(slices)]

    # Clip last layer (small scale)
    if dim == -1:
        i = (y[-1].shape[-1] // g) * sum(4 ** (num_layers - 1 - x) for x in range(e))
        y[-1] = y[-1][..., i:]
    else:
        i = (y[-1].shape[dim] // g) * sum(4 ** (num_layers - 1 - x) for x in range(e))
        if dim == 1:
            y[-1] = y[-1][:, i:]
        else:
            # General case: slice along specified dimension
            slices = [slice(None)] * len(y[-1].shape)
            slices[dim] = slice(i, None)
            y[-1] = y[-1][tuple(slices)]

    return y
