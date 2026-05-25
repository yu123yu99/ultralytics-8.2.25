"""Model helper utilities for yolov8 models."""
from typing import Callable
import torch
import math


def compute_strides(ch: int, forward_fn: Callable, s: int = 256) -> torch.Tensor:
    """
    Compute stride tensor used by Detect-like heads.

    Args:
        ch: input channels
        forward_fn: function that accepts a tensor and returns model feature maps
        s: base size used to compute stride (default 256)

    Returns:
        torch.Tensor: computed stride tensor
    """
    with torch.no_grad():
        out = forward_fn(torch.zeros(1, ch, s, s))
        # out may be a single tensor or tuple/list of tensors; use shapes
        if isinstance(out, tuple) or isinstance(out, list):
            tensors = out
        else:
            tensors = [out]
        strides = torch.tensor([s / x.shape[-2] for x in tensors])
    return strides


def make_grid(nx: int = 20, ny: int = 20) -> torch.Tensor:
    """
    Create a coordinate grid for detection layers.

    Args:
        nx: number of grid points in x direction (default 20)
        ny: number of grid points in y direction (default 20)

    Returns:
        torch.Tensor: grid tensor of shape (1, 1, ny, nx, 2) with float dtype
    """
    yv, xv = torch.meshgrid([torch.arange(ny), torch.arange(nx)], indexing="ij")
    return torch.stack((xv, yv), 2).view((1, 1, ny, nx, 2)).float()


def convert_detections(z: list) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert detection outputs to (box, score) format for NMS.

    This function concatenates detection outputs from multiple scales, extracts
    bounding boxes and scores, and applies a conversion matrix to transform
    box coordinates.

    Args:
        z: List of detection tensors from multiple scales, each of shape
           (batch_size, num_anchors * num_outputs, height, width)

    Returns:
        tuple: (box, score) where
            - box: tensor of shape (batch_size, num_detections, 4) with
                   transformed box coordinates
            - score: tensor of shape (batch_size, num_detections, num_classes)
                     with confidence-weighted class scores
    """
    z = torch.cat(z, 1)
    box = z[:, :, :4]
    conf = z[:, :, 4:5]
    score = z[:, :, 5:]
    score *= conf
    convert_matrix = torch.tensor(
        [[1, 0, 1, 0], [0, 1, 0, 1], [-0.5, 0, 0.5, 0], [0, -0.5, 0, 0.5]],
        dtype=torch.float32,
        device=z.device,
    )
    box @= convert_matrix
    return (box, score)


def descale_predictions(
    p: torch.Tensor, flips: int | None, scale: float, img_size: tuple[int, int], inplace: bool = True
) -> torch.Tensor:
    """
    De-scale predictions following augmented inference (inverse operation).

    Args:
        p: Prediction tensor of shape (batch_size, num_detections, num_outputs)
        flips: Flip type (2 for up-down, 3 for left-right, None for no flip)
        scale: Scale factor applied during augmentation
        img_size: (height, width) of the original image
        inplace: Whether to modify predictions in-place

    Returns:
        torch.Tensor: De-scaled and de-flipped predictions
    """
    if inplace:
        p[..., :4] /= scale  # de-scale
        if flips == 2:
            p[..., 1] = img_size[0] - p[..., 1]  # de-flip ud
        elif flips == 3:
            p[..., 0] = img_size[1] - p[..., 0]  # de-flip lr
    else:
        x, y, wh = p[..., 0:1] / scale, p[..., 1:2] / scale, p[..., 2:4] / scale  # de-scale
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        p = torch.cat((x, y, wh, p[..., 4:]), -1)
    return p


def clip_augmented_predictions(y: list[torch.Tensor], num_layers: int) -> list[torch.Tensor]:
    """
    Clip augmented inference tails from predictions.

    Args:
        y: List of prediction tensors from augmented inference
        num_layers: Number of detection layers (e.g., 3 for P3-P5)

    Returns:
        list[torch.Tensor]: Clipped predictions
    """
    g = sum(4**x for x in range(num_layers))  # grid points
    e = 1  # exclude layer count
    i = (y[0].shape[1] // g) * sum(4**x for x in range(e))  # indices
    y[0] = y[0][:, :-i]  # large
    i = (y[-1].shape[1] // g) * sum(4 ** (num_layers - 1 - x) for x in range(e))  # indices
    y[-1] = y[-1][:, i:]  # small
    return y

