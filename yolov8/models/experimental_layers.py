"""Reusable layers retained for legacy YOLO checkpoint compatibility."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from yolov8.models.modules.conv import Conv


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class Sum(nn.Module):
    """Weighted or unweighted sum of two or more tensors."""

    def __init__(self, n: int, weight: bool = False) -> None:
        super().__init__()
        self.n = _positive_integer(n, "n")
        if self.n < 2:
            raise ValueError("n must be at least 2")
        if not isinstance(weight, bool):
            raise TypeError("weight must be a bool")
        self.weight = weight
        if weight:
            self.w = nn.Parameter(
                -torch.arange(1.0, self.n) / 2,
                requires_grad=True,
            )

    def forward(self, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(inputs, (tuple, list)) or len(inputs) != self.n:
            raise ValueError(f"Expected exactly {self.n} input tensors")
        if not all(isinstance(item, torch.Tensor) for item in inputs):
            raise TypeError("All inputs must be torch tensors")

        output = inputs[0]
        if self.weight:
            weights = torch.sigmoid(self.w) * 2
            for index, tensor in enumerate(inputs[1:]):
                output = output + tensor * weights[index]
        else:
            for tensor in inputs[1:]:
                output = output + tensor
        return output


def _allocate_channels(
    out_channels: int,
    kernels: tuple[int, ...],
    *,
    equal_channels: bool,
) -> list[int]:
    groups = len(kernels)
    if out_channels < groups:
        raise ValueError(
            "out_channels must be at least the number of kernel groups"
        )
    if equal_channels:
        quotient, remainder = divmod(out_channels, groups)
        return [
            quotient + (1 if index < remainder else 0)
            for index in range(groups)
        ]

    inverse_parameters = [1.0 / (kernel * kernel) for kernel in kernels]
    total_weight = sum(inverse_parameters)
    raw = [
        out_channels * weight / total_weight
        for weight in inverse_parameters
    ]
    allocated = [max(1, math.floor(value)) for value in raw]
    while sum(allocated) < out_channels:
        index = max(
            range(groups),
            key=lambda candidate: raw[candidate] - allocated[candidate],
        )
        allocated[index] += 1
    while sum(allocated) > out_channels:
        candidates = [
            index for index, channels in enumerate(allocated) if channels > 1
        ]
        index = min(
            candidates,
            key=lambda candidate: raw[candidate] - allocated[candidate],
        )
        allocated[index] -= 1
    return allocated


class MixConv2d(nn.Module):
    """Mixed-kernel convolution with an optional shape-compatible residual."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: Sequence[int] = (1, 3),
        s: int = 1,
        equal_ch: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = _positive_integer(c1, "c1")
        self.out_channels = _positive_integer(c2, "c2")
        self.stride = _positive_integer(s, "s")
        if isinstance(k, int) and not isinstance(k, bool):
            kernels = (_positive_integer(k, "kernel"),)
        elif (
            isinstance(k, (str, bytes))
            or not isinstance(k, Sequence)
            or not k
        ):
            raise TypeError(
                "k must be an integer or non-empty sequence of kernel sizes"
            )
        else:
            kernels = tuple(
                _positive_integer(kernel, "kernel") for kernel in k
            )
        if any(kernel % 2 == 0 for kernel in kernels):
            raise ValueError("kernel sizes must be odd")
        if not isinstance(equal_ch, bool):
            raise TypeError("equal_ch must be a bool")

        channel_groups = _allocate_channels(
            self.out_channels,
            kernels,
            equal_channels=equal_ch,
        )
        self.m = nn.ModuleList(
            nn.Conv2d(
                self.in_channels,
                channel_groups[index],
                kernel,
                self.stride,
                kernel // 2,
                bias=False,
            )
            for index, kernel in enumerate(kernels)
        )
        self.bn = nn.BatchNorm2d(self.out_channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.add = self.in_channels == self.out_channels and self.stride == 1

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4:
            raise ValueError("MixConv2d expects a 4D tensor")
        mixed = self.act(
            self.bn(torch.cat([module(inputs) for module in self.m], dim=1))
        )
        return inputs + mixed if self.add else mixed


class CrossConv(nn.Module):
    """Cross-convolution downsampling block used by YOLOv7 checkpoints."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        g: int = 1,
        e: float = 1.0,
        shortcut: bool = False,
    ) -> None:
        super().__init__()
        in_channels = _positive_integer(c1, "c1")
        out_channels = _positive_integer(c2, "c2")
        kernel = _positive_integer(k, "k")
        stride = _positive_integer(s, "s")
        groups = _positive_integer(g, "g")
        if isinstance(e, bool) or not isinstance(e, (int, float)) or e <= 0:
            raise ValueError("e must be a positive number")
        if not isinstance(shortcut, bool):
            raise TypeError("shortcut must be a bool")
        hidden_channels = max(1, int(out_channels * float(e)))
        if hidden_channels % groups or out_channels % groups:
            raise ValueError("g must divide hidden and output channels")
        self.cv1 = Conv(
            in_channels,
            hidden_channels,
            (1, kernel),
            (1, stride),
        )
        self.cv2 = Conv(
            hidden_channels,
            out_channels,
            (kernel, 1),
            (stride, 1),
            g=groups,
        )
        self.add = bool(
            shortcut and in_channels == out_channels and stride == 1
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.cv2(self.cv1(inputs))
        return inputs + output if self.add else output


class Ensemble(nn.ModuleList):
    """Concatenate legacy detector predictions along their candidate axis."""

    def forward(
        self,
        inputs: torch.Tensor,
        augment: bool = False,
        profile: bool = False,
        visualize: bool = False,
    ) -> tuple[torch.Tensor, None]:
        del profile, visualize
        if not self:
            raise RuntimeError("Cannot run an empty model ensemble")
        predictions: list[torch.Tensor] = []
        for module in self:
            result = module(inputs, augment)
            prediction = result[0] if isinstance(result, (tuple, list)) else result
            if not isinstance(prediction, torch.Tensor):
                raise TypeError("Ensemble members must return tensor predictions")
            if prediction.ndim < 2:
                raise ValueError(
                    "Ensemble predictions need a candidate dimension"
                )
            predictions.append(prediction)
        try:
            return torch.cat(predictions, dim=1), None
        except RuntimeError as exc:
            raise ValueError(
                "Ensemble prediction shapes are incompatible"
            ) from exc


__all__ = ["CrossConv", "Ensemble", "MixConv2d", "Sum"]
