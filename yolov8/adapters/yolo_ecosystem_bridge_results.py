#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Result and adapter objects for external YOLO ecosystem bridges."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class EcosystemTrainResult:
    save_dir: str
    stdout: str
    command: list[str]


@dataclass(slots=True)
class EcosystemValResult:
    metrics: dict[str, float]
    stdout: str
    command: list[str]


@dataclass(slots=True)
class EcosystemPredictResult:
    results: list[Any]
    stdout: str
    command: list[str]


@dataclass(slots=True)
class EcosystemExportResult:
    output_path: str
    stdout: str
    command: list[str]


class _BridgeBoxItem:
    def __init__(self, xyxy: list[float], conf: float, cls_id: int) -> None:
        import torch

        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)
        self.cls = torch.tensor([cls_id], dtype=torch.float32)
        self.id = None


class _BridgeBoxes:
    def __init__(self, detections: list[dict[str, Any]]) -> None:
        self._items = [
            _BridgeBoxItem(
                [float(value) for value in detection.get("bbox", [0.0, 0.0, 0.0, 0.0])],
                float(detection.get("confidence", 0.0) or 0.0),
                int(detection.get("class_id", -1) or -1),
            )
            for detection in detections
        ]
        self.id = None

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> _BridgeBoxItem:
        return self._items[index]

    def set_track_ids(self, track_ids: list[int]) -> None:
        import torch

        if len(track_ids) != len(self._items):
            self.id = None
            return
        self.id = torch.tensor(track_ids, dtype=torch.int32)
        for item, track_id in zip(self._items, track_ids, strict=True):
            item.id = torch.tensor([track_id], dtype=torch.int32)


class _BridgePredictFrameResult:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.path = str(payload.get("image_path", ""))
        self.orig_shape = (int(payload.get("height", 0) or 0), int(payload.get("width", 0) or 0))
        names = payload.get("names") or {}
        self.names = {int(key): str(value) for key, value in dict(names).items()}
        detections = list(payload.get("detections") or [])
        self.boxes = _BridgeBoxes(detections)
        self.speed = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}

    def plot(self):
        import cv2

        image = cv2.imread(self.path)
        if image is None:
            height = max(self.orig_shape[0], 1)
            width = max(self.orig_shape[1], 1)
            import numpy as np

            image = np.zeros((height, width, 3), dtype="uint8")

        track_ids = self.boxes.id.tolist() if self.boxes.id is not None else []
        for index, item in enumerate(self.boxes._items):
            x1, y1, x2, y2 = [int(round(value)) for value in item.xyxy[0].tolist()]
            cls_id = int(item.cls[0].item())
            conf = float(item.conf[0].item())
            label = self.names.get(cls_id, f"class_{cls_id}")
            if index < len(track_ids):
                label = f"{label}#{track_ids[index]}"
            label = f"{label} {conf:.2f}"
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 229, 255), 2)
            cv2.putText(
                image,
                label,
                (x1, max(18, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 229, 255),
                1,
                cv2.LINE_AA,
            )
        return image


__all__ = [
    "EcosystemExportResult",
    "EcosystemPredictResult",
    "EcosystemTrainResult",
    "EcosystemValResult",
    "_BridgePredictFrameResult",
]
