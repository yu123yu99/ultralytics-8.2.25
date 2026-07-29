#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data/result objects for legacy YOLO runtime bridges."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _normalize_legacy_task(task_type: str | None) -> str:
    normalized = str(task_type or "").strip().lower().replace("-", "_")
    return normalized if normalized in {"detect", "classify", "segment"} else "detect"


@dataclass(slots=True)
class LegacyRuntimeInfo:
    family: str
    display_name: str
    root_dir: str = ""
    train_script: str = ""
    val_script: str = ""
    available: bool = False
    missing_reason: str = ""
    discovery_notes: list[str] = field(default_factory=list)

    @property
    def can_train(self) -> bool:
        return self.available and bool(self.train_script)

    @property
    def can_val(self) -> bool:
        return self.available and bool(self.val_script)

    def describe(self) -> str:
        if self.available:
            return f"{self.display_name} runtime：{self.root_dir}"
        return self.missing_reason or f"未找到 {self.display_name} runtime"

@dataclass(slots=True)
class LegacyTrainResult:
    save_dir: str
    stdout: str
    command: list[str]

@dataclass(slots=True)
class LegacyValResult:
    metrics: dict[str, float]
    stdout: str
    command: list[str]

@dataclass(slots=True)
class LegacyRuntimeInstallResult:
    family: str
    display_name: str
    success: bool
    root_dir: str
    repo_url: str
    message: str
    command_log: list[str] = field(default_factory=list)
    runtime_ready: bool = False

@dataclass(slots=True)
class LegacyRuntimeConditionSnapshot:
    family: str
    display_name: str
    runtime_root: str
    runtime_available: bool
    detect_export_enabled: bool
    detect_export_reason: str
    classify_enabled: bool
    classify_reason: str
    segment_enabled: bool
    segment_reason: str

    @property
    def summary_reason(self) -> str:
        if not self.runtime_available:
            return self.detect_export_reason or self.classify_reason or self.segment_reason
        reasons: list[str] = []
        if not self.classify_enabled and self.classify_reason:
            reasons.append(self.classify_reason)
        if not self.segment_enabled and self.segment_reason:
            reasons.append(self.segment_reason)
        if not self.detect_export_enabled and self.detect_export_reason:
            reasons.append(self.detect_export_reason)
        if reasons:
            return "；".join(reasons)
        return "当前机器已满足主要 legacy runtime 条件。"

@dataclass(slots=True)
class LegacyPredictResult:
    results: list[Any]
    stdout: str
    command: list[str]

class _LegacyBridgeBoxItem:
    def __init__(self, xyxy: list[float], conf: float, cls_id: int) -> None:
        import torch

        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)
        self.cls = torch.tensor([cls_id], dtype=torch.float32)
        self.id = None

class _LegacyBridgeBoxes:
    def __init__(self, detections: list[dict[str, Any]]) -> None:
        def _class_id_from_detection(detection: dict[str, Any]) -> int:
            raw_value = detection.get("class_id", -1)
            try:
                return int(-1 if raw_value is None else raw_value)
            except (TypeError, ValueError):
                return -1

        self._items = [
            _LegacyBridgeBoxItem(
                [float(value) for value in detection.get("bbox", [0.0, 0.0, 0.0, 0.0])],
                float(detection.get("confidence", 0.0) or 0.0),
                _class_id_from_detection(detection),
            )
            for detection in detections
        ]
        self.id = None

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> _LegacyBridgeBoxItem:
        return self._items[index]

    def set_track_ids(self, track_ids: list[int]) -> None:
        import torch

        if len(track_ids) != len(self._items):
            self.id = None
            return
        self.id = torch.tensor(track_ids, dtype=torch.int32)
        for item, track_id in zip(self._items, track_ids, strict=True):
            item.id = torch.tensor([track_id], dtype=torch.int32)

class _LegacyBridgeProbs:
    def __init__(self, top5: list[dict[str, Any]]) -> None:
        import torch

        ordered = list(top5 or [])
        self.top5 = []
        for item in ordered:
            raw_value = item.get("class_id", -1)
            try:
                self.top5.append(int(-1 if raw_value is None else raw_value))
            except (TypeError, ValueError):
                self.top5.append(-1)
        self.top1 = self.top5[0] if self.top5 else -1
        confidences = [float(item.get("confidence", 0.0) or 0.0) for item in ordered]
        self.data = torch.tensor(confidences, dtype=torch.float32)
        self.top1conf = self.data[0] if len(confidences) else torch.tensor(0.0, dtype=torch.float32)
        self.top5conf = self.data

class _LegacyPredictFrameResult:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.path = str(payload.get("image_path", ""))
        self.orig_shape = (int(payload.get("height", 0) or 0), int(payload.get("width", 0) or 0))
        names = payload.get("names") or {}
        self.names = {int(key): str(value) for key, value in dict(names).items()}
        self.task_type = _normalize_legacy_task(payload.get("task_type"))
        self.speed = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
        self.top5 = list(payload.get("top5") or [])
        if self.task_type == "classify":
            self.boxes = _LegacyBridgeBoxes([])
            self.probs = _LegacyBridgeProbs(self.top5)
        else:
            self.boxes = _LegacyBridgeBoxes(list(payload.get("detections") or []))
            self.probs = None

    def plot(self):
        import cv2
        import numpy as np

        image = cv2.imread(self.path)
        if image is None:
            height = max(self.orig_shape[0], 1)
            width = max(self.orig_shape[1], 1)
            image = np.zeros((height, width, 3), dtype="uint8")

        if self.task_type == "classify":
            top5 = list(self.top5 or [])
            for index, item in enumerate(top5[:5]):
                class_name = str(item.get("class_name", f"class_{item.get('class_id', -1)}"))
                confidence = float(item.get("confidence", 0.0) or 0.0)
                text = f"{class_name}: {confidence:.2f}"
                cv2.putText(
                    image,
                    text,
                    (16, 28 + index * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            return image

        for box in self.boxes:
            xyxy = [int(value) for value in box.xyxy[0].tolist()]
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = self.names.get(cls_id, f"class_{cls_id}")
            cv2.rectangle(image, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
            cv2.putText(
                image,
                f"{label} {conf:.2f}",
                (xyxy[0], max(18, xyxy[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        return image

@dataclass(slots=True)
class LegacyExportResult:
    path: str
    stdout: str
    command: list[str]
