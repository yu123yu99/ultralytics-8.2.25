#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ultralytics-style adapter for legacy YOLO runtimes."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeInfo


def _facade():
    return sys.modules["yolov8.utils.yolo_legacy_runtime"]


class LegacyPredictAdapter:
    def __init__(self, runtime: LegacyRuntimeInfo, weights: str | Path):
        self.runtime = runtime
        self.weights = str(weights)
        self._next_track_id = 1
        self._track_state: dict[int, tuple[float, float]] = {}

    def _coerce_source(self, source: Any) -> Any:
        if isinstance(source, (str, Path, list, tuple, set)):
            return source
        try:
            import cv2
            import numpy as np
            import tempfile
            from uuid import uuid4

            if isinstance(source, np.ndarray):
                temp_dir = Path(tempfile.gettempdir()) / "yolov8_legacy_predict_frames"
                temp_dir.mkdir(parents=True, exist_ok=True)
                temp_path = temp_dir / f"{uuid4().hex}.jpg"
                cv2.imwrite(str(temp_path), source)
                return str(temp_path)
        except Exception:
            pass
        return source

    def predict(
        self,
        source: Any,
        *,
        save: bool = False,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        imgsz: int = 640,
        verbose: bool = False,
        **_: Any,
    ) -> list[Any]:
        def _forward(line: str) -> None:
            if verbose:
                print(line)

        result = _facade().run_legacy_prediction(
            self.runtime,
            weights=self.weights,
            source=self._coerce_source(source),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            save=save,
            on_line=_forward if verbose else None,
        )
        return result.results

    def _assign_track_ids(self, result: Any, *, persist: bool) -> None:
        if getattr(result, "task_type", "") == "classify":
            return
        if not persist:
            self._track_state = {}
            self._next_track_id = 1
        current_state: dict[int, tuple[float, float]] = {}
        remaining = dict(self._track_state)
        assigned: list[int] = []
        diagonal_limit = max(result.orig_shape[0], result.orig_shape[1], 1) * 0.15
        distance_limit = diagonal_limit * diagonal_limit
        for item in result.boxes._items:
            x1, y1, x2, y2 = [float(value) for value in item.xyxy[0].tolist()]
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            best_id = None
            best_distance = None
            for track_id, prev_center in remaining.items():
                distance = (center[0] - prev_center[0]) ** 2 + (center[1] - prev_center[1]) ** 2
                if distance > distance_limit:
                    continue
                if best_distance is None or distance < best_distance:
                    best_id = track_id
                    best_distance = distance
            if best_id is None:
                best_id = self._next_track_id
                self._next_track_id += 1
            else:
                remaining.pop(best_id, None)
            assigned.append(best_id)
            current_state[best_id] = center
        result.boxes.set_track_ids(assigned)
        self._track_state = current_state

    def track(
        self,
        source: Any,
        *,
        save: bool = False,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        imgsz: int = 640,
        persist: bool = True,
        verbose: bool = False,
        **_: Any,
    ) -> list[Any]:
        results = self.predict(
            source,
            save=save,
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            verbose=verbose,
        )
        for result in results:
            self._assign_track_ids(result, persist=persist)
        return results

    def export(
        self,
        *,
        format: str = "onnx",
        imgsz: int = 640,
        half: bool = False,
        device: str = "cpu",
        verbose: bool = False,
        **_: Any,
    ) -> str:
        def _forward(line: str) -> None:
            if verbose:
                print(line)

        result = _facade().run_legacy_export(
            self.runtime,
            weights=self.weights,
            imgsz=imgsz,
            export_format=format,
            device=device,
            half=half,
            on_line=_forward if verbose else None,
        )
        return result.path


def create_legacy_predict_adapter(runtime: LegacyRuntimeInfo, weights: str | Path) -> LegacyPredictAdapter:
    return LegacyPredictAdapter(runtime, weights)
