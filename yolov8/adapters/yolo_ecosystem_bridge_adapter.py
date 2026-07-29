#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adapter object for external YOLO ecosystem prediction bridges."""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Callable
from uuid import uuid4

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo


BridgeRunnerProvider = Callable[[], Callable[..., Any]]


class EcosystemPredictAdapterBase:
    def __init__(
        self,
        runtime: EcosystemRuntimeInfo,
        weights: str | Path,
        *,
        predict_runner: BridgeRunnerProvider,
        export_runner: BridgeRunnerProvider,
    ) -> None:
        self.runtime = runtime
        self.weights = str(weights)
        self._predict_runner = predict_runner
        self._export_runner = export_runner
        self._next_track_id = 1
        self._track_state: dict[int, tuple[float, float]] = {}

    def _coerce_source_to_predictable_input(self, source: Any) -> Any:
        if isinstance(source, (str, Path, list, tuple, set)):
            return source
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Video frame conversion requires OpenCV and NumPy") from exc
        if isinstance(source, np.ndarray):
            temp_dir = Path(tempfile.gettempdir()) / "yolov8_ecosystem_track_frames"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_path = temp_dir / f"{uuid4().hex}.jpg"
            if not cv2.imwrite(str(temp_path), source):
                raise OSError(f"Failed to write temporary prediction frame: {temp_path}")
            return str(temp_path)
        raise RuntimeError("外部生态统一跟踪桥当前仅支持图片、图片列表或视频帧矩阵输入。")

    def _assign_track_ids(self, result: Any, *, persist: bool) -> None:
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

        result = self._predict_runner()(
            self.runtime,
            weights=self.weights,
            source=self._coerce_source_to_predictable_input(source),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            save=save,
            on_line=_forward if verbose else None,
        )
        return result.results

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

        result = self._export_runner()(
            self.runtime,
            weights=self.weights,
            export_format=format,
            imgsz=imgsz,
            half=half,
            device=device,
            run_name=str(_.get("run_name") or ""),
            project_dir=str(_.get("project_dir") or ""),
            on_line=_forward if verbose else None,
        )
        return result.output_path


__all__ = ["EcosystemPredictAdapterBase"]
