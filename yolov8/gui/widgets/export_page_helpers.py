#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ExportPage 的线程辅助逻辑。"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from yolov8.adapters.yolo_ecosystem_bridge import (
    create_ecosystem_predict_adapter,
    ecosystem_export_bridge_ready,
)
from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.openvino_availability import (
    build_openvino_unavailable_hint,
    is_openvino_available,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_family_adapter import (
    build_model_profile,
    is_external_yolo_family,
    load_yolo_family_model,
)

logger = logging.getLogger(__name__)


_EXPORT_SUFFIXES = {
    "engine": ".engine",
    "onnx": ".onnx",
    "tensorrt": ".engine",
    "torchscript": ".torchscript",
}


def _valid_export_artifact(fmt: str, out_path) -> bool:
    if isinstance(out_path, bool) or not isinstance(out_path, (str, os.PathLike)):
        return False
    try:
        artifact = Path(out_path).expanduser()
    except (TypeError, ValueError):
        return False
    if not artifact.exists():
        return False
    normalized = str(fmt or "").strip().lower()
    if normalized == "openvino":
        return artifact.is_dir()
    expected_suffix = _EXPORT_SUFFIXES.get(normalized)
    if expected_suffix:
        return artifact.is_file() and artifact.suffix.lower() == expected_suffix
    return artifact.is_file() or artifact.is_dir()


class _ExportThread(QThread):
    progress_changed = Signal(int, str)
    result_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        fmt: str,
        imgsz: int,
        half: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.fmt = fmt
        self.imgsz = imgsz
        self.half = half

    def _load_export_model(self):
        config = GUIConfigManager()
        profile = build_model_profile(self.model_path, config=config)
        if is_external_yolo_family(profile.family):
            runtime = discover_ecosystem_runtime(profile.family, config=config)
            if ecosystem_export_bridge_ready(
                profile.family,
                task_type=profile.task_type,
                runtime=runtime,
                model_path=self.model_path,
                export_format=self.fmt,
            ):
                return create_ecosystem_predict_adapter(runtime, self.model_path)
        model, _profile = load_yolo_family_model(self.model_path)
        return model

    def run(self) -> None:
        try:
            self.progress_changed.emit(10, f"正在加载模型: {Path(self.model_path).name}")
            if self.fmt.strip().lower() == "openvino" and not is_openvino_available():
                raise RuntimeError(build_openvino_unavailable_hint())
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model = self._load_export_model()

            self.progress_changed.emit(40, f"正在导出 {self.fmt.upper()}...")
            out_path = model.export(
                format=self.fmt,
                imgsz=self.imgsz,
                half=self.half and (device != "cpu"),
                device=device,
                verbose=False,
            )
            if not _valid_export_artifact(self.fmt, out_path):
                raise RuntimeError(f"导出未生成有效产物: {out_path}")
            self.progress_changed.emit(100, "导出完成")
            self.result_ready.emit(str(out_path))
        except Exception as exc:
            logger.error("导出线程执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = ["_ExportThread"]
