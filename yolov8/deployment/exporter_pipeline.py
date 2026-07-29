#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model export pipeline for deployment artifacts."""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from yolov8.optimization.exporter import ModelExporter
from yolov8.utils.config import get_config_manager
from yolov8.utils.system.runtime_defaults import config_get

logger = logging.getLogger(__name__)


def _config_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{key} must be an explicit boolean value")


def _validated_imgsz(value: Any) -> Optional[int | list[int]]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("optimization.imgsz must be a positive integer or [height, width]")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(
                "optimization.imgsz must be a positive integer or [height, width]"
            )
        return value
    if isinstance(value, str):
        try:
            parsed = int(value.strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "optimization.imgsz must be a positive integer or [height, width]"
            ) from exc
        return _validated_imgsz(parsed)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        dimensions = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise ValueError(
                    "optimization.imgsz must be a positive integer or [height, width]"
                )
            dimensions.append(item)
        return dimensions
    raise ValueError("optimization.imgsz must be a positive integer or [height, width]")


class ModelExportPipeline:
    """Automated model export pipeline with artifact validation."""

    def __init__(self, config_manager: Any = None):
        self.config = (
            config_manager if config_manager is not None else get_config_manager()
        )

    def _cfg_get(self, key: str, default: Any) -> Any:
        return config_get(self.config, key, default)

    def _export_imgsz(self) -> Optional[Any]:
        return _validated_imgsz(
            self._cfg_get(
                "optimization.imgsz",
                self._cfg_get("prediction.imgsz", None),
            )
        )

    @staticmethod
    def _resolve_export_file(
        export_result: Any, fallback_path: Path, format_name: str
    ) -> str:
        artifact = ModelExporter._resolve_export_artifact(
            export_result, fallback_path, format_name
        )
        return str(artifact)

    @staticmethod
    def _failed_result(
        pt_model_path: str, message: str, logs: Optional[list[str]] = None
    ) -> Dict[str, Any]:
        result_logs = list(logs or [])
        if not result_logs or result_logs[-1] != message:
            result_logs.append(message)
        return {
            "status": "failed",
            "pt_path": str(pt_model_path),
            "onnx_path": None,
            "engine_path": None,
            "logs": result_logs,
            "error": message,
        }

    @staticmethod
    def _validated_model_path(pt_model_path: Any) -> Path:
        if isinstance(pt_model_path, os.PathLike):
            pt_model_path = os.fspath(pt_model_path)
        if not isinstance(pt_model_path, str) or not pt_model_path.strip():
            raise ValueError("PyTorch model path must be a non-empty path")
        model_path = Path(pt_model_path).expanduser()
        if not model_path.exists():
            raise FileNotFoundError(
                f"PyTorch model file does not exist: {pt_model_path}"
            )
        if not model_path.is_file():
            raise ValueError(f"PyTorch model path is not a regular file: {model_path}")
        if model_path.suffix.lower() != ".pt":
            raise ValueError(f"PyTorch model must use the .pt extension: {model_path}")
        if model_path.stat().st_size <= 0:
            raise ValueError(f"PyTorch model file is empty: {model_path}")
        return model_path

    def run_export_pipeline(self, pt_model_path: str) -> Dict[str, Any]:
        """Export a .pt model to configured deployment formats."""
        logger.info("[ExportPipeline] Received export request: %s", pt_model_path)

        try:
            pt_path = self._validated_model_path(pt_model_path)
        except (OSError, TypeError, ValueError) as exc:
            err_msg = str(exc)
            logger.error("[ExportPipeline] %s", err_msg)
            return self._failed_result(pt_model_path, err_msg)

        try:
            export_onnx = _config_bool(
                self._cfg_get(
                    "gui.defaults.deploy.export_onnx_enabled",
                    True,
                ),
                "gui.defaults.deploy.export_onnx_enabled",
            )
            trt_fp16 = _config_bool(
                self._cfg_get(
                    "gui.defaults.deploy.trt_fp16_enabled",
                    True,
                ),
                "gui.defaults.deploy.trt_fp16_enabled",
            )
            imgsz = self._export_imgsz()
        except ValueError as exc:
            err_msg = f"Invalid export configuration: {exc}"
            logger.error("[ExportPipeline] %s", err_msg)
            return self._failed_result(str(pt_path), err_msg)

        if not export_onnx and not trt_fp16:
            err_msg = "No deployment export format is enabled"
            logger.error("[ExportPipeline] %s", err_msg)
            return self._failed_result(str(pt_path), err_msg)

        result = {
            "status": "success",
            "pt_path": str(pt_path),
            "onnx_path": None,
            "engine_path": None,
            "logs": [],
        }

        try:
            from ultralytics import YOLO

            model = YOLO(str(pt_path))
        except Exception as exc:
            err_msg = f"Failed to initialize YOLO model: {exc}"
            logger.error("[ExportPipeline] %s", err_msg, exc_info=True)
            return self._failed_result(str(pt_path), err_msg)

        if export_onnx:
            started_at = time.time()
            try:
                logger.info("[ExportPipeline] Exporting ONNX artifact...")
                export_kwargs: Dict[str, Any] = {"format": "onnx"}
                if imgsz is not None:
                    export_kwargs["imgsz"] = imgsz
                onnx_result = model.export(**export_kwargs)
                onnx_file = self._resolve_export_file(
                    onnx_result, pt_path.with_suffix(".onnx"), "ONNX"
                )
                logger.info(
                    "[ExportPipeline] ONNX export completed: %s (%.1fs)",
                    onnx_file,
                    time.time() - started_at,
                )
                result["onnx_path"] = onnx_file
                result["logs"].append(
                    f"ONNX export success in {time.time() - started_at:.1f}s"
                )
            except Exception as exc:
                err_msg = f"ONNX export failed: {exc}"
                logger.warning("[ExportPipeline] %s", err_msg)
                result["logs"].append(err_msg)
                return self._failed_result(str(pt_path), err_msg, result["logs"])

        if trt_fp16:
            started_at = time.time()
            try:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "CUDA device is unavailable; TensorRT export skipped"
                    )

                logger.info("[ExportPipeline] Exporting TensorRT FP16 artifact...")
                export_kwargs = {"format": "engine", "half": True}
                if imgsz is not None:
                    export_kwargs["imgsz"] = imgsz
                engine_result = model.export(**export_kwargs)
                engine_file = self._resolve_export_file(
                    engine_result, pt_path.with_suffix(".engine"), "TensorRT"
                )
                logger.info(
                    "[ExportPipeline] TensorRT export completed: %s (%.1fs)",
                    engine_file,
                    time.time() - started_at,
                )
                result["engine_path"] = engine_file
                result["logs"].append(
                    f"TensorRT export success in {time.time() - started_at:.1f}s"
                )
            except Exception as exc:
                err_msg = f"TensorRT export failed: {exc}"
                logger.warning("[ExportPipeline] %s", err_msg)
                result["logs"].append(f"TensorRT export warning: {err_msg}")
                result["status"] = (
                    "partial_success" if result["onnx_path"] else "failed"
                )
                if result["status"] == "failed":
                    result["error"] = err_msg

        if not result["onnx_path"] and not result["engine_path"]:
            err_msg = "No deployment artifact was exported"
            result["status"] = "failed"
            result["error"] = result.get("error") or err_msg
            if not result["logs"]:
                result["logs"].append(err_msg)

        return result


if __name__ == "__main__":
    pipeline = ModelExportPipeline()
    print(pipeline.run_export_pipeline("yolov8n.pt"))
