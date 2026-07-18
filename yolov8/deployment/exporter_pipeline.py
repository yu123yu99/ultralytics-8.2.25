#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model export pipeline for deployment artifacts."""

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.optimization.exporter import ModelExporter
from yolov8.utils.config import get_config_manager

logger = logging.getLogger(__name__)


class ModelExportPipeline:
    """Automated model export pipeline with artifact validation."""

    def __init__(self):
        self.config = get_config_manager()

    def _cfg_get(self, key: str, default: Any) -> Any:
        try:
            val = self.config.get(key, default)
            return val if val is not None else default
        except Exception:
            return default

    def _export_imgsz(self) -> Optional[Any]:
        return self._cfg_get("optimization.imgsz", self._cfg_get("prediction.imgsz", None))

    @staticmethod
    def _resolve_export_file(export_result: Any, fallback_path: Path, format_name: str) -> str:
        artifact = ModelExporter._resolve_export_artifact(export_result, fallback_path, format_name)
        return str(artifact)

    @staticmethod
    def _failed_result(pt_model_path: str, message: str, logs: Optional[list[str]] = None) -> Dict[str, Any]:
        return {
            "status": "failed",
            "pt_path": pt_model_path,
            "onnx_path": None,
            "engine_path": None,
            "logs": logs or [],
            "error": message,
        }

    def run_export_pipeline(self, pt_model_path: str) -> Dict[str, Any]:
        """Export a .pt model to configured deployment formats."""
        logger.info("[ExportPipeline] Received export request: %s", pt_model_path)

        pt_path = Path(pt_model_path)
        if not pt_path.exists():
            err_msg = f"PyTorch model file does not exist: {pt_model_path}"
            logger.error("[ExportPipeline] %s", err_msg)
            return {"status": "failed", "error": err_msg}

        export_onnx = bool(self._cfg_get("gui.defaults.deploy.export_onnx_enabled", True))
        trt_fp16 = bool(self._cfg_get("gui.defaults.deploy.trt_fp16_enabled", True))
        imgsz = self._export_imgsz()

        result = {
            "status": "success",
            "pt_path": pt_model_path,
            "onnx_path": None,
            "engine_path": None,
            "logs": [],
        }

        try:
            from ultralytics import YOLO

            model = YOLO(pt_model_path)
        except Exception as exc:
            err_msg = f"Failed to initialize YOLO model: {exc}"
            logger.error("[ExportPipeline] %s", err_msg, exc_info=True)
            return {"status": "failed", "error": err_msg}

        if export_onnx:
            started_at = time.time()
            try:
                logger.info("[ExportPipeline] Exporting ONNX artifact...")
                export_kwargs: Dict[str, Any] = {"format": "onnx"}
                if imgsz is not None:
                    export_kwargs["imgsz"] = imgsz
                onnx_result = model.export(**export_kwargs)
                onnx_file = self._resolve_export_file(onnx_result, pt_path.with_suffix(".onnx"), "ONNX")
                logger.info("[ExportPipeline] ONNX export completed: %s (%.1fs)", onnx_file, time.time() - started_at)
                result["onnx_path"] = onnx_file
                result["logs"].append(f"ONNX export success in {time.time() - started_at:.1f}s")
            except Exception as exc:
                err_msg = f"ONNX export failed: {exc}"
                logger.warning("[ExportPipeline] %s", err_msg)
                result["logs"].append(err_msg)
                return self._failed_result(pt_model_path, err_msg, result["logs"])

        if trt_fp16:
            started_at = time.time()
            try:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA device is unavailable; TensorRT export skipped")

                logger.info("[ExportPipeline] Exporting TensorRT FP16 artifact...")
                export_kwargs = {"format": "engine", "half": True}
                if imgsz is not None:
                    export_kwargs["imgsz"] = imgsz
                engine_result = model.export(**export_kwargs)
                engine_file = self._resolve_export_file(engine_result, pt_path.with_suffix(".engine"), "TensorRT")
                logger.info(
                    "[ExportPipeline] TensorRT export completed: %s (%.1fs)",
                    engine_file,
                    time.time() - started_at,
                )
                result["engine_path"] = engine_file
                result["logs"].append(f"TensorRT export success in {time.time() - started_at:.1f}s")
            except Exception as exc:
                err_msg = f"TensorRT export failed: {exc}"
                logger.warning("[ExportPipeline] %s", err_msg)
                result["logs"].append(f"TensorRT export warning: {err_msg}")
                result["status"] = "partial_success" if result["onnx_path"] else "failed"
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
