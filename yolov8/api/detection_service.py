#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detection-related services for the local API server."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from yolov8.utils.inference_config import build_inference_params, get_inference_model_path


class DetectionService:
    """Encapsulates model loading and image detection for API routes."""

    MAX_IMAGE_BYTES = 50 * 1024 * 1024

    def __init__(
        self,
        *,
        runtime: Any,
        logger: Any,
        http_exception_cls: type[BaseException],
        inference_deps_available: bool,
        cv2_module: Any,
        np_module: Any,
    ) -> None:
        self.runtime = runtime
        self.logger = logger
        self.http_exception_cls = http_exception_cls
        self.inference_deps_available = inference_deps_available
        self.cv2 = cv2_module
        self.np = np_module

    def normalize_detection_output(self, result: Any) -> List[Dict[str, Any]]:
        if result is None:
            return []

        if hasattr(result, "detections"):
            detections = []
            for det in getattr(result, "detections", []):
                detections.append(
                    {
                        "class_id": int(det.class_id),
                        "class_name": det.class_name,
                        "confidence": float(det.confidence),
                        "bbox": [
                            float(det.x1),
                            float(det.y1),
                            float(det.x2),
                            float(det.y2),
                        ],
                    }
                )
            return detections

        if isinstance(result, list):
            return result

        return []

    def run_image_inference(
        self,
        model: Any,
        image: Any,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        params = build_inference_params(self.runtime.config, conf=conf, iou=iou, imgsz=imgsz)
        result = model.predict(
            image=image,
            conf=params["conf"],
            iou=params["iou"],
            imgsz=params["imgsz"],
            device=params["device"],
            half=params["half"],
        )
        return self.normalize_detection_output(result)

    def get_model(self, model_path: Optional[str] = None) -> Any:
        if model_path is None:
            model_path = get_inference_model_path(self.runtime.config)

        if model_path in self.runtime.model_cache:
            return self.runtime.model_cache[model_path]

        with self.runtime.model_lock:
            if model_path in self.runtime.model_cache:
                return self.runtime.model_cache[model_path]

            try:
                if not self.inference_deps_available:
                    raise self._http_exception(
                        500,
                        "推理依赖缺失：请安装 opencv-python numpy pillow",
                    )

                from yolov8.core.inference.inference_engine import InferenceEngine

                engine = InferenceEngine(self.runtime.config)
                engine.load(model_path)
                self.runtime.model_cache[model_path] = engine
                self.runtime.current_model_path = model_path
                self.logger.info("模型已加载: %s", model_path)
                return engine
            except self.http_exception_cls:
                raise
            except Exception as exc:
                self.logger.error("加载模型失败: %s", exc)
                raise self._http_exception(500, f"模型加载失败: {exc}")

    def process_image(
        self,
        image_data: bytes,
        model: Any,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> Dict[str, Any]:
        start_time = time.time()

        if len(image_data) > self.MAX_IMAGE_BYTES:
            raise self._http_exception(413, "图像大小超限（最大允许 50MB）")

        try:
            if not self.inference_deps_available or self.cv2 is None or self.np is None:
                raise self._http_exception(
                    500,
                    "推理依赖缺失：请安装 ultralytics opencv-python numpy pillow",
                )

            nparr = self.np.frombuffer(image_data, self.np.uint8)
            img = self.cv2.imdecode(nparr, self.cv2.IMREAD_COLOR)
            if img is None:
                raise self._http_exception(422, "无法解码图像")

            results = self.run_image_inference(model, img, conf, iou, imgsz)

            detections = []
            for det in results:
                bbox = det.get("bbox", [0, 0, 0, 0])
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                detections.append(
                    {
                        "class_id": det.get("class_id", 0),
                        "class_name": det.get("class_name", ""),
                        "confidence": det.get("confidence", 0.0),
                        "bbox": bbox,
                        "area": area,
                    }
                )

            return {
                "success": True,
                "detections": detections,
                "processing_time": time.time() - start_time,
                "model_path": self.runtime.current_model_path or "unknown",
                "image_size": img.shape[:2],
            }
        except self.http_exception_cls:
            raise
        except Exception as exc:
            self.logger.error("图像处理失败: %s", exc)
            raise self._http_exception(500, f"图像处理失败: {exc}")

    def _http_exception(self, status_code: int, detail: str) -> BaseException:
        try:
            return self.http_exception_cls(status_code=status_code, detail=detail)
        except TypeError:
            return self.http_exception_cls(status_code, detail)
