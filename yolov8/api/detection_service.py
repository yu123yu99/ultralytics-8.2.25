#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detection-related services for the local API server."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)
from yolov8.utils.inference_config import build_inference_params, get_inference_model_path


class DetectionService:
    """Encapsulates model loading and image detection for API routes."""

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
        self._default_model_cache_key: Optional[str] = None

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
        is_configured_default = model_path is None
        configured_default_path = (
            get_inference_model_path(self.runtime.config)
            if is_configured_default
            else None
        )

        with self.runtime.model_lock:
            cache_key = (
                self._default_model_cache_key
                if is_configured_default
                else model_path
            )
            if cache_key in self.runtime.model_cache:
                self.runtime.current_model_path = cache_key
                return self.runtime.model_cache[cache_key]

            engine = None
            try:
                if not self.inference_deps_available:
                    raise self._http_exception(
                        500,
                        "推理依赖缺失：请安装 opencv-python numpy pillow",
                    )

                from yolov8.core.inference.inference_engine import InferenceEngine

                engine = InferenceEngine(self.runtime.config)
                engine.load(model_path)
                model_path = str(
                    getattr(engine, "active_model_path", None)
                    or model_path
                    or configured_default_path
                )
                self.runtime.model_cache[model_path] = engine
                if is_configured_default:
                    self._default_model_cache_key = model_path
                self.runtime.current_model_path = model_path
                backend_status = build_backend_runtime_status(engine)
                log_method = (
                    self.logger.warning
                    if backend_status["degraded"]
                    else self.logger.info
                )
                log_method(
                    "模型已加载: %s "
                    "(backend=%s, admission=%s, degraded=%s)",
                    model_path,
                    backend_status["backend"] or "unknown",
                    backend_status["admission"],
                    backend_status["degraded"],
                )
                return engine
            except self.http_exception_cls:
                if engine is not None:
                    self.runtime.release_model(engine)
                raise
            except Exception as exc:
                if engine is not None:
                    self.runtime.release_model(engine)
                self.logger.error("加载模型失败: %s", exc)
                raise self._http_exception(500, f"模型加载失败: {exc}") from exc

    def process_image(
        self,
        image_data: bytes,
        model: Any,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> Dict[str, Any]:
        start_time = time.time()

        max_image_bytes = self._positive_config_int(
            "api.max_detection_upload_bytes"
        )
        if len(image_data) > max_image_bytes:
            raise self._http_exception(413, "图像大小超出配置限制")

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

            # 级联 OCR 识别 (由配置 plugins.ocr 控制，防硬编码且安全自愈)
            config = self.runtime.config
            if config.get("plugins.ocr.enabled", False):
                ocr_plugin = None
                try:
                    from yolov8.plugins.ocr_engine import OCRPlugin
                    ocr_plugin = OCRPlugin(config)
                    ocr_plugin.start()

                    # 兼容转换：YOLO 格式 'bbox' -> OCR 格式 'box'
                    for det in detections:
                        det["box"] = det["bbox"]

                    detections = ocr_plugin.recognize(img, detections)
                    # 移除临时兼容键，避免污染输出
                    for det in detections:
                        det.pop("box", None)
                except Exception as ocr_err:
                    self.logger.error("OCR 插件级联执行异常: %s", ocr_err, exc_info=True)
                finally:
                    self._stop_plugin(ocr_plugin, "OCR")

            # 级联无监督异常检测 (由配置 plugins.anomaly_detector 控制，安全自愈)
            global_anomaly_result = None
            if config.get("plugins.anomaly_detector.enabled", False):
                anomaly_detector = None
                try:
                    from yolov8.plugins.anomaly_detector import AnomalyDetectorPlugin
                    anomaly_detector = AnomalyDetectorPlugin(config)
                    anomaly_detector.start()

                    roi_classes = config.get("plugins.anomaly_detector.roi_classes", [])
                    if not roi_classes:
                        # 全局整图无监督异常检测
                        global_anomaly_result = anomaly_detector.detect(img)
                    else:
                        # 针对特定检测目标的局部 ROI 异常检测
                        h_max, w_max = img.shape[:2]
                        for det in detections:
                            cls_name = det.get("class_name", "")
                            if cls_name in roi_classes:
                                bbox = det.get("bbox", [0, 0, 0, 0])
                                x1 = max(0, int(bbox[0]))
                                y1 = max(0, int(bbox[1]))
                                x2 = min(w_max, int(bbox[2]))
                                y2 = min(h_max, int(bbox[3]))
                                if x2 > x1 and y2 > y1:
                                    roi = img[y1:y2, x1:x2]
                                    det["anomaly_result"] = anomaly_detector.detect(roi)
                except Exception as anomaly_err:
                    self.logger.error("异常检测插件执行异常: %s", anomaly_err, exc_info=True)
                finally:
                    self._stop_plugin(anomaly_detector, "anomaly detector")

            response_data = {
                "success": True,
                "detections": detections,
                "processing_time": time.time() - start_time,
                "model_path": (
                    self.runtime.model_path_for_engine(model)
                    or self.runtime.current_model_path
                    or "unknown"
                ),
                "backend_status": build_backend_runtime_status(model),
                "image_size": img.shape[:2],
            }
            if global_anomaly_result is not None:
                response_data["anomaly_result"] = global_anomaly_result

            return response_data
        except self.http_exception_cls:
            raise
        except Exception as exc:
            self.logger.error("图像处理失败: %s", exc)
            raise self._http_exception(500, f"图像处理失败: {exc}") from exc

    def _http_exception(self, status_code: int, detail: str) -> BaseException:
        try:
            return self.http_exception_cls(status_code=status_code, detail=detail)
        except TypeError:
            return self.http_exception_cls(status_code, detail)

    def _positive_config_int(self, key: str) -> int:
        try:
            value = self.runtime.config.get(key, default=None)
        except TypeError:
            value = self.runtime.config.get(key, None)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        return value

    def _stop_plugin(self, plugin: Any, name: str) -> None:
        if plugin is None:
            return
        try:
            plugin.stop()
        except Exception:
            self.logger.warning("%s plugin cleanup failed", name, exc_info=True)
