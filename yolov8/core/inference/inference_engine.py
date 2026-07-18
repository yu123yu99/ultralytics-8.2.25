#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InferenceEngine 实现类
继承自 AbstractPredictor，提供极简的 predict 方法。
返回结果完全转换为 Python 字典/Pydantic 模型，隔离生肉 Tensor。
"""
import time
import threading
from typing import Any, List, Optional
import numpy as np

from yolov8.core.interfaces import AbstractPredictor
from yolov8.core.inference.result_schema import DetectionResult, DetectionBox
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.inference_config import build_inference_params, get_inference_model_path
from yolov8.utils.inference_worker import run_on_inference_worker
from yolov8.utils.model_loader import load_yolo_module_with_retry
from yolov8.utils.yolo_model_cache import (
    cache_yolo_model,
    clear_cached_yolo_model,
    get_cached_yolo_model,
)
from yolov8.core.setup import get_config

class InferenceEngine(AbstractPredictor):
    """
    YOLO 推理封装器。
    按职责仅处理模型加载与执行（线程安全增强版）。
    """
    _active_instances = set()
    _instances_lock = threading.Lock()

    @classmethod
    def reload_all_active_engines(cls, new_model_path: str) -> int:
        with cls._instances_lock:
            instances = list(cls._active_instances)
        
        reloaded_count = 0
        for inst in instances:
            try:
                inst.load_model(new_model_path)
                try:
                    inst.config.set("prediction.model_path", new_model_path)
                except Exception:
                    pass
                reloaded_count += 1
            except Exception as exc:
                import logging
                logging.getLogger(__name__).error(f"[InferenceEngine] 活跃实例热重载模型失败: {exc}")
                
        # 记录可信防篡改审计事件
        try:
            from yolov8.core.audit_logger import AuditLogger
            AuditLogger.instance().log_ops_event("hot_reload", {
                "new_model_path": new_model_path,
                "reloaded_instances_count": reloaded_count,
                "total_active_instances": len(instances)
            })
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(f"[InferenceEngine] 记录热重载审计事件失败: {e}")
            
        return reloaded_count

    def __init__(self, config_manager: Any = None):
        self.config = config_manager or get_config()
        self.logger = get_logger(__name__)
        self._model = None
        self._model_path: str | None = None
        self._loaded_model_paths: set[str] = set()
        self._lock = threading.Lock()
        with self._instances_lock:
            self._active_instances.add(self)

    def __del__(self):
        try:
            with self._instances_lock:
                self._active_instances.discard(self)
        except Exception:
            pass

    @property
    def model(self):
        return self._model

    def _get_default_model_path(self) -> str:
        return get_inference_model_path(self.config)

    def _model_cache_enabled(self) -> bool:
        value = self.config.get("inference.model_cache_enabled", None)
        if value is None:
            return True
        if isinstance(value, str):
            return value.strip().lower() not in {"0", "false", "no", "off", "none"}
        return bool(value)

    def _model_cache_max_entries(self) -> int | None:
        value = self.config.get("inference.model_cache_max_entries", None)
        if value is None:
            return None
        try:
            return max(int(value), 1)
        except (TypeError, ValueError, OverflowError):
            self.logger.warning("Invalid inference.model_cache_max_entries: %r", value)
            return None

    def _clear_cuda_cache_on_release(self) -> bool:
        value = self.config.get("inference.clear_cuda_cache_on_release", None)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _reset_model_runtime_state(model: Any) -> None:
        predictor = getattr(model, "predictor", None)
        if predictor is not None:
            for attr in ("trackers", "vid_path", "dataset"):
                if hasattr(predictor, attr):
                    setattr(predictor, attr, None)
        if hasattr(model, "predictor"):
            model.predictor = None

    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        加载模型权重并初始化 Ultralytics 类。
        """
        model_path = str(model_path or self._get_default_model_path())
        with self._lock:
            with self._instances_lock:
                self._active_instances.add(self)
            self.logger.info(f"Loading inference model from: {model_path}")
            if self._model is not None and self._model_path == model_path:
                return
            cache_enabled = self._model_cache_enabled()
            candidate_model = get_cached_yolo_model(model_path) if cache_enabled else None
            if candidate_model is None:
                _, YOLO = load_yolo_module_with_retry(logger=self.logger)
                if YOLO is None:
                    raise RuntimeError("Could not import Ultralytics.")
                candidate_model = run_on_inference_worker(YOLO, model_path)
            if cache_enabled:
                candidate_model = cache_yolo_model(
                    model_path,
                    candidate_model,
                    max_entries=self._model_cache_max_entries(),
                )
                self._loaded_model_paths.add(model_path)

            previous_model = self._model
            if previous_model is not None and previous_model is not candidate_model:
                self._reset_model_runtime_state(previous_model)
            self._model = candidate_model
            self._model_path = model_path
            
    def load(self, model_path: Optional[str] = None) -> None:
        """兼容其他组件中使用的 load 接口命名"""
        self.load_model(model_path)

    def _resolve_source(self, source: Any, kwargs: dict) -> Any:
        if source is None:
            source = kwargs.pop("image", None)
        if source is None:
            raise ValueError("Inference source is required.")
        return source

    def _resolve_device(self, device: Any) -> Any:
        if device == "auto" or device is None:
            try:
                import torch
                return 0 if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _execute_predict_original(self, source: Any = None, **kwargs):
        source = self._resolve_source(source, kwargs)
        if self._model is None:
            self.load_model()

        device = self._resolve_device(kwargs.get(
            "device",
            self.config.get("prediction.device", self.config.get("system.device", "auto"))
        ))

        params = build_inference_params(
            self.config,
            conf=kwargs.get("conf"),
            iou=kwargs.get("iou"),
            device=device,
            imgsz=kwargs.get("imgsz"),
            half=kwargs.get("half"),
        )
        params["verbose"] = kwargs.get("verbose", False)
        for passthrough_key in ("classes", "save", "stream", "project", "name", "exist_ok"):
            if kwargs.get(passthrough_key) is not None:
                params[passthrough_key] = kwargs[passthrough_key]

        start_time = time.time()
        with self._lock:
            try:
                import torch
                with torch.inference_mode():
                    raw_results = self._model.predict(source, **params)
            except ImportError:
                raw_results = self._model.predict(source, **params)
        end_time = time.time()

        return source, raw_results, (end_time - start_time) * 1000.0

    def _execute_predict(self, source: Any = None, **kwargs):
        from yolov8.core.inference.inference_gateway import InferenceGateway
        gateway = InferenceGateway.instance(self.config)
        return gateway.execute_predict(self, source, **kwargs)

    def predict_raw(self, source: Any = None, **kwargs) -> List[Any]:
        _, raw_results, _ = self._execute_predict(source, **kwargs)
        return raw_results

    def predict(self, source: Any = None, **kwargs) -> DetectionResult:
        """
        执行推理并返回 Pydantic 响应。
        屏蔽 raw tensor，返回标准 Python 结构。
        
        Args:
            source: 图像路径 (str/Path) 或 numpy 数组
            **kwargs: 多重覆盖（conf, iou 等）
        """
        source, raw_results, inference_time_ms = self._execute_predict(source, **kwargs)

        if not raw_results:
            return DetectionResult(
                image_path=str(source) if isinstance(source, (str, bytes)) else "numpy_array",
                width=0, height=0, detections=[], inference_time_ms=inference_time_ms
            )
            
        res = raw_results[0]
        
        detection_list = []
        if res.boxes:
            for box in res.boxes:
                detection_list.append(DetectionBox(
                    x1=float(box.xyxy[0][0]),
                    y1=float(box.xyxy[0][1]),
                    x2=float(box.xyxy[0][2]),
                    y2=float(box.xyxy[0][3]),
                    confidence=float(box.conf[0]),
                    class_id=int(box.cls[0]),
                    class_name=res.names[int(box.cls[0])]
                ))

        # 5. 封装响应
        response = DetectionResult(
            image_path=str(source) if isinstance(source, (str, bytes)) else "numpy_array",
            width=res.orig_shape[1] if res.orig_shape else getattr(res, "orig_img", np.zeros((1,1))).shape[1],
            height=res.orig_shape[0] if res.orig_shape else getattr(res, "orig_img", np.zeros((1,1))).shape[0],
            detections=detection_list,
            inference_time_ms=inference_time_ms
        )
        
        return response

    def release(self) -> None:
        """释放资源"""
        with self._lock:
            self.logger.info("Releasing inference engine resources.")
            if self._model is not None:
                self._reset_model_runtime_state(self._model)
            self._model = None
            self._model_path = None
            loaded_paths = list(self._loaded_model_paths)
            self._loaded_model_paths.clear()
            for model_path in loaded_paths:
                clear_cached_yolo_model(model_path)
            with self._instances_lock:
                self._active_instances.discard(self)

        if self._clear_cuda_cache_on_release():
            try:
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:
                self.logger.debug("CUDA cache cleanup failed: %s", exc, exc_info=True)
