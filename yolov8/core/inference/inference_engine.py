#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InferenceEngine 实现类
继承自 AbstractPredictor，提供极简的 predict 方法。
返回结果完全转换为 Python 字典/Pydantic 模型，隔离生肉 Tensor。
"""
from contextlib import nullcontext
import logging
import time
import threading
from typing import Any, ClassVar, List, Optional
from uuid import uuid4
from weakref import WeakSet

from yolov8.core.interfaces import AbstractPredictor
from yolov8.core.inference.result_schema import DetectionResult, DetectionBox
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.device_resolution import canonicalize_runtime_device_key
from yolov8.utils.inference_config import build_inference_params, get_inference_model_path
from yolov8.utils.inference_worker import (
    InferenceWorkerKey,
    bind_model_inference_worker,
    build_inference_worker_key,
    get_model_inference_worker_key,
    retire_inference_worker,
    run_on_inference_worker,
    shutdown_inference_worker,
    unbind_model_inference_worker,
)
from yolov8.utils.model_loader import load_yolo_module_with_retry
from yolov8.utils.yolo_model_cache import (
    acquire_cached_yolo_model,
    cache_and_acquire_yolo_model,
    release_cached_yolo_model,
)
from yolov8.core.setup import get_config

logger = logging.getLogger(__name__)

class InferenceEngine(AbstractPredictor):
    """
    YOLO 推理封装器。
    按职责仅处理模型加载与执行（线程安全增强版）。
    """
    _active_instances: ClassVar[WeakSet] = WeakSet()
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
                except Exception as exc:
                    logger.warning(
                        "Inference engine reloaded but model path config update failed: %s",
                        exc,
                    )
                reloaded_count += 1
            except Exception as exc:
                logger.error("[InferenceEngine] 活跃实例热重载模型失败: %s", exc)
                
        # 记录可信防篡改审计事件
        try:
            from yolov8.core.audit_logger import AuditLogger
            AuditLogger.instance().log_ops_event("hot_reload", {
                "new_model_path": new_model_path,
                "reloaded_instances_count": reloaded_count,
                "total_active_instances": len(instances)
            })
        except Exception as e:
            logger.error("[InferenceEngine] 记录热重载审计事件失败: %s", e)
            
        return reloaded_count

    def __init__(self, config_manager: Any = None):
        self.config = config_manager or get_config()
        self.logger = get_logger(__name__)
        self._model = None
        self._model_path: str | None = None
        self._model_runtime_key: str | None = None
        self._model_worker_key: InferenceWorkerKey | str | None = None
        self._model_cache_lease: tuple[str, Any, str] | None = None
        self._loaded_model_paths: set[str] = set()
        self._release_requested = False
        self._lock = threading.RLock()
        with self._instances_lock:
            self._active_instances.add(self)

    def __del__(self):
        try:
            if getattr(self, "_model", None) is not None:
                self._release_resources(log=False)
            else:
                with self._instances_lock:
                    self._active_instances.discard(self)
        except Exception:
            return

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

    def _release_model_reference(
        self,
        model: Any,
        cache_lease: tuple[str, Any, str] | None,
        worker_key: InferenceWorkerKey | str | None,
        *,
        reset_runtime: bool = True,
    ) -> None:
        final_owner = cache_lease is None
        if cache_lease is not None:
            model_path, leased_model, namespace = cache_lease
            if leased_model is not model:
                return
            final_owner = release_cached_yolo_model(
                model_path,
                model,
                namespace=namespace,
            )
        if not final_owner:
            return
        if reset_runtime:
            if worker_key:
                run_on_inference_worker(
                    self._reset_model_runtime_state,
                    model,
                    worker_key=worker_key,
                )
            else:
                self._reset_model_runtime_state(model)
        if worker_key:
            unbind_model_inference_worker(model, worker_key)
            retire_inference_worker(worker_key)

    def _configured_runtime_device_key(self) -> str:
        configured_device = build_inference_params(self.config)["device"]
        return canonicalize_runtime_device_key(
            self._resolve_device(configured_device)
        )

    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        加载模型权重并初始化 Ultralytics 类。
        """
        model_path = str(model_path or self._get_default_model_path())
        runtime_key = self._configured_runtime_device_key()
        previous_model = None
        previous_lease = None
        previous_worker_key = None
        candidate_model = None
        with self._lock:
            self._release_requested = False
            with self._instances_lock:
                self._active_instances.add(self)
            self.logger.info(f"Loading inference model from: {model_path}")
            if (
                self._model is not None
                and self._model_path == model_path
                and self._model_runtime_key == runtime_key
            ):
                return
            cache_enabled = self._model_cache_enabled()
            candidate_lease: tuple[str, Any, str] | None = None
            candidate_model = (
                acquire_cached_yolo_model(model_path, namespace=runtime_key)
                if cache_enabled
                else None
            )
            if candidate_model is not None:
                candidate_lease = (model_path, candidate_model, runtime_key)
                candidate_worker_key = get_model_inference_worker_key(
                    candidate_model
                )
                if candidate_worker_key is None:
                    candidate_worker_key = build_inference_worker_key(
                        model_path,
                        runtime_key,
                        owner_key=uuid4().hex,
                    )
                    bind_model_inference_worker(
                        candidate_model,
                        candidate_worker_key,
                    )
            if candidate_model is None:
                candidate_worker_key = build_inference_worker_key(
                    model_path,
                    runtime_key,
                    owner_key=uuid4().hex,
                )
                _, YOLO = load_yolo_module_with_retry(logger=self.logger)
                if YOLO is None:
                    raise RuntimeError("Could not import Ultralytics.")
                try:
                    candidate_model = run_on_inference_worker(
                        YOLO,
                        model_path,
                        worker_key=candidate_worker_key,
                    )
                    bind_model_inference_worker(
                        candidate_model,
                        candidate_worker_key,
                    )
                except Exception:
                    shutdown_inference_worker(candidate_worker_key)
                    raise
            if cache_enabled and candidate_lease is None:
                # The publication operation is atomic: if another loader won
                # the race, this engine leases and uses that canonical model.
                loaded_model = candidate_model
                candidate_model = cache_and_acquire_yolo_model(
                    model_path,
                    candidate_model,
                    max_entries=self._model_cache_max_entries(),
                    namespace=runtime_key,
                )
                candidate_lease = (model_path, candidate_model, runtime_key)
                if candidate_model is not loaded_model:
                    loaded_worker_key = candidate_worker_key
                    run_on_inference_worker(
                        self._reset_model_runtime_state,
                        loaded_model,
                        worker_key=loaded_worker_key,
                    )
                    unbind_model_inference_worker(
                        loaded_model,
                        loaded_worker_key,
                    )
                    shutdown_inference_worker(loaded_worker_key)
                    candidate_worker_key = get_model_inference_worker_key(
                        candidate_model
                    )
                    if candidate_worker_key is None:
                        candidate_worker_key = build_inference_worker_key(
                            model_path,
                            runtime_key,
                            owner_key=uuid4().hex,
                        )
                        bind_model_inference_worker(
                            candidate_model,
                            candidate_worker_key,
                        )
            if cache_enabled:
                if candidate_lease is None:
                    candidate_lease = (model_path, candidate_model, runtime_key)
                self._loaded_model_paths = {model_path}
            else:
                self._loaded_model_paths.clear()

            previous_model = self._model
            previous_lease = self._model_cache_lease
            previous_worker_key = self._model_worker_key
            self._model = candidate_model
            self._model_path = model_path
            self._model_runtime_key = runtime_key
            self._model_worker_key = candidate_worker_key
            self._model_cache_lease = candidate_lease
        if previous_model is not None:
            self._release_model_reference(
                previous_model,
                previous_lease,
                previous_worker_key,
                reset_runtime=previous_model is not candidate_model,
            )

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
        if device is None or (
            isinstance(device, str) and device.strip().casefold() == "auto"
        ):
            try:
                import torch

                from yolov8.utils.device_resolution import torch_cuda_is_usable

                return 0 if torch_cuda_is_usable(torch) else "cpu"
            except ImportError:
                return "cpu"
        return device

    @staticmethod
    def _source_label(source: Any) -> str:
        from os import PathLike

        if isinstance(source, (str, bytes, PathLike)):
            return str(source)
        return "numpy_array"

    @staticmethod
    def _source_dimensions(source: Any) -> tuple[int, int]:
        shape = getattr(source, "shape", None)
        try:
            if shape is not None and len(shape) >= 2:
                return int(shape[1]), int(shape[0])
        except (IndexError, TypeError, ValueError):
            pass
        return 0, 0

    @classmethod
    def _result_dimensions(cls, result: Any, source: Any) -> tuple[int, int]:
        for shape in (
            getattr(result, "orig_shape", None),
            getattr(getattr(result, "orig_img", None), "shape", None),
        ):
            try:
                if shape is not None and len(shape) >= 2:
                    return int(shape[1]), int(shape[0])
            except (IndexError, TypeError, ValueError):
                continue
        return cls._source_dimensions(source)

    @staticmethod
    def _first_prediction_result(raw_results: Any) -> Any | None:
        if raw_results is None:
            return None
        if isinstance(raw_results, (list, tuple)):
            return raw_results[0] if raw_results else None
        try:
            return next(iter(raw_results))
        except StopIteration:
            return None
        except TypeError:
            return raw_results

    @staticmethod
    def _class_name(names: Any, class_id: int) -> str:
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        try:
            return str(names[class_id])
        except (IndexError, KeyError, TypeError):
            return str(class_id)

    def _execute_predict_original(self, source: Any = None, **kwargs):
        source = self._resolve_source(source, kwargs)
        with self._lock:
            if self._release_requested:
                raise RuntimeError("Inference engine has been released.")
            if self._model is None:
                self.load_model()

        params = build_inference_params(
            self.config,
            conf=kwargs.get("conf"),
            iou=kwargs.get("iou"),
            device=kwargs.get("device"),
            imgsz=kwargs.get("imgsz"),
            half=kwargs.get("half"),
        )
        device = self._resolve_device(params["device"])
        params["device"] = device
        params["verbose"] = kwargs.get("verbose", False)
        for passthrough_key in ("classes", "save", "stream", "project", "name", "exist_ok"):
            if kwargs.get(passthrough_key) is not None:
                params[passthrough_key] = kwargs[passthrough_key]

        start_time = time.time()
        try:
            import torch

            from yolov8.utils.device_resolution import preserve_torch_cuda_runtime_state

            normalized_device = str(device).strip().lower()
            cuda_state_guard = (
                preserve_torch_cuda_runtime_state(torch)
                if normalized_device in {"cpu", "mps", "mps:0"}
                else nullcontext()
            )
        except ImportError:
            torch = None
            cuda_state_guard = nullcontext()

        with cuda_state_guard:
            with self._lock:
                if self._release_requested or self._model is None:
                    raise RuntimeError("Inference engine has been released.")
                if torch is not None:
                    with torch.inference_mode():
                        raw_results = self._model.predict(source, **params)
                else:
                    raw_results = self._model.predict(source, **params)
                if params.get("stream") and not isinstance(raw_results, list):
                    raw_results = list(raw_results)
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

        res = self._first_prediction_result(raw_results)
        if res is None:
            width, height = self._source_dimensions(source)
            return DetectionResult(
                image_path=self._source_label(source),
                width=width,
                height=height,
                detections=[],
                inference_time_ms=inference_time_ms,
            )

        detection_list = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None:
            names = getattr(res, "names", {})
            for box in boxes:
                class_id = int(box.cls[0])
                detection_list.append(DetectionBox(
                    x1=float(box.xyxy[0][0]),
                    y1=float(box.xyxy[0][1]),
                    x2=float(box.xyxy[0][2]),
                    y2=float(box.xyxy[0][3]),
                    confidence=float(box.conf[0]),
                    class_id=class_id,
                    class_name=self._class_name(names, class_id),
                ))

        # 5. 封装响应
        width, height = self._result_dimensions(res, source)
        response = DetectionResult(
            image_path=self._source_label(source),
            width=width,
            height=height,
            detections=detection_list,
            inference_time_ms=inference_time_ms
        )
        
        return response

    def _release_resources(self, *, log: bool) -> None:
        with self._lock:
            self._release_requested = True
            if log:
                self.logger.info("Releasing inference engine resources.")
            model = self._model
            cache_lease = self._model_cache_lease
            worker_key = self._model_worker_key
            self._model = None
            self._model_path = None
            self._model_runtime_key = None
            self._model_worker_key = None
            self._model_cache_lease = None
            self._loaded_model_paths.clear()
            with self._instances_lock:
                self._active_instances.discard(self)

        if model is not None:
            self._release_model_reference(model, cache_lease, worker_key)

        if self._clear_cuda_cache_on_release():
            try:
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:
                if log:
                    self.logger.debug(
                        "CUDA cache cleanup failed: %s",
                        exc,
                        exc_info=True,
                    )

    def release(self) -> None:
        """释放资源"""
        self._release_resources(log=True)
