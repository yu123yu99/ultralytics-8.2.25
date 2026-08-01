#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JSON-based gRPC inference service.

The repository does not ship generated protobuf modules, so this module
registers stable generic JSON handlers for unary, batch, and bidirectional
streaming inference.
"""

from __future__ import annotations

import logging
import threading
from concurrent import futures
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import grpc
from PIL import Image

from yolov8.api.grpc_config import (
    GrpcServerConfig,
    configured_value as _configured_value,
    resolve_grpc_device as _resolve_grpc_device,
    resolve_grpc_server_config,
    resolve_stop_poll_interval as _resolve_stop_poll_interval,
    validated_int as _validated_int,
)
from yolov8.api.grpc_image import decode_image_payload
from yolov8.api.grpc_protocol import (
    GRPC_MODEL_SERVICE_NAME,
    GRPC_PREDICT_BATCH_METHOD,
    GRPC_PREDICT_METHOD,
    GRPC_STREAM_PREDICT_METHOD,
    decode_image_field as _decode_image_field,
    deserialize_batch_request as _deserialize_batch_request,
    deserialize_predict_request as _deserialize_predict_request,
    json_default as _json_default,
    load_json_payload as _load_json_payload,
    serialize_json_response as _serialize_json_response,
)
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.inference_config import get_inference_model_path

logger = logging.getLogger(__name__)

__all__ = [
    "GRPC_MODEL_SERVICE_NAME",
    "GRPC_PREDICT_BATCH_METHOD",
    "GRPC_PREDICT_METHOD",
    "GRPC_STREAM_PREDICT_METHOD",
    "GrpcServerConfig",
    "ModelServicer",
    "_decode_image_field",
    "_deserialize_batch_request",
    "_deserialize_predict_request",
    "_json_default",
    "_load_json_payload",
    "_serialize_json_response",
    "register_model_service",
    "resolve_grpc_server_config",
    "serve",
]


class ModelServicer:
    """Thread-safe model service shared by all gRPC worker threads."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        max_batch_size: Optional[int] = None,
        max_image_bytes: Optional[int] = None,
        max_image_pixels: Optional[int] = None,
        config_manager: Any = None,
    ):
        cfg = config_manager or get_config_manager()
        explicit_model_path = (
            str(model_path).strip() if model_path is not None else ""
        ) or None
        resolved_model_path = explicit_model_path or get_inference_model_path(
            cfg,
            default=_configured_value(cfg, "model.path"),
        )
        resolved_batch_size = (
            max_batch_size
            if max_batch_size is not None
            else _configured_value(cfg, "api.grpc.max_batch_size")
        )
        resolved_image_bytes = (
            max_image_bytes
            if max_image_bytes is not None
            else _configured_value(cfg, "api.grpc.max_receive_message_bytes")
        )
        resolved_image_pixels = (
            max_image_pixels
            if max_image_pixels is not None
            else _configured_value(cfg, "api.grpc.max_image_pixels")
        )
        required_values = (
            resolved_model_path,
            resolved_batch_size,
            resolved_image_bytes,
            resolved_image_pixels,
        )
        if any(value in (None, "") for value in required_values):
            raise ValueError(
                "Missing gRPC model service configuration: "
                "model_path, max_batch_size, max_receive_message_bytes, max_image_pixels"
            )

        self._config_manager = cfg
        self._explicit_model_path = explicit_model_path
        self.model_path = Path(str(resolved_model_path))
        self.device = _resolve_grpc_device(device, cfg)
        self.max_batch_size = _validated_int(
            "api.grpc.max_batch_size",
            resolved_batch_size,
            minimum=1,
        )
        self.max_image_bytes = _validated_int(
            "api.grpc.max_receive_message_bytes",
            resolved_image_bytes,
            minimum=1,
        )
        self.max_image_pixels = _validated_int(
            "api.grpc.max_image_pixels",
            resolved_image_pixels,
            minimum=1,
        )
        self._inference_lock = threading.Lock()
        self._closed = False

        self.model = self._load_model()
        selected_model_path = getattr(self.model, "model_path", None)
        selected_backend = getattr(self.model, "backend", None)
        selected_device = getattr(self.model, "device", None)
        backend_status = self.backend_status
        if selected_model_path:
            self.model_path = Path(str(selected_model_path))
        if selected_device:
            self.device = str(selected_device)

        logger.info("gRPC model service initialized")
        logger.info("  model: %s", self.model_path)
        logger.info("  backend: %s", selected_backend or "explicit")
        logger.info("  device: %s", self.device)
        logger.info("  max batch size: %s", self.max_batch_size)
        if backend_status.get("degraded"):
            logger.warning(
                "gRPC inference is running in degraded mode: "
                "backend=%s, admission=%s, acceptance=%s",
                backend_status.get("backend", "unknown"),
                backend_status.get("admission", "unknown"),
                backend_status.get("acceptance", "unknown"),
            )

    def _load_model(self):
        from yolov8.api.grpc_inference_model import GrpcInferenceModel

        return GrpcInferenceModel(
            self._config_manager,
            model_path=self._explicit_model_path,
            device=self.device,
        )

    @property
    def backend_status(self) -> dict[str, Any]:
        raw_status = getattr(self.model, "backend_status", None)
        return dict(raw_status) if isinstance(raw_status, Mapping) else {}

    def _backend_response_metadata(self) -> dict[str, Any]:
        backend_status = self.backend_status
        if not backend_status:
            return {}
        return {"backend_status": backend_status}

    def Predict(self, request, context):
        try:
            image = self._decode_request_image(request.image_data)
        except self._request_error_types() as exc:
            logger.warning("Rejected invalid gRPC image request: %s", exc)
            return self._rpc_error(context, grpc.StatusCode.INVALID_ARGUMENT, "invalid image request")

        try:
            with self._inference_lock:
                self._ensure_open()
                results = self.model.predict(image)
            self._validate_prediction_result(results)
            response = {
                "success": True,
                "detections": self._format_detections(results),
                "inference_time": results.get("inference_time", 0),
            }
            response.update(self._backend_response_metadata())
            return response
        except Exception as exc:
            logger.exception("gRPC inference failed: %s", exc)
            return self._rpc_error(context, grpc.StatusCode.INTERNAL, "inference failed")

    def PredictBatch(self, request, context):
        try:
            image_payloads = request.images
            if not isinstance(image_payloads, (list, tuple)):
                raise ValueError("images must be a list")
            if not image_payloads:
                raise ValueError("images must not be empty")
            if len(image_payloads) > self.max_batch_size:
                raise ValueError(f"batch contains more than {self.max_batch_size} images")
            images = [self._decode_request_image(image_data) for image_data in image_payloads]
        except self._request_error_types() as exc:
            logger.warning("Rejected invalid gRPC batch request: %s", exc)
            return self._rpc_error(context, grpc.StatusCode.INVALID_ARGUMENT, "invalid batch request")

        try:
            with self._inference_lock:
                self._ensure_open()
                results = self.model.predict_batch(images, batch_size=self.max_batch_size)
            if not isinstance(results, (list, tuple)) or len(results) != len(images):
                raise RuntimeError("model returned an invalid batch result")
            for result in results:
                self._validate_prediction_result(result)
            response = {
                "success": True,
                "results": [self._format_detections(result) for result in results],
            }
            response.update(self._backend_response_metadata())
            return response
        except Exception as exc:
            logger.exception("gRPC batch inference failed: %s", exc)
            return self._rpc_error(context, grpc.StatusCode.INTERNAL, "batch inference failed")

    def StreamPredict(self, request_iterator, context):
        for request in request_iterator:
            is_active = getattr(context, "is_active", None)
            if callable(is_active) and not is_active():
                return
            frame_id = getattr(request, "frame_id", "")

            try:
                image = self._decode_request_image(request.image_data)
            except self._request_error_types() as exc:
                logger.warning("Rejected invalid gRPC stream frame %r: %s", frame_id, exc)
                yield {
                    "success": False,
                    "frame_id": frame_id,
                    "error": "invalid image request",
                }
                continue

            try:
                with self._inference_lock:
                    self._ensure_open()
                    results = self.model.predict(image)
                self._validate_prediction_result(results)
                response = {
                    "success": True,
                    "frame_id": frame_id,
                    "detections": self._format_detections(results),
                    "inference_time": results.get("inference_time", 0),
                }
                response.update(self._backend_response_metadata())
                yield response
            except Exception as exc:
                logger.exception("gRPC stream inference failed for frame %r: %s", frame_id, exc)
                yield {
                    "success": False,
                    "frame_id": frame_id,
                    "error": "inference failed",
                }

    @staticmethod
    def _request_error_types() -> tuple[type[BaseException], ...]:
        return (OSError, TypeError, ValueError, Image.DecompressionBombError)

    def _decode_request_image(self, image_data: Any) -> Image.Image:
        return decode_image_payload(
            image_data,
            max_image_bytes=self.max_image_bytes,
            max_image_pixels=self.max_image_pixels,
        )

    @staticmethod
    def _validate_prediction_result(results: Any) -> None:
        if not isinstance(results, Mapping):
            raise RuntimeError("model returned an invalid prediction result")

    def _ensure_open(self) -> None:
        if self._closed or self.model is None:
            raise RuntimeError("model service is closed")

    @staticmethod
    def _rpc_error(context: Any, status_code: grpc.StatusCode, message: str) -> Dict[str, Any]:
        set_code = getattr(context, "set_code", None)
        set_details = getattr(context, "set_details", None)
        if callable(set_code):
            set_code(status_code)
        if callable(set_details):
            set_details(message)
        return {"success": False, "error": message}

    def close(self) -> None:
        with self._inference_lock:
            if self._closed:
                return
            self._closed = True
            model = self.model
            self.model = None
            targets = (model, getattr(model, "model", None))
            visited: set[int] = set()
            for target in targets:
                if target is None or id(target) in visited:
                    continue
                visited.add(id(target))
                close = getattr(target, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        logger.exception("Failed to close gRPC model resource")

    def _format_detections(self, results: Mapping[str, Any]) -> List[Dict[str, Any]]:
        boxes = results.get("boxes")
        if boxes is None:
            return []

        scores = results.get("scores", [])
        class_ids = results.get("class_ids", [])
        class_names = results.get("class_names", [])
        detections = []
        for index in range(len(boxes)):
            box = boxes[index]
            bbox = box.tolist() if hasattr(box, "tolist") else list(box)
            detection = {
                "bbox": bbox,
                "confidence": float(self._value_at(scores, index, 0.0)),
                "class_id": int(self._value_at(class_ids, index, 0)),
                "class_name": str(self._value_at(class_names, index, "unknown")),
            }
            detections.append(detection)
        return detections

    @staticmethod
    def _value_at(values: Any, index: int, default: Any) -> Any:
        try:
            return values[index]
        except (IndexError, KeyError, TypeError):
            return default


def register_model_service(server: grpc.Server, servicer: ModelServicer) -> None:
    """Register the generic JSON model service on a gRPC server."""
    method_handlers = {
        GRPC_PREDICT_METHOD: grpc.unary_unary_rpc_method_handler(
            servicer.Predict,
            request_deserializer=_deserialize_predict_request,
            response_serializer=_serialize_json_response,
        ),
        GRPC_PREDICT_BATCH_METHOD: grpc.unary_unary_rpc_method_handler(
            servicer.PredictBatch,
            request_deserializer=_deserialize_batch_request,
            response_serializer=_serialize_json_response,
        ),
        GRPC_STREAM_PREDICT_METHOD: grpc.stream_stream_rpc_method_handler(
            servicer.StreamPredict,
            request_deserializer=_deserialize_predict_request,
            response_serializer=_serialize_json_response,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(GRPC_MODEL_SERVICE_NAME, method_handlers)
    server.add_generic_rpc_handlers((generic_handler,))


def serve(
    model_path: Optional[str] = None,
    port: Optional[int] = None,
    max_workers: Optional[int] = None,
    device: Optional[str] = None,
    *,
    bind_host: Optional[str] = None,
    max_batch_size: Optional[int] = None,
    config_manager: Any = None,
    stop_event: Any = None,
):
    """Run the gRPC service until termination or an optional stop event."""
    cfg = config_manager or get_config_manager()
    server_config = resolve_grpc_server_config(
        config_manager=cfg,
        model_path=model_path,
        bind_host=bind_host,
        port=port,
        max_workers=max_workers,
        max_batch_size=max_batch_size,
        device=device,
    )
    executor = futures.ThreadPoolExecutor(max_workers=server_config.max_workers)
    server = None
    servicer = None
    started = False

    try:
        server = grpc.server(
            executor,
            options=(
                ("grpc.max_receive_message_length", server_config.max_receive_message_bytes),
                ("grpc.max_send_message_length", server_config.max_send_message_bytes),
            ),
        )
        servicer = ModelServicer(
            model_path,
            device=server_config.device,
            max_batch_size=server_config.max_batch_size,
            max_image_bytes=server_config.max_receive_message_bytes,
            max_image_pixels=server_config.max_image_pixels,
            config_manager=cfg,
        )
        register_model_service(server, servicer)

        bind_address = f"{server_config.bind_host}:{server_config.port}"
        bound_port = server.add_insecure_port(bind_address)
        if bound_port == 0:
            raise OSError(f"Unable to bind gRPC server to {bind_address}")
        server.start()
        started = True

        logger.info("gRPC server started")
        logger.info("  bind address: %s", bind_address)
        logger.info("  workers: %s", server_config.max_workers)
        logger.info("  device: %s", server_config.device)

        if stop_event is None:
            server.wait_for_termination()
        else:
            stop_poll_interval = _resolve_stop_poll_interval(cfg)
            while not stop_event.is_set():
                if server.wait_for_termination(timeout=stop_poll_interval):
                    return
            logger.info("gRPC server stop event received")
    except KeyboardInterrupt:
        logger.info("gRPC server shutting down")
    finally:
        try:
            if server is not None and started:
                stop_result = server.stop(server_config.shutdown_grace_sec)
                wait = getattr(stop_result, "wait", None)
                if callable(wait):
                    wait()
                logger.info("gRPC server stopped")
        finally:
            try:
                close_servicer = getattr(servicer, "close", None)
                if callable(close_servicer):
                    close_servicer()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    serve()
