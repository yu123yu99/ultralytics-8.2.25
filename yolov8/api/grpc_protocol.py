"""Generic JSON wire protocol for the gRPC model service."""

from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping

GRPC_MODEL_SERVICE_NAME = "yolov8.ModelService"
GRPC_PREDICT_METHOD = "Predict"
GRPC_PREDICT_BATCH_METHOD = "PredictBatch"
GRPC_STREAM_PREDICT_METHOD = "StreamPredict"


def json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def serialize_json_response(response: Mapping[str, Any]) -> bytes:
    return json.dumps(response, ensure_ascii=False, default=json_default).encode("utf-8")


def decode_image_field(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        try:
            return base64.b64decode(value.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error) as exc:
            raise ValueError("image payload must be valid base64") from exc
    raise ValueError("image payload must be raw bytes or a base64 string")


def load_json_payload(payload: bytes) -> Dict[str, Any]:
    if not payload:
        return {}
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return {"image_data": payload}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        if text.lstrip().startswith(("{", "[")):
            raise ValueError("gRPC JSON payload is invalid") from exc
        return {"image_data": payload}
    if not isinstance(decoded, dict):
        raise ValueError("gRPC JSON payload must be an object")
    return decoded


def deserialize_predict_request(payload: bytes) -> SimpleNamespace:
    data = load_json_payload(payload)
    frame_id = data.get("frame_id", "")
    if not isinstance(frame_id, str):
        raise ValueError("frame_id must be a string")
    return SimpleNamespace(
        image_data=decode_image_field(data.get("image_data", b"")),
        frame_id=frame_id,
    )


def deserialize_batch_request(payload: bytes) -> SimpleNamespace:
    data = load_json_payload(payload)
    images = data.get("images", [])
    if not isinstance(images, list):
        raise ValueError("images must be a list")
    return SimpleNamespace(images=[decode_image_field(image) for image in images])


__all__ = [
    "GRPC_MODEL_SERVICE_NAME",
    "GRPC_PREDICT_BATCH_METHOD",
    "GRPC_PREDICT_METHOD",
    "GRPC_STREAM_PREDICT_METHOD",
    "decode_image_field",
    "deserialize_batch_request",
    "deserialize_predict_request",
    "json_default",
    "load_json_payload",
    "serialize_json_response",
]
