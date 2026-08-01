"""TensorRT engine structure and loadability validation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TensorRTValidationSettings:
    """Config-backed acceptance thresholds for TensorRT engines."""

    minimum_engine_bytes: int
    minimum_inputs: int
    minimum_outputs: int


@dataclass(frozen=True)
class TensorRTTensorContract:
    """One TensorRT input or output tensor exposed by an engine."""

    name: str
    mode: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class TensorRTEngineValidationResult:
    """Validated TensorRT engine metadata."""

    engine_path: Path
    engine_size_bytes: int
    serialized_size_bytes: int
    runtime_version: str
    input_count: int
    output_count: int
    dynamic_input_count: int
    context_created: bool
    metadata_present: bool
    tensors: tuple[TensorRTTensorContract, ...]


def _read_config_value(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return None
            value = value[part]
        return value
    if config is None or not hasattr(config, "get"):
        return None
    try:
        return config.get(key, None)
    except TypeError:
        return config.get(key)


def _required_positive_int(config: Any, key: str) -> int:
    value = _read_config_value(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"TensorRT validation config must be a positive integer: {key}")
    return value


def load_tensorrt_validation_settings(config: Any) -> TensorRTValidationSettings:
    """Load TensorRT validation thresholds from the unified configuration layer."""

    prefix = "optimization.tensorrt_validation"
    return TensorRTValidationSettings(
        minimum_engine_bytes=_required_positive_int(
            config, f"{prefix}.minimum_engine_bytes"
        ),
        minimum_inputs=_required_positive_int(config, f"{prefix}.minimum_inputs"),
        minimum_outputs=_required_positive_int(config, f"{prefix}.minimum_outputs"),
    )


def _shape_tuple(shape: Any) -> tuple[int, ...]:
    try:
        return tuple(int(dimension) for dimension in shape)
    except TypeError as exc:
        raise RuntimeError(f"TensorRT tensor shape is not iterable: {shape}") from exc


def _read_serialized_engine(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Read a raw engine or unwrap Ultralytics length-prefixed JSON metadata."""

    file_payload = path.read_bytes()
    if len(file_payload) < 4:
        return file_payload, {}

    metadata_length = int.from_bytes(
        file_payload[:4], byteorder="little", signed=True
    )
    if metadata_length <= 0 or metadata_length > len(file_payload) - 4:
        return file_payload, {}

    metadata_end = 4 + metadata_length
    try:
        metadata = json.loads(file_payload[4:metadata_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return file_payload, {}
    if not isinstance(metadata, dict):
        raise RuntimeError("TensorRT engine metadata must be a JSON object")

    serialized_engine = file_payload[metadata_end:]
    if not serialized_engine:
        raise RuntimeError("TensorRT engine metadata is not followed by serialized data")
    return serialized_engine, metadata


def read_tensorrt_engine_metadata(engine_path: str | Path) -> dict[str, Any]:
    """Read embedded Ultralytics metadata without loading the TensorRT runtime."""

    path = Path(engine_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"TensorRT engine does not exist: {path}")
    _serialized_engine, metadata = _read_serialized_engine(path)
    return metadata


def _collect_tensor_contracts(engine: Any, trt: Any) -> tuple[TensorRTTensorContract, ...]:
    contracts: list[TensorRTTensorContract] = []
    if hasattr(engine, "num_io_tensors") and hasattr(engine, "get_tensor_name"):
        for index in range(int(engine.num_io_tensors)):
            name = str(engine.get_tensor_name(index))
            tensor_mode = engine.get_tensor_mode(name)
            if tensor_mode == trt.TensorIOMode.INPUT:
                mode = "input"
            elif tensor_mode == trt.TensorIOMode.OUTPUT:
                mode = "output"
            else:
                raise RuntimeError(f"TensorRT engine exposes an unknown tensor mode: {name}")
            contracts.append(
                TensorRTTensorContract(
                    name=name,
                    mode=mode,
                    dtype=str(engine.get_tensor_dtype(name)),
                    shape=_shape_tuple(engine.get_tensor_shape(name)),
                )
            )
        return tuple(contracts)

    if not hasattr(engine, "num_bindings"):
        raise RuntimeError("TensorRT engine does not expose I/O tensor or binding metadata")
    for index in range(int(engine.num_bindings)):
        name = str(engine.get_binding_name(index))
        contracts.append(
            TensorRTTensorContract(
                name=name,
                mode="input" if engine.binding_is_input(index) else "output",
                dtype=str(engine.get_binding_dtype(index)),
                shape=_shape_tuple(engine.get_binding_shape(index)),
            )
        )
    return tuple(contracts)


def validate_tensorrt_engine(
    engine_path: str | Path,
    settings: TensorRTValidationSettings,
) -> TensorRTEngineValidationResult:
    """Deserialize an engine and verify its execution and I/O contracts."""

    path = Path(engine_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"TensorRT engine does not exist: {path}")
    engine_size = path.stat().st_size
    serialized_engine, metadata = _read_serialized_engine(path)
    if len(serialized_engine) < settings.minimum_engine_bytes:
        raise RuntimeError(
            "TensorRT engine is smaller than the configured validation threshold: "
            f"{len(serialized_engine)} < {settings.minimum_engine_bytes} bytes"
        )

    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError("TensorRT runtime is not installed") from exc

    try:
        trt_logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(trt_logger)
        dla = metadata.get("dla")
        if dla is not None:
            runtime.DLA_core = int(dla)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
    except Exception as exc:
        raise RuntimeError(f"TensorRT engine deserialization failed: {path}") from exc
    if engine is None:
        raise RuntimeError(f"TensorRT engine deserialization returned no engine: {path}")

    contracts = _collect_tensor_contracts(engine, trt)
    names = [tensor.name for tensor in contracts]
    if not names or len(names) != len(set(names)) or any(not name for name in names):
        raise RuntimeError("TensorRT engine exposes missing or duplicate tensor names")

    input_contracts = tuple(tensor for tensor in contracts if tensor.mode == "input")
    output_contracts = tuple(tensor for tensor in contracts if tensor.mode == "output")
    if len(input_contracts) < settings.minimum_inputs:
        raise RuntimeError(
            "TensorRT engine input count is below the configured threshold: "
            f"{len(input_contracts)} < {settings.minimum_inputs}"
        )
    if len(output_contracts) < settings.minimum_outputs:
        raise RuntimeError(
            "TensorRT engine output count is below the configured threshold: "
            f"{len(output_contracts)} < {settings.minimum_outputs}"
        )

    try:
        context = engine.create_execution_context()
    except Exception as exc:
        raise RuntimeError("TensorRT engine execution context creation failed") from exc
    if context is None:
        raise RuntimeError("TensorRT engine execution context creation returned no context")

    dynamic_input_count = sum(
        any(dimension < 0 for dimension in tensor.shape) for tensor in input_contracts
    )
    return TensorRTEngineValidationResult(
        engine_path=path,
        engine_size_bytes=engine_size,
        serialized_size_bytes=len(serialized_engine),
        runtime_version=str(getattr(trt, "__version__", "unknown")),
        input_count=len(input_contracts),
        output_count=len(output_contracts),
        dynamic_input_count=dynamic_input_count,
        context_created=True,
        metadata_present=bool(metadata),
        tensors=contracts,
    )


__all__ = [
    "TensorRTEngineValidationResult",
    "TensorRTTensorContract",
    "TensorRTValidationSettings",
    "load_tensorrt_validation_settings",
    "read_tensorrt_engine_metadata",
    "validate_tensorrt_engine",
]
