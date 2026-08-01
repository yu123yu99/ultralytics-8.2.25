"""Read-only model artifact contract inspection and compatibility checks."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from yolov8.deployment.tensorrt_validation import read_tensorrt_engine_metadata


DETECTION_TASK = "detect"
_ARTIFACT_FORMATS = {
    ".engine": "tensorrt",
    ".onnx": "onnx",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".xml": "openvino",
}
_PRECISION_BY_ONNX_TYPE = {
    "DOUBLE": "fp64",
    "FLOAT": "fp32",
    "FLOAT16": "fp16",
    "BFLOAT16": "bf16",
    "INT8": "int8",
    "UINT8": "uint8",
}
_PYTORCH_TASK_GLOBAL_SUFFIXES = {
    ".ClassificationModel": "classify",
    ".DetectionModel": DETECTION_TASK,
    ".OBBModel": "obb",
    ".PoseModel": "pose",
    ".SegmentationModel": "segment",
}


@dataclass(frozen=True)
class ModelArtifactContract:
    """Backend-neutral metadata that affects inference compatibility."""

    path: Path
    backend: str
    task: str | None = None
    input_shape: tuple[int | str | None, ...] | None = None
    input_size: tuple[int, int] | None = None
    dynamic_input: bool | None = None
    class_names: tuple[str, ...] | None = None
    precision: str | None = None
    metadata_source: str | None = None
    declaration_issues: tuple[str, ...] = ()

    @property
    def class_count(self) -> int | None:
        return len(self.class_names) if self.class_names is not None else None


@dataclass(frozen=True)
class ArtifactCompatibilityReport:
    """Compatibility result for one artifact or a related artifact set."""

    compatible: bool
    issues: tuple[str, ...]


def _parse_literal(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def normalize_input_size(value: Any) -> tuple[int, int] | None:
    """Normalize an image-size declaration to ``(height, width)``."""

    parsed = _parse_literal(value)
    scalar = _positive_int(parsed)
    if scalar is not None:
        return scalar, scalar
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return None
    dimensions = tuple(_positive_int(item) for item in parsed)
    if len(dimensions) == 1 and dimensions[0] is not None:
        return dimensions[0], dimensions[0]
    if len(dimensions) >= 2 and all(item is not None for item in dimensions[-2:]):
        return dimensions[-2], dimensions[-1]  # type: ignore[return-value]
    return None


def _normalize_class_names(value: Any) -> tuple[str, ...] | None:
    parsed = _parse_literal(value)
    if isinstance(parsed, Mapping):
        indexed: list[tuple[int, str]] = []
        for key, name in parsed.items():
            index = _positive_int(key)
            if str(key) == "0":
                index = 0
            if index is None:
                return None
            indexed.append((index, str(name)))
        indexed.sort(key=lambda item: item[0])
        if [item[0] for item in indexed] != list(range(len(indexed))):
            return None
        return tuple(item[1] for item in indexed)
    if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes)):
        return tuple(str(name) for name in parsed)
    return None


def _normalize_task(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().casefold()


def _metadata_precision(metadata: Mapping[str, Any], fallback: str | None) -> str | None:
    args = _parse_literal(metadata.get("args"))
    if isinstance(args, Mapping):
        if args.get("int8") is True:
            return "int8"
        if args.get("half") is True:
            return "fp16"
    return fallback


def _metadata_dynamic_input(metadata: Mapping[str, Any]) -> bool | None:
    args = _parse_literal(metadata.get("args"))
    if not isinstance(args, Mapping):
        return None
    dynamic = args.get("dynamic")
    return dynamic if isinstance(dynamic, bool) else None


def _metadata_input_shape(
    metadata: Mapping[str, Any],
) -> tuple[int | str | None, ...] | None:
    image_size = normalize_input_size(metadata.get("imgsz"))
    batch = _positive_int(metadata.get("batch"))
    channels = _positive_int(metadata.get("channels"))
    if image_size is None:
        return None
    return batch, channels, image_size[0], image_size[1]


def _contract_from_metadata(
    path: Path,
    backend: str,
    metadata: Mapping[str, Any],
    *,
    metadata_source: str,
    input_shape: tuple[int | str | None, ...] | None = None,
    input_size: tuple[int, int] | None = None,
    dynamic_input: bool | None = None,
    precision: str | None = None,
    declaration_issues: tuple[str, ...] = (),
) -> ModelArtifactContract:
    declared_size = normalize_input_size(metadata.get("imgsz"))
    return ModelArtifactContract(
        path=path,
        backend=backend,
        task=_normalize_task(metadata.get("task")),
        input_shape=input_shape or _metadata_input_shape(metadata),
        input_size=input_size or declared_size,
        dynamic_input=(
            _metadata_dynamic_input(metadata)
            if dynamic_input is None
            else dynamic_input
        ),
        class_names=_normalize_class_names(metadata.get("names")),
        precision=_metadata_precision(metadata, precision),
        metadata_source=metadata_source,
        declaration_issues=declaration_issues,
    )


def _inspect_onnx(path: Path) -> ModelArtifactContract:
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("ONNX metadata inspection requires the onnx package") from exc

    model = onnx.load_model(str(path), load_external_data=False)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    inputs = [
        value for value in model.graph.input if value.name not in initializer_names
    ]
    input_shape: tuple[int | str | None, ...] | None = None
    graph_size: tuple[int, int] | None = None
    dynamic_input: bool | None = None
    precision: str | None = None
    if inputs:
        tensor_type = inputs[0].type.tensor_type
        dimensions: list[int | str | None] = []
        for dimension in tensor_type.shape.dim:
            if dimension.HasField("dim_value") and dimension.dim_value > 0:
                dimensions.append(int(dimension.dim_value))
            elif dimension.dim_param:
                dimensions.append(str(dimension.dim_param))
            else:
                dimensions.append(None)
        input_shape = tuple(dimensions)
        graph_size = normalize_input_size(input_shape[-2:])
        dynamic_input = any(
            not isinstance(dimension, int) for dimension in input_shape
        )
        type_name = onnx.TensorProto.DataType.Name(tensor_type.elem_type)
        precision = _PRECISION_BY_ONNX_TYPE.get(type_name, type_name.casefold())

    metadata = {item.key: item.value for item in model.metadata_props}
    declared_size = normalize_input_size(metadata.get("imgsz"))
    declaration_issues: list[str] = []
    if graph_size and declared_size and graph_size != declared_size:
        declaration_issues.append(
            "ONNX 图输入尺寸与 metadata.imgsz 不一致: "
            f"{_format_size(graph_size)} != {_format_size(declared_size)}"
        )
    return _contract_from_metadata(
        path,
        "onnx",
        metadata,
        metadata_source="onnx.metadata_props",
        input_shape=input_shape,
        input_size=graph_size or declared_size,
        dynamic_input=dynamic_input,
        precision=precision,
        declaration_issues=tuple(declaration_issues),
    )


def _read_openvino_metadata(path: Path) -> tuple[Path, dict[str, Any]]:
    directory = path if path.is_dir() else path.parent
    metadata_path = directory / "metadata.yaml"
    if not metadata_path.is_file():
        raise RuntimeError(f"OpenVINO metadata.yaml does not exist: {metadata_path}")
    payload = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise RuntimeError("OpenVINO metadata.yaml root must be a mapping")
    return metadata_path, payload


def _inspect_openvino(path: Path) -> ModelArtifactContract:
    metadata_path, metadata = _read_openvino_metadata(path)
    return _contract_from_metadata(
        path,
        "openvino",
        metadata,
        metadata_source=str(metadata_path),
    )


def _inspect_tensorrt(path: Path) -> ModelArtifactContract:
    metadata = read_tensorrt_engine_metadata(path)
    if not metadata:
        return ModelArtifactContract(
            path=path,
            backend="tensorrt",
            declaration_issues=("TensorRT 产物缺少可读的嵌入元数据",),
        )
    return _contract_from_metadata(
        path,
        "tensorrt",
        metadata,
        metadata_source="engine.length_prefixed_json",
    )


def _inspect_pytorch(path: Path) -> ModelArtifactContract:
    """Infer the task through PyTorch's non-executing checkpoint global scan."""

    try:
        import torch
    except ImportError:
        return ModelArtifactContract(path=path, backend="pytorch")
    scanner = getattr(torch.serialization, "get_unsafe_globals_in_checkpoint", None)
    if scanner is None:
        return ModelArtifactContract(path=path, backend="pytorch")
    try:
        global_names = tuple(str(name) for name in scanner(path))
    except Exception:
        return ModelArtifactContract(path=path, backend="pytorch")

    task = next(
        (
            task_name
            for suffix, task_name in _PYTORCH_TASK_GLOBAL_SUFFIXES.items()
            if any(name.endswith(suffix) for name in global_names)
        ),
        None,
    )
    return ModelArtifactContract(
        path=path,
        backend="pytorch",
        task=task,
        metadata_source="torch.serialization.global_scan",
    )


def inspect_model_artifact(artifact_path: str | Path) -> ModelArtifactContract:
    """Inspect one artifact without loading model weights or starting inference."""

    path = Path(artifact_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Model artifact does not exist: {path}")
    if path.is_dir():
        return _inspect_openvino(path)
    backend = _ARTIFACT_FORMATS.get(path.suffix.casefold())
    if backend == "onnx":
        return _inspect_onnx(path)
    if backend == "openvino":
        return _inspect_openvino(path)
    if backend == "tensorrt":
        return _inspect_tensorrt(path)
    if backend == "pytorch":
        return _inspect_pytorch(path)
    raise ValueError(f"Unsupported model artifact format: {path.suffix or '<none>'}")


def compare_artifact_contract(
    contract: ModelArtifactContract,
    *,
    expected_task: str | None = None,
    expected_input_size: Any = None,
) -> ArtifactCompatibilityReport:
    """Compare one artifact with the inference API's expected contract."""

    issues = list(contract.declaration_issues)
    normalized_task = _normalize_task(expected_task)
    if normalized_task and contract.task and contract.task != normalized_task:
        issues.append(
            f"任务不一致: artifact={contract.task}, expected={normalized_task}"
        )
    normalized_size = normalize_input_size(expected_input_size)
    if (
        normalized_size
        and contract.input_size
        and contract.dynamic_input is not True
        and contract.input_size != normalized_size
    ):
        issues.append(
            "输入尺寸不一致: "
            f"artifact={_format_size(contract.input_size)}, "
            f"expected={_format_size(normalized_size)}"
        )
    return ArtifactCompatibilityReport(compatible=not issues, issues=tuple(issues))


def compare_artifact_contracts(
    contracts: Sequence[ModelArtifactContract],
) -> ArtifactCompatibilityReport:
    """Compare task, input size, and class schema across related artifacts."""

    issues: list[str] = []
    issues.extend(
        f"{contract.path.name}: {issue}"
        for contract in contracts
        for issue in contract.declaration_issues
    )
    _append_field_mismatch(
        issues,
        "任务",
        contracts,
        lambda contract: contract.task,
        str,
    )
    _append_field_mismatch(
        issues,
        "输入尺寸",
        contracts,
        lambda contract: contract.input_size,
        _format_size,
    )
    _append_field_mismatch(
        issues,
        "类别定义",
        contracts,
        lambda contract: contract.class_names,
        lambda value: f"{len(value)} classes",
    )
    return ArtifactCompatibilityReport(compatible=not issues, issues=tuple(issues))


def _append_field_mismatch(
    issues: list[str],
    label: str,
    contracts: Sequence[ModelArtifactContract],
    getter: Any,
    formatter: Any,
) -> None:
    declared = [(contract.path.name, getter(contract)) for contract in contracts]
    declared = [(name, value) for name, value in declared if value is not None]
    if len({value for _name, value in declared}) <= 1:
        return
    detail = ", ".join(f"{name}={formatter(value)}" for name, value in declared)
    issues.append(f"{label}不一致: {detail}")


def _format_size(value: tuple[int, int]) -> str:
    return f"{value[0]}x{value[1]}"


def summarize_artifact_contract(contract: ModelArtifactContract) -> str:
    """Render a compact human-readable contract summary."""

    parts = [contract.backend]
    if contract.task:
        parts.append(f"task={contract.task}")
    if contract.input_shape:
        shape = "x".join("?" if item is None else str(item) for item in contract.input_shape)
        parts.append(f"input={shape}")
    elif contract.input_size:
        parts.append(f"input={_format_size(contract.input_size)}")
    if contract.class_count is not None:
        parts.append(f"classes={contract.class_count}")
    if contract.precision:
        parts.append(f"precision={contract.precision}")
    if contract.dynamic_input is not None:
        parts.append(f"dynamic={str(contract.dynamic_input).lower()}")
    if contract.metadata_source:
        parts.append(f"metadata={contract.metadata_source}")
    return " | ".join(parts)


__all__ = [
    "ArtifactCompatibilityReport",
    "DETECTION_TASK",
    "ModelArtifactContract",
    "compare_artifact_contract",
    "compare_artifact_contracts",
    "inspect_model_artifact",
    "normalize_input_size",
    "summarize_artifact_contract",
]
