#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structural and runtime validation for exported PP-YOLOE ONNX models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True, slots=True)
class PpYoloeOnnxValidationResult:
    model_path: str
    model_size_bytes: int
    graph_node_count: int
    opset_version: int
    providers: tuple[str, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    output_dtypes: tuple[str, ...]
    output_element_count: int
    all_outputs_finite: bool
    reference_compared: bool
    parity_max_absolute_error: float


_ORT_NUMPY_DTYPES = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(int16)": "int16",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
    "tensor(bool)": "bool",
}


def _resolved_shape(name: str, dimensions: Sequence[object], image_size: int) -> tuple[int, ...]:
    resolved: list[int] = []
    rank = len(dimensions)
    is_image = "image" in name.lower() and rank >= 4
    for index, dimension in enumerate(dimensions):
        if isinstance(dimension, int) and dimension > 0:
            resolved.append(dimension)
        elif index == 0:
            resolved.append(1)
        elif is_image and index >= rank - 2:
            resolved.append(image_size)
        else:
            resolved.append(1)
    return tuple(resolved)


def _build_input(node_arg, *, image_size: int):
    import numpy as np

    dtype_name = _ORT_NUMPY_DTYPES.get(str(node_arg.type))
    if dtype_name is None:
        raise RuntimeError(f"Unsupported ONNX input type: {node_arg.name} ({node_arg.type})")
    dtype = np.dtype(dtype_name)
    shape = _resolved_shape(node_arg.name, node_arg.shape, image_size)
    normalized_name = node_arg.name.lower()

    if "scale_factor" in normalized_name:
        return np.ones(shape, dtype=dtype)
    if "im_shape" in normalized_name:
        return np.full(shape, image_size, dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        return np.zeros(shape, dtype=dtype)
    return np.zeros(shape, dtype=dtype)


def _compare_reference_outputs(
    outputs,
    reference_path: str | Path,
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> float:
    import numpy as np

    path = Path(reference_path).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(f"Paddle reference outputs do not exist: {path}")
    with np.load(path, allow_pickle=False) as payload:
        expected_keys = tuple(f"output_{index}" for index in range(len(outputs)))
        if tuple(payload.files) != expected_keys:
            raise RuntimeError("Paddle reference output count does not match the ONNX model")
        maximum_error = 0.0
        for key, actual in zip(expected_keys, outputs, strict=True):
            expected = np.asarray(payload[key])
            actual_array = np.asarray(actual)
            if expected.shape != actual_array.shape:
                raise RuntimeError(
                    f"Paddle/ONNX output shape mismatch for {key}: {expected.shape} != {actual_array.shape}"
                )
            if np.issubdtype(expected.dtype, np.floating) or np.issubdtype(actual_array.dtype, np.floating):
                if _looks_like_detection_rows(expected, actual_array):
                    difference = _compare_detection_rows(
                        actual_array,
                        expected,
                        relative_tolerance=float(relative_tolerance),
                        absolute_tolerance=float(absolute_tolerance),
                    )
                elif np.allclose(
                    actual_array,
                    expected,
                    rtol=float(relative_tolerance),
                    atol=float(absolute_tolerance),
                    equal_nan=False,
                ):
                    difference = (
                        float(np.max(np.abs(actual_array.astype("float64") - expected.astype("float64"))))
                        if actual_array.size
                        else 0.0
                    )
                else:
                    difference = float(np.max(np.abs(actual_array.astype("float64") - expected.astype("float64"))))
                    raise RuntimeError(
                        f"Paddle/ONNX output parity failed for {key}: max absolute error {difference}"
                    )
                maximum_error = max(maximum_error, difference)
            elif not np.array_equal(actual_array, expected):
                raise RuntimeError(f"Paddle/ONNX integer output parity failed for {key}")
        return maximum_error


def _looks_like_detection_rows(expected, actual) -> bool:
    import numpy as np

    if expected.ndim != 2 or actual.ndim != 2 or expected.shape[1] != 6:
        return False
    if not expected.size:
        return True
    return bool(
        np.allclose(expected[:, 0], np.rint(expected[:, 0]), rtol=0.0, atol=0.0)
        and np.allclose(actual[:, 0], np.rint(actual[:, 0]), rtol=0.0, atol=0.0)
    )


def _compare_detection_rows(
    actual,
    expected,
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> float:
    """Compare NMS detections as a set because tie ordering may differ by backend."""
    import numpy as np

    remaining = list(range(len(actual)))
    maximum_error = 0.0
    for expected_row in expected:
        expected_class = int(round(float(expected_row[0])))
        candidate_indices = [
            index for index in remaining if int(round(float(actual[index, 0]))) == expected_class
        ]
        if not candidate_indices:
            raise RuntimeError(f"Paddle/ONNX detection class count mismatch for class {expected_class}")
        candidates = actual[candidate_indices]
        close_mask = np.all(
            np.isclose(
                candidates,
                expected_row,
                rtol=float(relative_tolerance),
                atol=float(absolute_tolerance),
                equal_nan=False,
            ),
            axis=1,
        )
        if not bool(np.any(close_mask)):
            nearest_error = float(np.min(np.max(np.abs(candidates - expected_row), axis=1)))
            raise RuntimeError(
                f"Paddle/ONNX detection parity failed for class {expected_class}: "
                f"nearest max absolute error {nearest_error}"
            )
        close_indices = np.flatnonzero(close_mask)
        close_candidates = candidates[close_indices]
        normalized_error = np.max(
            np.abs(close_candidates - expected_row)
            / (float(absolute_tolerance) + float(relative_tolerance) * np.abs(expected_row) + 1e-12),
            axis=1,
        )
        selected_local = int(close_indices[int(np.argmin(normalized_error))])
        selected_index = candidate_indices[selected_local]
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(actual[selected_index].astype("float64") - expected_row.astype("float64")))),
        )
        remaining.remove(selected_index)
    if remaining:
        raise RuntimeError("ONNX Runtime returned unmatched detection rows")
    return maximum_error


def validate_ppyoloe_onnx(
    model_path: str | Path,
    *,
    image_size: int,
    minimum_model_bytes: int,
    providers: Sequence[str],
    reference_path: str | Path | None = None,
    parity_relative_tolerance: float = 0.0,
    parity_absolute_tolerance: float = 0.0,
) -> PpYoloeOnnxValidationResult:
    """Check the ONNX graph and execute one deterministic inference."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(f"PP-YOLOE ONNX model does not exist: {path}")
    model_size = path.stat().st_size
    if model_size < int(minimum_model_bytes):
        raise RuntimeError(
            f"PP-YOLOE ONNX model is unexpectedly small: {model_size} < {minimum_model_bytes} bytes"
        )

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    node_count = len(model.graph.node)
    if node_count < 1:
        raise RuntimeError("PP-YOLOE ONNX graph contains no executable nodes")

    requested_providers = tuple(str(item) for item in providers if str(item).strip())
    if not requested_providers:
        raise RuntimeError("At least one ONNX Runtime provider is required")
    available_providers = set(ort.get_available_providers())
    missing_providers = [item for item in requested_providers if item not in available_providers]
    if missing_providers:
        raise RuntimeError(f"ONNX Runtime providers are unavailable: {', '.join(missing_providers)}")

    session = ort.InferenceSession(str(path), providers=list(requested_providers))
    inputs = session.get_inputs()
    outputs_meta = session.get_outputs()
    if not inputs or not outputs_meta:
        raise RuntimeError("PP-YOLOE ONNX model must expose inputs and outputs")

    feed = {
        item.name: _build_input(item, image_size=int(image_size))
        for item in inputs
    }
    outputs = session.run(None, feed)
    if len(outputs) != len(outputs_meta):
        raise RuntimeError("ONNX Runtime output count does not match the model contract")

    output_arrays = tuple(np.asarray(item) for item in outputs)
    element_count = sum(int(item.size) for item in output_arrays)
    if element_count < 1:
        raise RuntimeError("PP-YOLOE ONNX inference returned no output elements")
    all_finite = all(bool(np.isfinite(item).all()) for item in output_arrays)
    if not all_finite:
        raise RuntimeError("PP-YOLOE ONNX inference returned NaN or infinite values")

    maximum_parity_error = 0.0
    reference_compared = reference_path is not None
    if reference_path is not None:
        maximum_parity_error = _compare_reference_outputs(
            output_arrays,
            reference_path,
            relative_tolerance=parity_relative_tolerance,
            absolute_tolerance=parity_absolute_tolerance,
        )

    opset_version = max(
        (int(item.version) for item in model.opset_import if item.domain in ("", "ai.onnx")),
        default=0,
    )
    return PpYoloeOnnxValidationResult(
        model_path=str(path),
        model_size_bytes=model_size,
        graph_node_count=node_count,
        opset_version=opset_version,
        providers=tuple(session.get_providers()),
        input_names=tuple(item.name for item in inputs),
        output_names=tuple(item.name for item in outputs_meta),
        output_shapes=tuple(tuple(int(value) for value in item.shape) for item in output_arrays),
        output_dtypes=tuple(str(item.dtype) for item in output_arrays),
        output_element_count=element_count,
        all_outputs_finite=all_finite,
        reference_compared=reference_compared,
        parity_max_absolute_error=maximum_parity_error,
    )


__all__ = ["PpYoloeOnnxValidationResult", "validate_ppyoloe_onnx"]
