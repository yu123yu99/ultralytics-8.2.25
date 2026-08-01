"""Packaged runtime diagnostics for CUDA-accelerated inference backends."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.system.onnxruntime_runtime import (
    prepare_onnxruntime_cuda_dependencies,
)


@dataclass(frozen=True)
class AcceleratedRuntimeDiagnosticRequest:
    """External models and device settings used by the packaged smoke test."""

    onnx_model: Path
    tensorrt_engine: Path
    report_path: Path
    device_index: int
    onnx_input_size: int
    tensorrt_input_size: int

    def validate(self) -> None:
        for label, path in (
            ("ONNX model", self.onnx_model),
            ("TensorRT engine", self.tensorrt_engine),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{label} does not exist: {path}")
        if self.device_index < 0:
            raise ValueError("CUDA device index must not be negative")
        if self.onnx_input_size < 1 or self.tensorrt_input_size < 1:
            raise ValueError("Diagnostic input sizes must be positive")


def _check_pytorch_cuda(request: AcceleratedRuntimeDiagnosticRequest) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is not available")
    if request.device_index >= torch.cuda.device_count():
        raise RuntimeError(
            "Requested CUDA device is outside the available device range: "
            f"{request.device_index} >= {torch.cuda.device_count()}"
        )

    device = torch.device("cuda", request.device_index)
    probe = torch.arange(16, dtype=torch.float32, device=device)
    result = float(probe.square().sum().item())
    torch.cuda.synchronize(device)
    return {
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "device_index": request.device_index,
        "device_name": torch.cuda.get_device_name(request.device_index),
        "probe_result": result,
    }


def _resolve_onnx_input_shape(input_metadata: Any, input_size: int) -> tuple[int, ...]:
    shape: list[int] = []
    for index, dimension in enumerate(input_metadata.shape):
        if isinstance(dimension, int) and dimension > 0:
            shape.append(dimension)
        elif len(input_metadata.shape) == 4:
            shape.append((1, 3, input_size, input_size)[index])
        else:
            shape.append(1)
    return tuple(shape)


def _check_onnxruntime_cuda(
    request: AcceleratedRuntimeDiagnosticRequest,
) -> dict[str, Any]:
    prepared_directories = prepare_onnxruntime_cuda_dependencies()

    import onnxruntime as ort

    available_providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available_providers:
        raise RuntimeError(
            "ONNX Runtime CUDA provider is unavailable: "
            f"{available_providers}"
        )

    session = ort.InferenceSession(
        str(request.onnx_model),
        providers=[
            ("CUDAExecutionProvider", {"device_id": request.device_index}),
            "CPUExecutionProvider",
        ],
    )
    active_providers = session.get_providers()
    if not active_providers or active_providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "ONNX Runtime did not activate CUDA as the primary provider: "
            f"{active_providers}"
        )

    input_metadata = session.get_inputs()[0]
    if input_metadata.type != "tensor(float)":
        raise RuntimeError(
            f"Unsupported ONNX diagnostic input type: {input_metadata.type}"
        )
    input_shape = _resolve_onnx_input_shape(
        input_metadata,
        request.onnx_input_size,
    )
    outputs = session.run(
        None,
        {input_metadata.name: np.zeros(input_shape, dtype=np.float32)},
    )
    return {
        "onnxruntime_version": str(ort.__version__),
        "available_providers": available_providers,
        "active_providers": active_providers,
        "prepared_dll_directories": list(prepared_directories),
        "input_shape": list(input_shape),
        "output_shapes": [list(output.shape) for output in outputs],
    }


def _check_tensorrt_inference(
    request: AcceleratedRuntimeDiagnosticRequest,
    *,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> dict[str, Any]:
    import tensorrt as trt

    frame = np.zeros(
        (request.tensorrt_input_size, request.tensorrt_input_size, 3),
        dtype=np.uint8,
    )
    runtime = load_raw_inference_runtime(
        str(request.tensorrt_engine),
        device=f"cuda:{request.device_index}",
        runtime_factory=runtime_factory,
    )
    try:
        results = runtime.predict(
            frame,
            imgsz=request.tensorrt_input_size,
            verbose=False,
        )
    finally:
        runtime.release()
    return {
        "tensorrt_version": str(trt.__version__),
        "result_batches": len(results),
        "detections": sum(len(result.boxes) for result in results),
    }


def _run_check(
    name: str,
    operation: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    try:
        details = operation()
    except Exception as exc:
        return {
            "name": name,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {"name": name, "passed": True, "details": details}


def run_accelerated_runtime_diagnostics(
    request: AcceleratedRuntimeDiagnosticRequest,
) -> dict[str, Any]:
    """Run independent packaged checks so one failure does not hide the others."""

    request.validate()
    checks = [
        _run_check("pytorch_cuda", lambda: _check_pytorch_cuda(request)),
        _run_check(
            "onnxruntime_cuda",
            lambda: _check_onnxruntime_cuda(request),
        ),
        _run_check(
            "tensorrt_inference",
            lambda: _check_tensorrt_inference(request),
        ),
    ]
    return {
        "schema_version": 1,
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }


def write_diagnostic_report(report_path: Path, payload: dict[str, Any]) -> None:
    """Atomically publish the diagnostic result for a no-console executable."""

    resolved = report_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    staging = resolved.with_name(f".{resolved.name}.tmp")
    staging.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(staging, resolved)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate packaged CUDA inference runtimes.",
    )
    parser.add_argument("--onnx-model", type=Path, required=True)
    parser.add_argument("--tensorrt-engine", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--onnx-input-size", type=int, required=True)
    parser.add_argument("--tensorrt-input-size", type=int, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    request = AcceleratedRuntimeDiagnosticRequest(
        onnx_model=args.onnx_model.expanduser().resolve(),
        tensorrt_engine=args.tensorrt_engine.expanduser().resolve(),
        report_path=args.report.expanduser().resolve(),
        device_index=args.device_index,
        onnx_input_size=args.onnx_input_size,
        tensorrt_input_size=args.tensorrt_input_size,
    )
    payload = run_accelerated_runtime_diagnostics(request)
    write_diagnostic_report(request.report_path, payload)
    return 0 if payload["passed"] else 1


__all__ = [
    "AcceleratedRuntimeDiagnosticRequest",
    "main",
    "run_accelerated_runtime_diagnostics",
    "write_diagnostic_report",
]
