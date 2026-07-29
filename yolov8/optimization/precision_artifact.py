"""Validation helpers for precision-specific export artifacts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class FP16TorchScriptArtifact:
    """Validated FP16 TorchScript metadata."""

    path: Path
    parameter_dtype_counts: dict[str, int]

    @property
    def fp16_parameter_count(self) -> int:
        return self.parameter_dtype_counts.get(str(torch.float16), 0)


def ensure_cuda_export_device(device_index: int) -> int:
    """Validate a single CUDA device for FP16 export."""
    if isinstance(device_index, bool) or not isinstance(device_index, int):
        raise ValueError("FP16 export device must be a CUDA device index")
    if device_index < 0:
        raise ValueError("FP16 export device index must not be negative")
    if not torch.cuda.is_available():
        raise RuntimeError("FP16 TorchScript export requires an available CUDA device")
    device_count = torch.cuda.device_count()
    if device_index >= device_count:
        raise RuntimeError(
            f"FP16 export device cuda:{device_index} is unavailable "
            f"(detected {device_count} CUDA device(s))"
        )
    return device_index


def validate_fp16_torchscript_artifact(
    path: str | Path,
) -> FP16TorchScriptArtifact:
    """Load a TorchScript artifact and prove its floating parameters are FP16."""
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise RuntimeError(f"FP16 导出器未生成 TorchScript 产物: {artifact_path}")

    try:
        script = torch.jit.load(str(artifact_path), map_location="cpu")
    except Exception as exc:
        raise RuntimeError(f"TorchScript 产物无法加载: {artifact_path}") from exc

    dtype_counts = Counter(
        str(parameter.dtype)
        for parameter in script.parameters()
        if parameter.is_floating_point()
    )
    if not dtype_counts:
        raise RuntimeError("TorchScript 产物不包含可验证的浮点参数")
    non_fp16 = {
        dtype: count
        for dtype, count in dtype_counts.items()
        if dtype != str(torch.float16)
    }
    if non_fp16:
        raise RuntimeError(
            f"TorchScript 后端未生成纯 FP16 参数，检测到: {non_fp16}"
        )

    return FP16TorchScriptArtifact(
        path=artifact_path,
        parameter_dtype_counts=dict(dtype_counts),
    )


__all__ = [
    "FP16TorchScriptArtifact",
    "ensure_cuda_export_device",
    "validate_fp16_torchscript_artifact",
]
