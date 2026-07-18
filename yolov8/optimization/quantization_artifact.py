"""Validation helpers for ONNX quantization artifacts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


QuantizationMode = Literal["dynamic", "static"]

_DYNAMIC_QUANTIZATION_OPS = frozenset(
    {
        "ConvInteger",
        "DynamicQuantizeLinear",
        "MatMulInteger",
        "QLinearConv",
        "QLinearMatMul",
    }
)


@dataclass(frozen=True)
class QuantizedOnnxArtifact:
    """Validated ONNX quantization metadata."""

    path: Path
    mode: QuantizationMode
    node_counts: dict[str, int]

    @property
    def quantized_node_count(self) -> int:
        if self.mode == "static":
            return self.node_counts.get("QuantizeLinear", 0)
        return sum(
            self.node_counts.get(op_type, 0)
            for op_type in _DYNAMIC_QUANTIZATION_OPS
        )


def validate_quantized_onnx_artifact(
    path: str | Path,
    *,
    mode: QuantizationMode,
) -> QuantizedOnnxArtifact:
    """Validate that an ONNX file contains real operators for its quantization mode."""
    if mode not in {"dynamic", "static"}:
        raise ValueError(f"unsupported ONNX quantization mode: {mode}")

    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise RuntimeError(f"量化器未生成 ONNX 产物: {artifact_path}")

    try:
        import onnx

        model = onnx.load(str(artifact_path))
        onnx.checker.check_model(model)
    except ImportError as exc:
        raise RuntimeError("验证量化产物需要安装 onnx") from exc
    except Exception as exc:
        raise RuntimeError(f"量化 ONNX 产物无效: {artifact_path}") from exc

    counts = Counter(node.op_type for node in model.graph.node)
    if mode == "static":
        if not counts["QuantizeLinear"] or not counts["DequantizeLinear"]:
            raise RuntimeError("静态 INT8 产物不包含完整的 QDQ 量化节点")
    elif not any(counts[op_type] for op_type in _DYNAMIC_QUANTIZATION_OPS):
        raise RuntimeError("动态 INT8 未量化任何受支持的 ONNX 算子")

    return QuantizedOnnxArtifact(
        path=artifact_path,
        mode=mode,
        node_counts=dict(counts),
    )


__all__ = [
    "QuantizationMode",
    "QuantizedOnnxArtifact",
    "validate_quantized_onnx_artifact",
]
