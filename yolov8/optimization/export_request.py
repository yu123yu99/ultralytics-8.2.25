"""Validation and option mapping for user-initiated model exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPPORTED_EXPORT_FORMATS = ("onnx", "engine", "openvino")
_FORMAT_ALIASES = {"tensorrt": "engine"}
_PRECISION_CAPABILITIES = {
    "onnx": frozenset({"fp16"}),
    "engine": frozenset({"int8", "fp16"}),
    "openvino": frozenset({"fp16"}),
    "torchscript": frozenset({"fp16"}),
}


def normalize_export_format(export_format: str) -> str:
    """Return the canonical backend format or reject an unsupported value."""
    normalized = str(export_format).strip().lower()
    normalized = _FORMAT_ALIASES.get(normalized, normalized)
    if normalized not in _PRECISION_CAPABILITIES:
        supported = ", ".join(sorted(_PRECISION_CAPABILITIES))
        raise ValueError(f"不支持的导出格式: {export_format!r}；可选格式: {supported}")
    return normalized


def precision_capabilities(export_format: str) -> frozenset[str]:
    """Return precision switches implemented by the selected exporter."""
    return _PRECISION_CAPABILITIES[normalize_export_format(export_format)]


@dataclass(frozen=True)
class ModelExportRequest:
    """Validated source model and precision options for a single export."""

    model_path: Path
    export_format: str
    int8: bool = False
    fp16: bool = False

    @classmethod
    def create(
        cls,
        model_path: str | Path,
        *,
        export_format: str,
        int8: bool = False,
        fp16: bool = False,
    ) -> "ModelExportRequest":
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"待优化模型不存在或不是文件: {path}")
        if path.suffix.lower() != ".pt":
            raise ValueError(f"当前优化导出仅支持 PyTorch .pt 源模型: {path}")

        normalized_format = normalize_export_format(export_format)
        capabilities = precision_capabilities(normalized_format)
        if int8 and "int8" not in capabilities:
            raise ValueError(
                f"{normalized_format} 导出暂不支持 INT8；请选择 TensorRT engine 格式"
            )
        if fp16 and "fp16" not in capabilities:
            raise ValueError(f"{normalized_format} 导出不支持 FP16")
        if int8 and fp16:
            raise ValueError("INT8 与 FP16 是互斥精度模式，请仅选择一种")

        return cls(
            model_path=path.resolve(),
            export_format=normalized_format,
            int8=bool(int8),
            fp16=bool(fp16),
        )

    def optimizer_kwargs(self) -> dict[str, Any]:
        """Map UI precision names onto the concrete exporter contract."""
        if self.export_format == "engine":
            return {"int8": self.int8, "fp16": self.fp16}
        return {"half": self.fp16}


def validate_export_artifact(result: Any) -> Path:
    """Require the optimizer to return an existing file or runtime directory."""
    if not isinstance(result, (str, Path)):
        raise RuntimeError(f"模型优化未返回有效产物路径: {result!r}")
    artifact = Path(result).expanduser().resolve()
    if not artifact.exists() or not (artifact.is_file() or artifact.is_dir()):
        raise RuntimeError(f"模型优化未生成有效产物: {artifact}")
    return artifact


__all__ = [
    "ModelExportRequest",
    "SUPPORTED_EXPORT_FORMATS",
    "normalize_export_format",
    "precision_capabilities",
    "validate_export_artifact",
]
