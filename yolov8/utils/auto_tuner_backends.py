"""Real inference backend benchmarking for the automatic tuner."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import torch


_CONFIG_PREFIX = "optimization.auto_tuner"
_SUPPORTED_BACKENDS = frozenset({"pytorch", "onnx", "openvino", "tensorrt"})
_BACKEND_ALIASES = {"engine": "tensorrt", "torch": "pytorch", "pt": "pytorch"}
_EXPORT_FORMATS = {
    "onnx": "onnx",
    "openvino": "openvino",
    "tensorrt": "engine",
}


def _required(config: Any, name: str) -> Any:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"缺少自动调参配置: {key}")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是正整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是正整数") from exc
    if normalized <= 0 or normalized != value:
        raise ValueError(f"{name} 必须是正整数")
    return normalized


def _bounded_float(value: Any, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是 {minimum} 到 {maximum} 之间的有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} 必须是 {minimum} 到 {maximum} 之间的有限数值"
        ) from exc
    if not math.isfinite(normalized) or not minimum <= normalized <= maximum:
        raise ValueError(f"{name} 必须是 {minimum} 到 {maximum} 之间的有限数值")
    return normalized


def _required_bool(config: Any, name: str) -> bool:
    value = _required(config, name)
    if not isinstance(value, bool):
        raise ValueError(f"{_CONFIG_PREFIX}.{name} 必须是布尔值")
    return value


def _backend_list(config: Any, name: str) -> tuple[str, ...]:
    value = _required(config, name)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{_CONFIG_PREFIX}.{name} 必须是非空后端列表")
    return normalize_backends(value)


def normalize_backend(backend: Any) -> str:
    normalized = str(backend or "").strip().lower()
    normalized = _BACKEND_ALIASES.get(normalized, normalized)
    if normalized not in _SUPPORTED_BACKENDS:
        raise ValueError(f"不支持的推理后端: {backend}")
    return normalized


def normalize_backends(backends: Sequence[Any]) -> tuple[str, ...]:
    if isinstance(backends, (str, bytes)) or not backends:
        raise ValueError("backends 必须是非空后端序列")
    normalized = tuple(dict.fromkeys(normalize_backend(item) for item in backends))
    if not normalized:
        raise ValueError("backends 必须包含至少一个有效后端")
    return normalized


@dataclass(frozen=True)
class BackendBenchmarkSettings:
    benchmark_runs: int
    warmup_runs: int
    imgsz: int
    conf: float
    iou: float
    device: str
    cpu_backends: tuple[str, ...]
    gpu_backends: tuple[str, ...]
    export_if_missing: bool
    minimum_artifact_bytes: int
    onnx_opset: int
    onnx_dynamic: bool
    onnx_simplify: bool
    openvino_dynamic: bool
    openvino_half: bool
    tensorrt_half: bool
    tensorrt_workspace_gb: int

    @classmethod
    def from_config(cls, config: Any) -> "BackendBenchmarkSettings":
        device = str(_required(config, "device")).strip()
        if not device:
            raise ValueError(f"{_CONFIG_PREFIX}.device 不能为空")
        return cls(
            benchmark_runs=_positive_int(
                _required(config, "benchmark_runs"),
                "benchmark_runs",
            ),
            warmup_runs=_positive_int(
                _required(config, "warmup_runs"),
                "warmup_runs",
            ),
            imgsz=_positive_int(_required(config, "imgsz"), "imgsz"),
            conf=_bounded_float(_required(config, "conf"), "conf", 0.0, 1.0),
            iou=_bounded_float(_required(config, "iou"), "iou", 0.0, 1.0),
            device=device,
            cpu_backends=_backend_list(config, "cpu_backends"),
            gpu_backends=_backend_list(config, "gpu_backends"),
            export_if_missing=_required_bool(config, "export_if_missing"),
            minimum_artifact_bytes=_positive_int(
                _required(config, "minimum_artifact_bytes"),
                "minimum_artifact_bytes",
            ),
            onnx_opset=_positive_int(
                _required(config, "export.onnx_opset"),
                "onnx_opset",
            ),
            onnx_dynamic=_required_bool(config, "export.onnx_dynamic"),
            onnx_simplify=_required_bool(config, "export.onnx_simplify"),
            openvino_dynamic=_required_bool(config, "export.openvino_dynamic"),
            openvino_half=_required_bool(config, "export.openvino_half"),
            tensorrt_half=_required_bool(config, "export.tensorrt_half"),
            tensorrt_workspace_gb=_positive_int(
                _required(config, "export.tensorrt_workspace_gb"),
                "tensorrt_workspace_gb",
            ),
        )


@dataclass(frozen=True)
class BackendBenchmarkResult:
    backend: str
    artifact: str
    runs: int
    warmup_runs: int
    elapsed_seconds: float
    fps: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class InferenceBackendBenchmark:
    """Resolve a real backend artifact and measure completed predictions."""

    def __init__(
        self,
        settings: BackendBenchmarkSettings,
        *,
        model_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self._model_factory = (
            model_factory if model_factory is not None else self._default_model_factory
        )
        self._clock = clock if clock is not None else time.perf_counter

    def benchmark(
        self,
        model_path: str,
        test_image: str,
        backend: str,
        *,
        num_runs: int | None = None,
    ) -> BackendBenchmarkResult:
        normalized_backend = normalize_backend(backend)
        runs = (
            self.settings.benchmark_runs
            if num_runs is None
            else _positive_int(num_runs, "num_runs")
        )
        image_path = self._validate_image(test_image)
        artifact = self._resolve_artifact(Path(model_path), normalized_backend)
        model = self._model_factory(str(artifact))
        predict_kwargs = {
            "source": str(image_path),
            "imgsz": self.settings.imgsz,
            "conf": self.settings.conf,
            "iou": self.settings.iou,
            "device": self._resolved_device(),
            "save": False,
            "verbose": False,
        }

        for _ in range(self.settings.warmup_runs):
            self._predict_once(model, predict_kwargs)
        self._synchronize()
        started = self._clock()
        for _ in range(runs):
            self._predict_once(model, predict_kwargs)
        self._synchronize()
        elapsed = self._clock() - started
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("后端基准计时结果无效")
        return BackendBenchmarkResult(
            backend=normalized_backend,
            artifact=str(artifact),
            runs=runs,
            warmup_runs=self.settings.warmup_runs,
            elapsed_seconds=elapsed,
            fps=runs / elapsed,
        )

    def _resolve_artifact(self, model_path: Path, backend: str) -> Path:
        source = model_path.expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"模型文件不存在: {source}")
        if self._matches_backend(source, backend):
            return source
        if source.suffix.lower() != ".pt":
            raise ValueError(f"{backend} 后端不能从模型产物 {source.name} 导出")

        target = self._conventional_target(source, backend)
        if (
            target.exists()
            and self._matches_backend(target, backend)
            and target.stat().st_mtime >= source.stat().st_mtime
        ):
            return target
        if backend == "pytorch":
            return source
        if not self.settings.export_if_missing:
            raise FileNotFoundError(f"{backend} 后端产物不存在: {target}")

        exporter = self._model_factory(str(source))
        exported = exporter.export(**self._export_kwargs(backend))
        artifact = Path(str(exported)).expanduser().resolve()
        if not artifact.exists() or not self._matches_backend(artifact, backend):
            raise RuntimeError(f"{backend} 导出未生成有效后端产物: {artifact}")
        return artifact

    def _export_kwargs(self, backend: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "format": _EXPORT_FORMATS[backend],
            "imgsz": self.settings.imgsz,
            "device": self._resolved_device(),
            "verbose": False,
        }
        if backend == "onnx":
            kwargs.update(
                {
                    "opset": self.settings.onnx_opset,
                    "dynamic": self.settings.onnx_dynamic,
                    "simplify": self.settings.onnx_simplify,
                }
            )
        elif backend == "openvino":
            kwargs.update(
                {
                    "dynamic": self.settings.openvino_dynamic,
                    "half": self.settings.openvino_half,
                }
            )
        elif backend == "tensorrt":
            kwargs.update(
                {
                    "half": self.settings.tensorrt_half,
                    "workspace": self.settings.tensorrt_workspace_gb,
                }
            )
        return kwargs

    def _resolved_device(self) -> str | int:
        configured = self.settings.device.strip().lower()
        if configured == "auto":
            return 0 if torch.cuda.is_available() else "cpu"
        if configured.isdigit():
            return int(configured)
        return self.settings.device

    def _synchronize(self) -> None:
        device = self._resolved_device()
        if torch.cuda.is_available() and device != "cpu":
            torch.cuda.synchronize(device)

    @staticmethod
    def _predict_once(model: Any, predict_kwargs: dict[str, Any]) -> None:
        result = model.predict(**predict_kwargs)
        if result is None:
            raise RuntimeError("后端推理未返回结果")

    @staticmethod
    def _validate_image(test_image: str) -> Path:
        normalized = str(test_image or "").strip()
        if not normalized:
            raise ValueError("test_image 不能为空")
        path = Path(normalized).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"基准测试图像不存在: {path}")
        if cv2.imread(str(path)) is None:
            raise ValueError(f"无法解码基准测试图像: {path}")
        return path

    def _matches_backend(self, path: Path, backend: str) -> bool:
        minimum = self.settings.minimum_artifact_bytes
        if backend == "pytorch":
            return (
                path.is_file()
                and path.suffix.lower() == ".pt"
                and path.stat().st_size >= minimum
            )
        if backend == "onnx":
            return (
                path.is_file()
                and path.suffix.lower() == ".onnx"
                and path.stat().st_size >= minimum
            )
        if backend == "tensorrt":
            return (
                path.is_file()
                and path.suffix.lower() == ".engine"
                and path.stat().st_size >= minimum
            )
        xml_files = list(path.glob("*.xml")) if path.is_dir() else []
        bin_files = list(path.glob("*.bin")) if path.is_dir() else []
        return (
            bool(xml_files)
            and bool(bin_files)
            and all(item.stat().st_size >= minimum for item in (*xml_files, *bin_files))
        )

    @staticmethod
    def _conventional_target(source: Path, backend: str) -> Path:
        if backend == "onnx":
            return source.with_suffix(".onnx")
        if backend == "tensorrt":
            return source.with_suffix(".engine")
        if backend == "openvino":
            return source.with_name(f"{source.stem}_openvino_model")
        return source

    @staticmethod
    def _default_model_factory(model_path: str) -> Any:
        from ultralytics import YOLO

        return YOLO(model_path)


__all__ = [
    "BackendBenchmarkResult",
    "BackendBenchmarkSettings",
    "InferenceBackendBenchmark",
    "normalize_backend",
    "normalize_backends",
]
