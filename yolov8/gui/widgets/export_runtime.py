"""Isolated model export and atomic artifact publication."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Mapping
from uuid import uuid4

from yolov8.adapters.yolo_ecosystem_bridge import (
    create_ecosystem_predict_adapter,
    ecosystem_export_bridge_ready,
)
from yolov8.config.config_utils import GUIConfigManager
from yolov8.deployment.tensorrt_validation import (
    load_tensorrt_validation_settings,
    validate_tensorrt_engine,
)
from yolov8.utils.device_resolution import canonicalize_runtime_device_key
from yolov8.utils.openvino_availability import (
    build_openvino_unavailable_hint,
    is_openvino_available,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_family_adapter import (
    build_model_profile,
    is_external_yolo_family,
    is_legacy_yolo_family,
    load_yolo_family_model,
)
from yolov8.utils.yolo_legacy_runtime import (
    create_legacy_predict_adapter,
    discover_legacy_runtime,
    legacy_export_bridge_ready,
)

from .export_subprocess_protocol import EXPORT_PROTOCOL_SCHEMA_VERSION


_EXPORT_SUFFIXES = {
    "engine": (".engine",),
    "onnx": (".onnx",),
    "tensorrt": (".engine",),
    "torchscript": (".torchscript", ".torchscript.pt"),
}
_SAFE_FORMAT_PATTERN = re.compile(r"^[a-z0-9_-]+$")
_SIDECAR_SUFFIXES = (".cfg", ".names", ".yaml", ".yml")


@dataclass(frozen=True, slots=True)
class ExportJobRequest:
    model_path: Path
    request_dir: Path
    export_format: str
    imgsz: int
    half: bool
    device: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ExportJobRequest":
        if payload.get("schema_version") != EXPORT_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported export request schema version")
        model_path = Path(str(payload.get("model_path") or "")).expanduser().resolve()
        request_dir = Path(str(payload.get("request_dir") or "")).expanduser().resolve()
        export_format = str(payload.get("format") or "").strip().lower()
        imgsz = payload.get("imgsz")
        half = payload.get("half")
        device = str(payload.get("device") or "").strip()

        if not model_path.is_file():
            raise FileNotFoundError(f"export model does not exist: {model_path}")
        if not request_dir.is_dir():
            raise FileNotFoundError(f"export request directory does not exist: {request_dir}")
        if not _SAFE_FORMAT_PATTERN.fullmatch(export_format):
            raise ValueError(f"invalid export format: {export_format}")
        if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
            raise ValueError("export imgsz must be a positive integer")
        if not isinstance(half, bool):
            raise ValueError("export half must be a boolean")
        if not device:
            raise ValueError("export device must not be empty")
        return cls(
            model_path=model_path,
            request_dir=request_dir,
            export_format=export_format,
            imgsz=imgsz,
            half=half,
            device=device,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": EXPORT_PROTOCOL_SCHEMA_VERSION,
            "model_path": str(self.model_path),
            "request_dir": str(self.request_dir),
            "format": self.export_format,
            "imgsz": self.imgsz,
            "half": self.half,
            "device": self.device,
        }


@dataclass(frozen=True, slots=True)
class StagedExportArtifact:
    path: Path
    destination_name: str


def valid_export_artifact(export_format: str, artifact_path: Any) -> bool:
    if isinstance(artifact_path, bool) or not isinstance(
        artifact_path, (str, os.PathLike)
    ):
        return False
    try:
        artifact = Path(artifact_path).expanduser()
    except (TypeError, ValueError):
        return False
    if not artifact.exists():
        return False

    normalized = str(export_format or "").strip().lower()
    if normalized == "openvino":
        return artifact.is_dir() and any(artifact.iterdir())
    expected_suffixes = _EXPORT_SUFFIXES.get(normalized)
    if expected_suffixes:
        return (
            artifact.is_file()
            and artifact.stat().st_size > 0
            and artifact.name.lower().endswith(expected_suffixes)
        )
    if artifact.is_file():
        return artifact.stat().st_size > 0
    return artifact.is_dir() and any(artifact.iterdir())


def export_artifact_size_bytes(artifact_path: str | Path) -> int:
    """Return the total byte size of a file or directory export artifact."""

    artifact = Path(artifact_path).expanduser().resolve(strict=True)
    if artifact.is_file():
        return artifact.stat().st_size
    if not artifact.is_dir():
        raise OSError(f"export artifact is neither a file nor a directory: {artifact}")
    return sum(
        child.stat().st_size
        for child in artifact.rglob("*")
        if child.is_file()
    )


def _copy_model_inputs(model_path: Path, request_dir: Path) -> Path:
    source_dir = request_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=False)
    staged_model = source_dir / model_path.name
    shutil.copy2(model_path, staged_model)
    for suffix in _SIDECAR_SUFFIXES:
        sidecar = model_path.with_suffix(suffix)
        if sidecar.is_file():
            shutil.copy2(sidecar, source_dir / sidecar.name)
    return staged_model


def _load_export_model(model_path: Path, export_format: str) -> tuple[Any, bool]:
    config = GUIConfigManager()
    profile = build_model_profile(model_path, config=config)
    if is_external_yolo_family(profile.family):
        runtime = discover_ecosystem_runtime(profile.family, config=config)
        if ecosystem_export_bridge_ready(
            profile.family,
            task_type=profile.task_type,
            runtime=runtime,
            model_path=model_path,
            export_format=export_format,
        ):
            return create_ecosystem_predict_adapter(runtime, model_path), True
    if is_legacy_yolo_family(profile.family):
        runtime = discover_legacy_runtime(profile.family, config=config)
        if legacy_export_bridge_ready(
            profile.family,
            task_type=profile.task_type,
            runtime=runtime,
            model_path=model_path,
            export_format=export_format,
        ):
            return create_legacy_predict_adapter(runtime, model_path), True
    model, _profile = load_yolo_family_model(model_path)
    return model, False


def _assert_staged_path(path: Path, request_dir: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(request_dir.resolve()):
        raise RuntimeError(f"export artifact escaped its staging directory: {resolved}")
    return resolved


def execute_staged_export(
    request: ExportJobRequest,
    *,
    progress: Callable[[int, str], None] | None = None,
) -> StagedExportArtifact:
    notify = progress or (lambda _value, _message: None)
    if request.export_format == "openvino" and not is_openvino_available():
        raise RuntimeError(build_openvino_unavailable_hint())

    notify(10, f"正在加载模型: {request.model_path.name}")
    staged_model = _copy_model_inputs(request.model_path, request.request_dir)
    model, supports_isolated_output = _load_export_model(
        staged_model, request.export_format
    )
    device = canonicalize_runtime_device_key(request.device)

    notify(40, f"正在导出 {request.export_format.upper()}...")
    export_kwargs: dict[str, Any] = {
        "format": request.export_format,
        "imgsz": request.imgsz,
        "half": request.half and device != "cpu",
        "device": device,
        "verbose": False,
    }
    if supports_isolated_output:
        export_kwargs.update(
            project_dir=str((request.request_dir / "artifact").resolve()),
            run_name="result",
        )
    out_path = model.export(**export_kwargs)
    artifact = _assert_staged_path(Path(str(out_path)), request.request_dir)
    if not valid_export_artifact(request.export_format, artifact):
        raise RuntimeError(f"export did not generate a valid artifact: {artifact}")

    if request.export_format in {"engine", "tensorrt"}:
        notify(85, "正在验证 TensorRT engine...")
        validation = validate_tensorrt_engine(
            artifact,
            load_tensorrt_validation_settings(GUIConfigManager()),
        )
        notify(
            95,
            "TensorRT engine 已验证: "
            f"{validation.input_count} 输入 / {validation.output_count} 输出",
        )
    else:
        notify(85, "正在校验导出产物...")

    return StagedExportArtifact(path=artifact, destination_name=artifact.name)


def publish_export_artifact(
    staged_path: str | Path,
    destination: str | Path,
) -> Path:
    staged = Path(staged_path).expanduser().resolve(strict=True)
    target = Path(destination).expanduser().resolve()
    if staged == target:
        raise ValueError("staged export and destination must be different paths")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"export destination directory does not exist: {target.parent}")

    backup = target.with_name(f".{target.name}.export-backup-{uuid4().hex}")
    moved_existing = False
    try:
        if target.exists():
            os.replace(target, backup)
            moved_existing = True
        os.replace(staged, target)
    except Exception:
        if moved_existing and backup.exists():
            if target.exists():
                _remove_artifact(target)
            os.replace(backup, target)
        raise
    if backup.exists():
        _remove_artifact(backup)
    return target


def _remove_artifact(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


__all__ = [
    "ExportJobRequest",
    "StagedExportArtifact",
    "execute_staged_export",
    "export_artifact_size_bytes",
    "publish_export_artifact",
    "valid_export_artifact",
]
