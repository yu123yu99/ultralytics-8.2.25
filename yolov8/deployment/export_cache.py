"""Integrity and configuration fingerprints for deployment export caches."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from yolov8.utils.system.runtime_defaults import config_get


EXPORT_CACHE_SCHEMA_VERSION = 3
_EXPORTER_REVISION = 1
_FORMAT_SETTINGS: dict[str, tuple[tuple[str, Any], ...]] = {
    "onnx": (
        ("optimization.imgsz", 640),
        ("optimization.onnx_dynamic", False),
        ("optimization.onnx_half", False),
    ),
    "tensorrt": (
        ("optimization.imgsz", 640),
        ("optimization.fp16", False),
        ("optimization.tensorrt_workspace", 4),
        ("optimization.tensorrt_int8", False),
    ),
    "openvino": (
        ("optimization.imgsz", 640),
        ("optimization.openvino_dynamic", True),
        ("optimization.openvino_half", False),
    ),
    "torchscript": (
        ("optimization.imgsz", 640),
        ("optimization.torchscript_half", False),
        ("optimization.fp16_device", 0),
    ),
}


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return a streaming SHA-256 digest for one regular file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item) for item in value]
    return str(value)


def build_export_request_snapshot(
    config: Any,
    formats: Sequence[str],
) -> dict[str, Any]:
    """Capture every configured value that changes requested export artifacts."""
    normalized_formats = sorted(
        {
            str(export_format).strip().lower()
            for export_format in formats
            if str(export_format).strip()
        }
    )
    settings: dict[str, dict[str, Any]] = {}
    for export_format in normalized_formats:
        configured: dict[str, Any] = {}
        for key, default in _FORMAT_SETTINGS.get(export_format, ()):
            configured[key] = _json_value(config_get(config, key, default))
        settings[export_format] = configured
    return {
        "exporter_revision": _EXPORTER_REVISION,
        "formats": normalized_formats,
        "settings": settings,
    }


def export_request_digest(snapshot: Mapping[str, Any]) -> str:
    """Return a deterministic digest for an export request snapshot."""
    payload = json.dumps(
        _json_value(snapshot),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_artifact_integrity(
    artifact: str | os.PathLike[str],
) -> dict[str, Any]:
    """Build a deterministic file or directory integrity record."""
    path = Path(artifact).expanduser()
    if path.is_symlink():
        raise ValueError(f"Export artifact must not be a symbolic link: {path}")
    if path.is_file():
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"Export artifact is empty: {path}")
        return {
            "kind": "file",
            "size": size,
            "sha256": sha256_file(path),
        }
    if not path.is_dir():
        raise ValueError(f"Export artifact is not a regular file or directory: {path}")

    files: dict[str, dict[str, Any]] = {}
    for child in sorted(path.rglob("*"), key=lambda item: item.as_posix()):
        if child.is_symlink():
            raise ValueError(
                f"Export artifact directory contains a symbolic link: {child}"
            )
        if child.is_dir():
            continue
        if not child.is_file():
            raise ValueError(
                f"Export artifact directory contains a special entry: {child}"
            )
        relative = child.relative_to(path).as_posix()
        size = child.stat().st_size
        files[relative] = {
            "size": size,
            "sha256": sha256_file(child),
        }
    if not files:
        raise ValueError(f"Export artifact directory is empty: {path}")
    return {
        "kind": "directory",
        "files": files,
    }


def verify_artifact_integrity(
    artifact: str | os.PathLike[str],
    expected: Any,
) -> tuple[bool, str]:
    """Compare an artifact against a previously recorded integrity value."""
    if not isinstance(expected, Mapping):
        return False, "integrity metadata is missing or malformed"
    try:
        actual = build_artifact_integrity(artifact)
    except (OSError, ValueError) as exc:
        return False, str(exc)
    if actual != dict(expected):
        return False, "artifact size, contents, or SHA-256 digest changed"
    return True, "artifact integrity verified"


def write_json_atomic(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    """Atomically replace a JSON metadata file after flushing its contents."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
