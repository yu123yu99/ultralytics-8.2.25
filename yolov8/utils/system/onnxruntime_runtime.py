"""Windows runtime preparation for ONNX Runtime CUDA providers."""

from __future__ import annotations

import os
import sys
import sysconfig
import threading
from pathlib import Path

ORT_DLL_DIRS_ENV = "YOLOV8_ORT_DLL_DIRS"

_DLL_DIRECTORY_HANDLES: list[object] = []
_PREPARE_LOCK = threading.Lock()
_PREPARED_DIRECTORIES: tuple[str, ...] | None = None


def _runtime_roots() -> tuple[Path, ...]:
    roots = [
        Path(sysconfig.get_path("purelib")),
        Path(sys.prefix) / "Lib" / "site-packages",
    ]
    frozen_root = getattr(sys, "_MEIPASS", None)
    if frozen_root:
        roots.append(Path(frozen_root))
    return tuple(dict.fromkeys(roots))


def _configured_directories() -> tuple[Path, ...]:
    value = os.environ.get(ORT_DLL_DIRS_ENV, "")
    return tuple(
        Path(item.strip())
        for item in value.split(os.pathsep)
        if item.strip()
    )


def _candidate_directories() -> tuple[Path, ...]:
    candidates: list[Path] = list(_configured_directories())
    candidates.append(Path(sys.prefix) / "Library" / "bin")
    for root in _runtime_roots():
        nvidia_root = root / "nvidia"
        if not nvidia_root.is_dir():
            continue
        candidates.extend(
            package_dir / "bin"
            for package_dir in sorted(
                nvidia_root.iterdir(),
                key=lambda path: path.name.casefold(),
            )
            if package_dir.is_dir()
        )

    existing: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        resolved = candidate.resolve()
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        existing.append(resolved)
    return tuple(existing)


def prepare_onnxruntime_cuda_dependencies() -> tuple[str, ...]:
    """Expose environment-local CUDA libraries to ONNX Runtime on Windows.

    The preparation is process-local and idempotent. Extra directories may be
    supplied through ``YOLOV8_ORT_DLL_DIRS`` using the platform path separator.
    """

    global _PREPARED_DIRECTORIES
    if sys.platform != "win32":
        return ()
    if _PREPARED_DIRECTORIES is not None:
        return _PREPARED_DIRECTORIES

    with _PREPARE_LOCK:
        if _PREPARED_DIRECTORIES is not None:
            return _PREPARED_DIRECTORIES

        directories = _candidate_directories()
        current_path = os.environ.get("PATH", "")
        current_entries = {
            os.path.normcase(str(Path(item).resolve()))
            for item in current_path.split(os.pathsep)
            if item
        }
        additions = [
            str(directory)
            for directory in directories
            if os.path.normcase(str(directory)) not in current_entries
        ]
        if additions:
            os.environ["PATH"] = os.pathsep.join([*additions, current_path])

        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            for directory in directories:
                try:
                    _DLL_DIRECTORY_HANDLES.append(add_dll_directory(str(directory)))
                except OSError:
                    continue

        _PREPARED_DIRECTORIES = tuple(str(directory) for directory in directories)
        return _PREPARED_DIRECTORIES


__all__ = [
    "ORT_DLL_DIRS_ENV",
    "prepare_onnxruntime_cuda_dependencies",
]
