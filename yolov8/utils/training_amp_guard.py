#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AMP startup guard for Ultralytics training."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


DEFAULT_AMP_PROBE_WEIGHTS = ("yolo26n.pt",)


def coerce_amp_enabled(value) -> bool:
    """Return a stable bool for config values that may arrive as strings."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"0", "false", "off", "no", "none", "disabled"}:
        return False
    if text in {"1", "true", "on", "yes", "enabled"}:
        return True
    return bool(value)


def normalize_amp_probe_names(value=None) -> tuple[str, ...]:
    """Normalize configured AMP probe filenames."""
    if value is None:
        return DEFAULT_AMP_PROBE_WEIGHTS
    if isinstance(value, str):
        names = [item.strip() for item in value.split(",")]
    else:
        try:
            names = [str(item).strip() for item in value]
        except TypeError:
            names = [str(value).strip()]
    normalized = tuple(name for name in names if name)
    return normalized or DEFAULT_AMP_PROBE_WEIGHTS


def iter_amp_probe_weight_paths(
    *,
    project_root: str | Path | None = None,
    probe_names: Iterable[str] | str | None = None,
) -> tuple[Path, ...]:
    """Return unique local paths that Ultralytics may use for AMP probe weights."""
    roots: list[Path] = []
    if project_root:
        roots.append(Path(project_root))
    roots.append(Path.cwd())

    names = normalize_amp_probe_names(probe_names)
    seen: set[str] = set()
    paths: list[Path] = []
    for root in roots:
        for name in names:
            path = root / name
            key = str(path.absolute()).lower()
            if key in seen:
                continue
            seen.add(key)
            paths.append(path)
    return tuple(paths)


def is_corrupt_torch_archive_error(exc: BaseException) -> bool:
    """Detect errors that indicate a partial or corrupt torch checkpoint file."""
    message = str(exc).lower()
    markers = (
        "pytorchstreamreader",
        "failed reading zip archive",
        "failed finding central directory",
        "central directory",
        "not a zip archive",
        "pickle data was truncated",
        "unexpected eof",
        "invalid load key",
        "unsupported operand",
    )
    return any(marker in message for marker in markers)


def _next_broken_path(path: Path) -> Path:
    candidate = path.with_name(f"{path.name}.broken")
    if not candidate.exists():
        return candidate
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}.broken.{index}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Unable to allocate quarantine filename for corrupt weight: {path}")


def _quarantine_weight(path: Path) -> Path:
    target = _next_broken_path(path)
    path.replace(target)
    return target


def prepare_amp_for_training(
    amp_enabled,
    *,
    project_root: str | Path | None = None,
    probe_names: Iterable[str] | str | None = None,
) -> tuple[bool, str]:
    """
    Disable AMP for the current run only when an active AMP probe weight is corrupt.

    Ultralytics performs an AMP self-check that may load a small probe model from
    the current working directory. If that local file is a partial download,
    training aborts before epoch 1. This guard quarantines only clearly corrupt
    local probe files and lets the current training continue with AMP disabled.

    A stale ``*.broken`` sidecar is historical evidence only. It should not keep
    disabling AMP after the corrupt file has already been quarantined or removed.
    """
    enabled = coerce_amp_enabled(amp_enabled)
    if not enabled:
        return False, ""

    for weight_path in iter_amp_probe_weight_paths(project_root=project_root, probe_names=probe_names):
        if not weight_path.is_file():
            continue
        try:
            from yolov8.utils.security import safe_torch_load

            safe_torch_load(weight_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            if not is_corrupt_torch_archive_error(exc):
                continue
            try:
                quarantined_path = _quarantine_weight(weight_path)
                return (
                    False,
                    "Detected a corrupt AMP probe weight "
                    f"{weight_path.name}; quarantined it as {quarantined_path.name}. "
                    "AMP is disabled for this run to avoid aborting training initialization. "
                    f"Reason: {exc}",
                )
            except Exception as quarantine_exc:
                return (
                    False,
                    "Detected a corrupt AMP probe weight "
                    f"{weight_path.name}, but quarantine failed. "
                    "AMP is disabled for this run to avoid aborting training initialization. "
                    f"Original error: {exc}; quarantine error: {quarantine_exc}",
                )

    return True, ""


__all__ = [
    "DEFAULT_AMP_PROBE_WEIGHTS",
    "coerce_amp_enabled",
    "is_corrupt_torch_archive_error",
    "iter_amp_probe_weight_paths",
    "normalize_amp_probe_names",
    "prepare_amp_for_training",
]
