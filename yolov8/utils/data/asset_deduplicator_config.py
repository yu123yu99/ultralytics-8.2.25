"""Validated configuration for exact-content asset deduplication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any


CONFIG_PREFIX = "asset_deduplicator"
_MISSING = object()


def _source(config: Any) -> Any:
    if config is not None:
        return config
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


def _read(config: Any, name: str) -> Any:
    key = f"{CONFIG_PREFIX}.{name}"
    source = _source(config)
    if isinstance(source, Mapping):
        if key in source:
            value = source[key]
        else:
            value: Any = source
            for part in key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    value = _MISSING
                    break
                value = value[part]
    else:
        getter = getattr(source, "get", None)
        if not callable(getter):
            raise TypeError("Asset deduplicator config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing asset deduplicator config: {key}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _relative_path(value: Any, name: str, *, allow_dot: bool = False) -> str:
    candidate = _string(value, name).replace("\\", "/")
    path = PurePosixPath(candidate)
    if (
        path.is_absolute()
        or PureWindowsPath(candidate).is_absolute()
        or ".." in path.parts
        or candidate == ".."
        or (candidate == "." and not allow_dot)
    ):
        raise ValueError(f"{name} must be a safe relative path")
    return path.as_posix()


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _sequence(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence")
    return tuple(value)


def _strings(value: Any, name: str) -> tuple[str, ...]:
    normalized = tuple(_string(item, name) for item in _sequence(value, name))
    if not normalized or len({item.casefold() for item in normalized}) != len(normalized):
        raise ValueError(f"{name} must contain unique values")
    return normalized


def normalize_extensions(value: Any, name: str) -> tuple[str, ...]:
    extensions: list[str] = []
    for raw_extension in _sequence(value, name):
        extension = _string(raw_extension, name).casefold()
        if not extension.startswith("."):
            extension = f".{extension}"
        if (
            extension == "."
            or "/" in extension
            or "\\" in extension
            or any(character.isspace() for character in extension)
        ):
            raise ValueError(f"{name} contains an invalid file extension")
        if extension not in extensions:
            extensions.append(extension)
    if not extensions:
        raise ValueError(f"{name} must contain at least one file extension")
    return tuple(extensions)


@dataclass(frozen=True, slots=True)
class AssetDeduplicatorSettings:
    project_root: str
    quarantine_dir: str
    confirmation_token: str
    chunk_size: int
    max_files: int
    keep_policy: str
    model_extensions: tuple[str, ...]
    model_directories: tuple[str, ...]
    data_directories: tuple[str, ...]
    excluded_directories: tuple[str, ...]

    @classmethod
    def from_config(cls, config: Any = None) -> "AssetDeduplicatorSettings":
        source = _source(config)
        keep_policy = _string(
            _read(source, "keep_policy"),
            f"{CONFIG_PREFIX}.keep_policy",
        ).casefold()
        if keep_policy not in {"newest", "oldest", "lexicographic"}:
            raise ValueError(
                f"{CONFIG_PREFIX}.keep_policy must be newest, oldest, or lexicographic"
            )
        return cls(
            project_root=_relative_path(
                _read(source, "project_root"),
                f"{CONFIG_PREFIX}.project_root",
                allow_dot=True,
            ),
            quarantine_dir=_relative_path(
                _read(source, "quarantine_dir"),
                f"{CONFIG_PREFIX}.quarantine_dir",
            ),
            confirmation_token=_string(
                _read(source, "confirmation_token"),
                f"{CONFIG_PREFIX}.confirmation_token",
            ),
            chunk_size=_positive_integer(
                _read(source, "chunk_size"),
                f"{CONFIG_PREFIX}.chunk_size",
            ),
            max_files=_positive_integer(
                _read(source, "max_files"),
                f"{CONFIG_PREFIX}.max_files",
            ),
            keep_policy=keep_policy,
            model_extensions=normalize_extensions(
                _read(source, "model_extensions"),
                f"{CONFIG_PREFIX}.model_extensions",
            ),
            model_directories=tuple(
                _relative_path(item, f"{CONFIG_PREFIX}.model_directories")
                for item in _strings(
                    _read(source, "model_directories"),
                    f"{CONFIG_PREFIX}.model_directories",
                )
            ),
            data_directories=tuple(
                _relative_path(item, f"{CONFIG_PREFIX}.data_directories")
                for item in _strings(
                    _read(source, "data_directories"),
                    f"{CONFIG_PREFIX}.data_directories",
                )
            ),
            excluded_directories=_strings(
                _read(source, "excluded_directories"),
                f"{CONFIG_PREFIX}.excluded_directories",
            ),
        )


__all__ = [
    "CONFIG_PREFIX",
    "AssetDeduplicatorSettings",
    "normalize_extensions",
]
