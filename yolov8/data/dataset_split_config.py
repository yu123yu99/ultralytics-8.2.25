"""Validated configuration for deterministic dataset splitting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from yolov8.data.path_validation import validate_configured_filename


_MISSING = object()


def _lookup(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
        return current
    getter = getattr(config, "get", None)
    if not callable(getter):
        return _MISSING
    try:
        return getter(key, default=_MISSING)
    except TypeError:
        return getter(key, _MISSING)


def _read(config: Any, defaults: Any, name: str) -> Any:
    key = f"data_split.{name}"
    value = _lookup(config, key) if config is not None else _MISSING
    if value is _MISSING:
        value = _lookup(defaults, key)
    if value is _MISSING:
        raise ValueError(f"Missing required configuration: {key}")
    return value


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"data_split.{name} must be a boolean")


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data_split.{name} must be an integer")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"data_split.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_split.{name} must be an integer") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_split.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _rate(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_split.{name} must be numeric") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"data_split.{name} must be between 0 and 1")
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_split.{name} must be numeric") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_split.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _path_text(value: Any) -> str:
    return str(value or "").strip()


def _filename(value: Any, name: str) -> str:
    return validate_configured_filename(value, f"data_split.{name}")


def _dirname(value: Any, name: str) -> str:
    parsed = _filename(value, name)
    if parsed in {".", ".."}:
        raise ValueError(f"data_split.{name} must be a safe directory name")
    return parsed


def _extension(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("data_split.label_extension must be a file extension")
    parsed = str(value or "").strip().lower()
    if not parsed.startswith(".") or any(
        separator in parsed for separator in ("/", "\\")
    ):
        raise ValueError("data_split.label_extension must be a file extension")
    return parsed


def _filenames(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("data_split.ignored_label_filenames must be a list")
    normalized: list[str] = []
    for raw in value:
        name = _filename(raw, "ignored_label_filenames").casefold()
        if name not in normalized:
            normalized.append(name)
    return tuple(normalized)


@dataclass(frozen=True)
class DatasetSplitSettings:
    enabled: bool
    images_dir: str
    labels_dir: str
    output_dir: str
    train_rate: float
    val_rate: float
    test_rate: float
    random_seed: int
    use_hardlinks: bool
    hardlink_fallback_to_copy: bool
    recursive: bool
    overwrite: bool
    reuse_if_unchanged: bool
    fail_on_unmatched: bool
    minimum_per_nonzero_split: int
    max_source_files: int
    progress_interval: int
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float
    label_extension: str
    ignored_label_filenames: tuple[str, ...]
    manifest_filename: str
    report_filename: str
    gui_output_dirname: str

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetSplitSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            enabled=_boolean(_read(config, defaults, "enabled"), "enabled"),
            images_dir=_path_text(_read(config, defaults, "images_dir")),
            labels_dir=_path_text(_read(config, defaults, "labels_dir")),
            output_dir=_path_text(_read(config, defaults, "output_dir")),
            train_rate=_rate(_read(config, defaults, "train_rate"), "train_rate"),
            val_rate=_rate(_read(config, defaults, "val_rate"), "val_rate"),
            test_rate=_rate(_read(config, defaults, "test_rate"), "test_rate"),
            random_seed=_integer(
                _read(config, defaults, "random_seed"),
                "random_seed",
                0,
                4_294_967_295,
            ),
            use_hardlinks=_boolean(
                _read(config, defaults, "use_hardlinks"), "use_hardlinks"
            ),
            hardlink_fallback_to_copy=_boolean(
                _read(config, defaults, "hardlink_fallback_to_copy"),
                "hardlink_fallback_to_copy",
            ),
            recursive=_boolean(
                _read(config, defaults, "recursive"), "recursive"
            ),
            overwrite=_boolean(
                _read(config, defaults, "overwrite"), "overwrite"
            ),
            reuse_if_unchanged=_boolean(
                _read(config, defaults, "reuse_if_unchanged"),
                "reuse_if_unchanged",
            ),
            fail_on_unmatched=_boolean(
                _read(config, defaults, "fail_on_unmatched"),
                "fail_on_unmatched",
            ),
            minimum_per_nonzero_split=_integer(
                _read(config, defaults, "minimum_per_nonzero_split"),
                "minimum_per_nonzero_split",
                0,
                1_000_000,
            ),
            max_source_files=_integer(
                _read(config, defaults, "max_source_files"),
                "max_source_files",
                1,
                10_000_000,
            ),
            progress_interval=_integer(
                _read(config, defaults, "progress_interval"),
                "progress_interval",
                1,
                10_000_000,
            ),
            transaction_retry_attempts=_integer(
                _read(config, defaults, "transaction_retry_attempts"),
                "transaction_retry_attempts",
                1,
                100,
            ),
            transaction_retry_delay_seconds=_number(
                _read(config, defaults, "transaction_retry_delay_seconds"),
                "transaction_retry_delay_seconds",
                0.0,
                60.0,
            ),
            label_extension=_extension(
                _read(config, defaults, "label_extension")
            ),
            ignored_label_filenames=_filenames(
                _read(config, defaults, "ignored_label_filenames")
            ),
            manifest_filename=_filename(
                _read(config, defaults, "manifest_filename"),
                "manifest_filename",
            ),
            report_filename=_filename(
                _read(config, defaults, "report_filename"), "report_filename"
            ),
            gui_output_dirname=_dirname(
                _read(config, defaults, "gui_output_dirname"),
                "gui_output_dirname",
            ),
        )
        total = settings.train_rate + settings.val_rate + settings.test_rate
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"data_split rates must sum to 1.0, got {total}")
        filenames = {settings.manifest_filename, settings.report_filename}
        if len(filenames) != 2:
            raise ValueError("data_split manifest and report filenames must differ")
        return settings


__all__ = ["DatasetSplitSettings"]
