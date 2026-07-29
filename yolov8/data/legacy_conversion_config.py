"""Validated configuration for legacy VOC and COCO conversion entry points."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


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
    key = f"data_convert.{name}"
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
    raise ValueError(f"data_convert.{name} must be a boolean")


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data_convert.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_convert.{name} must be an integer") from exc
    if isinstance(value, float) and (
        not math.isfinite(value) or not value.is_integer()
    ):
        raise ValueError(f"data_convert.{name} must be an integer")
    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_convert.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"data_convert.{name} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_convert.{name} must be a number") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_convert.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _filename(value: Any, name: str) -> str:
    parsed = str(value or "").strip()
    if not parsed:
        raise ValueError(f"data_convert.{name} cannot be empty")
    if any(separator in parsed for separator in ("/", "\\")):
        raise ValueError(f"data_convert.{name} must be a filename")
    return parsed


def _path_text(value: Any) -> str:
    return str(value or "").strip()


def _class_names(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("data_convert.voc.default_classes must be a list")
    names: list[str] = []
    seen: set[str] = set()
    for raw_name in value:
        name = str(raw_name).strip()
        if name and name not in seen:
            names.append(name)
            seen.add(name)
    if not names:
        raise ValueError("data_convert.voc.default_classes cannot be empty")
    return tuple(names)


@dataclass(frozen=True)
class LegacyConversionSettings:
    """Runtime policy and configured paths for compatibility converters."""

    overwrite: bool
    recursive: bool
    create_empty_labels: bool
    include_crowd: bool
    fail_on_partial: bool
    coordinate_precision: int
    max_source_files: int
    max_json_bytes: int
    max_error_records: int
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float
    classes_filename: str
    report_filename: str
    data_yaml_filename: str
    voc_enabled: bool
    voc_input_dir: str
    voc_output_dir: str
    voc_classes_file: str
    voc_default_classes: tuple[str, ...]
    coco_enabled: bool
    coco_input_json: str
    coco_output_dir: str
    coco_images_dir: str
    coco_copy_images: bool
    coco_create_data_yaml: bool
    coco_data_root: str
    coco_train: str
    coco_val: str
    coco_test: str

    @property
    def filesystem_retry_policy(self) -> FilesystemRetrySettings:
        return FilesystemRetrySettings(
            attempts=self.transaction_retry_attempts,
            delay_seconds=self.transaction_retry_delay_seconds,
        )

    @classmethod
    def from_config(cls, config: Any = None) -> "LegacyConversionSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        return cls(
            overwrite=_boolean(_read(config, defaults, "overwrite"), "overwrite"),
            recursive=_boolean(_read(config, defaults, "recursive"), "recursive"),
            create_empty_labels=_boolean(
                _read(config, defaults, "create_empty_labels"),
                "create_empty_labels",
            ),
            include_crowd=_boolean(
                _read(config, defaults, "include_crowd"), "include_crowd"
            ),
            fail_on_partial=_boolean(
                _read(config, defaults, "fail_on_partial"), "fail_on_partial"
            ),
            coordinate_precision=_integer(
                _read(config, defaults, "coordinate_precision"),
                "coordinate_precision",
                1,
                12,
            ),
            max_source_files=_integer(
                _read(config, defaults, "max_source_files"),
                "max_source_files",
                1,
                10_000_000,
            ),
            max_json_bytes=_integer(
                _read(config, defaults, "max_json_bytes"),
                "max_json_bytes",
                1,
                9_223_372_036_854_775_807,
            ),
            max_error_records=_integer(
                _read(config, defaults, "max_error_records"),
                "max_error_records",
                1,
                1_000_000,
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
            classes_filename=_filename(
                _read(config, defaults, "classes_filename"), "classes_filename"
            ),
            report_filename=_filename(
                _read(config, defaults, "report_filename"), "report_filename"
            ),
            data_yaml_filename=_filename(
                _read(config, defaults, "data_yaml_filename"),
                "data_yaml_filename",
            ),
            voc_enabled=_boolean(
                _read(config, defaults, "voc.enabled"), "voc.enabled"
            ),
            voc_input_dir=_path_text(_read(config, defaults, "voc.input_dir")),
            voc_output_dir=_path_text(_read(config, defaults, "voc.output_dir")),
            voc_classes_file=_path_text(
                _read(config, defaults, "voc.classes_file")
            ),
            voc_default_classes=_class_names(
                _read(config, defaults, "voc.default_classes")
            ),
            coco_enabled=_boolean(
                _read(config, defaults, "coco.enabled"), "coco.enabled"
            ),
            coco_input_json=_path_text(
                _read(config, defaults, "coco.input_json")
            ),
            coco_output_dir=_path_text(
                _read(config, defaults, "coco.output_dir")
            ),
            coco_images_dir=_path_text(
                _read(config, defaults, "coco.images_dir")
            ),
            coco_copy_images=_boolean(
                _read(config, defaults, "coco.copy_images"),
                "coco.copy_images",
            ),
            coco_create_data_yaml=_boolean(
                _read(config, defaults, "coco.create_data_yaml"),
                "coco.create_data_yaml",
            ),
            coco_data_root=_path_text(
                _read(config, defaults, "coco.dataset_yaml.path")
            ),
            coco_train=_path_text(
                _read(config, defaults, "coco.dataset_yaml.train")
            ),
            coco_val=_path_text(_read(config, defaults, "coco.dataset_yaml.val")),
            coco_test=_path_text(
                _read(config, defaults, "coco.dataset_yaml.test")
            ),
        )


__all__ = ["LegacyConversionSettings"]
