"""Validated configuration for transactional dataset auto-labeling."""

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
        try:
            return getter(key, _MISSING)
        except TypeError:
            return getter(key)


def _read(config: Any, defaults: Any, name: str) -> Any:
    key = f"data_auto_label.{name}"
    value = _lookup(config, key) if config is not None else _MISSING
    if value is not _MISSING:
        return value
    value = _lookup(defaults, key)
    if value is _MISSING:
        raise ValueError(f"Missing required configuration: {key}")
    return value


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"data_auto_label.{name} must be a boolean")


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data_auto_label.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data_auto_label.{name} must be an integer") from exc
    if parsed != value or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_auto_label.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"data_auto_label.{name} must be numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data_auto_label.{name} must be numeric") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_auto_label.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _extension(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("data_auto_label.label_extension must be an extension")
    parsed = value.strip().casefold()
    if (
        not parsed.startswith(".")
        or len(parsed) < 2
        or any(character in parsed for character in ("/", "\\"))
    ):
        raise ValueError("data_auto_label.label_extension must be an extension")
    return parsed


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"data_auto_label.{name} must be non-empty text")
    return value.strip()


@dataclass(frozen=True)
class DatasetAutoLabelSettings:
    recursive: bool
    write_empty_labels: bool
    fail_on_duplicate_stems: bool
    fail_on_invalid_predictions: bool
    max_images: int
    max_detections_per_image: int
    overwrite: bool
    reuse_if_unchanged: bool
    output_dirname: str
    label_extension: str
    classes_filename: str
    manifest_filename: str
    report_filename: str
    device: str
    iou_threshold: float
    image_size: int
    progress_interval: int
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetAutoLabelSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            recursive=_boolean(_read(config, defaults, "recursive"), "recursive"),
            write_empty_labels=_boolean(
                _read(config, defaults, "write_empty_labels"),
                "write_empty_labels",
            ),
            fail_on_duplicate_stems=_boolean(
                _read(config, defaults, "fail_on_duplicate_stems"),
                "fail_on_duplicate_stems",
            ),
            fail_on_invalid_predictions=_boolean(
                _read(config, defaults, "fail_on_invalid_predictions"),
                "fail_on_invalid_predictions",
            ),
            max_images=_integer(
                _read(config, defaults, "max_images"),
                "max_images",
                1,
                10_000_000,
            ),
            max_detections_per_image=_integer(
                _read(config, defaults, "max_detections_per_image"),
                "max_detections_per_image",
                1,
                1_000_000,
            ),
            overwrite=_boolean(_read(config, defaults, "overwrite"), "overwrite"),
            reuse_if_unchanged=_boolean(
                _read(config, defaults, "reuse_if_unchanged"),
                "reuse_if_unchanged",
            ),
            output_dirname=validate_configured_filename(
                _read(config, defaults, "output_dirname"),
                "data_auto_label.output_dirname",
            ),
            label_extension=_extension(_read(config, defaults, "label_extension")),
            classes_filename=validate_configured_filename(
                _read(config, defaults, "classes_filename"),
                "data_auto_label.classes_filename",
            ),
            manifest_filename=validate_configured_filename(
                _read(config, defaults, "manifest_filename"),
                "data_auto_label.manifest_filename",
            ),
            report_filename=validate_configured_filename(
                _read(config, defaults, "report_filename"),
                "data_auto_label.report_filename",
            ),
            device=_text(_read(config, defaults, "device"), "device"),
            iou_threshold=_number(
                _read(config, defaults, "iou_threshold"),
                "iou_threshold",
                0.0,
                1.0,
            ),
            image_size=_integer(
                _read(config, defaults, "image_size"),
                "image_size",
                32,
                16384,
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
        )
        metadata_names = {
            settings.classes_filename.casefold(),
            settings.manifest_filename.casefold(),
            settings.report_filename.casefold(),
        }
        if len(metadata_names) != 3:
            raise ValueError("data_auto_label metadata filenames must differ")
        return settings


__all__ = ["DatasetAutoLabelSettings"]
