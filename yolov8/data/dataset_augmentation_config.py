"""Validated configuration for transactional dataset augmentation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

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
    key = f"data_augmentation.{name}"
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
    raise ValueError(f"data_augmentation.{name} must be a boolean")


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data_augmentation.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data_augmentation.{name} must be an integer") from exc
    if parsed != value or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_augmentation.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"data_augmentation.{name} must be numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data_augmentation.{name} must be numeric") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_augmentation.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _extension(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("data_augmentation.label_extension must be an extension")
    parsed = value.strip().casefold()
    if (
        not parsed.startswith(".")
        or len(parsed) < 2
        or any(character in parsed for character in ("/", "\\"))
    ):
        raise ValueError("data_augmentation.label_extension must be an extension")
    return parsed


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"data_augmentation.{name} must be non-empty text")
    return value.strip().casefold()


def _texts(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"data_augmentation.{name} must be a list of text values")
    parsed = tuple(_text(item, name) for item in value)
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError(f"data_augmentation.{name} must contain unique values")
    return parsed


def _odd_integers(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"data_augmentation.{name} must be a list of odd integers")
    parsed = tuple(_integer(item, name, 1, 255) for item in value)
    if not parsed or any(item % 2 == 0 for item in parsed):
        raise ValueError(f"data_augmentation.{name} must contain odd integers")
    return parsed


@dataclass(frozen=True)
class DatasetAugmentationSettings:
    recursive: bool
    fail_on_unreadable: bool
    fail_on_missing_labels: bool
    fail_on_invalid_labels: bool
    write_empty_labels: bool
    max_images: int
    max_augmentations_per_image: int
    default_augmentations_per_image: int
    copy_original: bool
    default_task_type: str
    supported_task_types: tuple[str, ...]
    overwrite: bool
    reuse_if_unchanged: bool
    output_dirname: str
    images_dirname: str
    labels_dirname: str
    label_extension: str
    manifest_filename: str
    report_filename: str
    random_seed: int
    jpeg_quality: int
    png_compression: int
    progress_interval: int
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float
    flip_h_probability: float
    flip_v_probability: float
    rotate_max_degrees: float
    brightness_beta: int
    brightness_alpha_min: float
    brightness_alpha_max: float
    hsv_hue_delta: float
    hsv_scale_min: float
    hsv_scale_max: float
    noise_stddev: float
    blur_probability: float
    blur_kernels: tuple[int, ...]
    motion_blur_min: int
    motion_blur_max: int
    scale_min: float
    scale_max: float
    min_box_size: float
    cutout_count_min: int
    cutout_count_max: int
    cutout_fraction_min: float
    cutout_fraction_max: float
    mosaic_sample_count: int

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetAugmentationSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            recursive=_boolean(_read(config, defaults, "recursive"), "recursive"),
            fail_on_unreadable=_boolean(
                _read(config, defaults, "fail_on_unreadable"), "fail_on_unreadable"
            ),
            fail_on_missing_labels=_boolean(
                _read(config, defaults, "fail_on_missing_labels"),
                "fail_on_missing_labels",
            ),
            fail_on_invalid_labels=_boolean(
                _read(config, defaults, "fail_on_invalid_labels"),
                "fail_on_invalid_labels",
            ),
            write_empty_labels=_boolean(
                _read(config, defaults, "write_empty_labels"), "write_empty_labels"
            ),
            max_images=_integer(_read(config, defaults, "max_images"), "max_images", 1, 10_000_000),
            max_augmentations_per_image=_integer(
                _read(config, defaults, "max_augmentations_per_image"),
                "max_augmentations_per_image",
                0,
                10_000,
            ),
            default_augmentations_per_image=_integer(
                _read(config, defaults, "default_augmentations_per_image"),
                "default_augmentations_per_image",
                0,
                10_000,
            ),
            copy_original=_boolean(
                _read(config, defaults, "copy_original"), "copy_original"
            ),
            default_task_type=_text(
                _read(config, defaults, "default_task_type"), "default_task_type"
            ),
            supported_task_types=_texts(
                _read(config, defaults, "supported_task_types"),
                "supported_task_types",
            ),
            overwrite=_boolean(_read(config, defaults, "overwrite"), "overwrite"),
            reuse_if_unchanged=_boolean(
                _read(config, defaults, "reuse_if_unchanged"), "reuse_if_unchanged"
            ),
            output_dirname=validate_configured_filename(
                _read(config, defaults, "output_dirname"), "data_augmentation.output_dirname"
            ),
            images_dirname=validate_configured_filename(
                _read(config, defaults, "images_dirname"), "data_augmentation.images_dirname"
            ),
            labels_dirname=validate_configured_filename(
                _read(config, defaults, "labels_dirname"), "data_augmentation.labels_dirname"
            ),
            label_extension=_extension(_read(config, defaults, "label_extension")),
            manifest_filename=validate_configured_filename(
                _read(config, defaults, "manifest_filename"),
                "data_augmentation.manifest_filename",
            ),
            report_filename=validate_configured_filename(
                _read(config, defaults, "report_filename"),
                "data_augmentation.report_filename",
            ),
            random_seed=_integer(
                _read(config, defaults, "random_seed"), "random_seed", 0, 2**32 - 1
            ),
            jpeg_quality=_integer(
                _read(config, defaults, "jpeg_quality"), "jpeg_quality", 1, 100
            ),
            png_compression=_integer(
                _read(config, defaults, "png_compression"), "png_compression", 0, 9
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
            flip_h_probability=_number(
                _read(config, defaults, "flip_h_probability"), "flip_h_probability", 0.0, 1.0
            ),
            flip_v_probability=_number(
                _read(config, defaults, "flip_v_probability"), "flip_v_probability", 0.0, 1.0
            ),
            rotate_max_degrees=_number(
                _read(config, defaults, "rotate_max_degrees"), "rotate_max_degrees", 0.0, 180.0
            ),
            brightness_beta=_integer(
                _read(config, defaults, "brightness_beta"), "brightness_beta", 0, 255
            ),
            brightness_alpha_min=_number(
                _read(config, defaults, "brightness_alpha_min"),
                "brightness_alpha_min",
                0.01,
                10.0,
            ),
            brightness_alpha_max=_number(
                _read(config, defaults, "brightness_alpha_max"),
                "brightness_alpha_max",
                0.01,
                10.0,
            ),
            hsv_hue_delta=_number(
                _read(config, defaults, "hsv_hue_delta"), "hsv_hue_delta", 0.0, 180.0
            ),
            hsv_scale_min=_number(
                _read(config, defaults, "hsv_scale_min"), "hsv_scale_min", 0.01, 10.0
            ),
            hsv_scale_max=_number(
                _read(config, defaults, "hsv_scale_max"), "hsv_scale_max", 0.01, 10.0
            ),
            noise_stddev=_number(
                _read(config, defaults, "noise_stddev"), "noise_stddev", 0.0, 255.0
            ),
            blur_probability=_number(
                _read(config, defaults, "blur_probability"), "blur_probability", 0.0, 1.0
            ),
            blur_kernels=_odd_integers(_read(config, defaults, "blur_kernels"), "blur_kernels"),
            motion_blur_min=_integer(
                _read(config, defaults, "motion_blur_min"), "motion_blur_min", 1, 255
            ),
            motion_blur_max=_integer(
                _read(config, defaults, "motion_blur_max"), "motion_blur_max", 1, 255
            ),
            scale_min=_number(_read(config, defaults, "scale_min"), "scale_min", 0.01, 10.0),
            scale_max=_number(_read(config, defaults, "scale_max"), "scale_max", 0.01, 10.0),
            min_box_size=_number(
                _read(config, defaults, "min_box_size"), "min_box_size", 0.0, 1.0
            ),
            cutout_count_min=_integer(
                _read(config, defaults, "cutout_count_min"), "cutout_count_min", 0, 10_000
            ),
            cutout_count_max=_integer(
                _read(config, defaults, "cutout_count_max"), "cutout_count_max", 0, 10_000
            ),
            cutout_fraction_min=_number(
                _read(config, defaults, "cutout_fraction_min"),
                "cutout_fraction_min",
                0.0,
                1.0,
            ),
            cutout_fraction_max=_number(
                _read(config, defaults, "cutout_fraction_max"),
                "cutout_fraction_max",
                0.0,
                1.0,
            ),
            mosaic_sample_count=_integer(
                _read(config, defaults, "mosaic_sample_count"),
                "mosaic_sample_count",
                4,
                4,
            ),
        )
        if settings.images_dirname.casefold() == settings.labels_dirname.casefold():
            raise ValueError("data_augmentation image and label directory names must differ")
        if settings.manifest_filename.casefold() == settings.report_filename.casefold():
            raise ValueError("data_augmentation metadata filenames must differ")
        if settings.default_augmentations_per_image > settings.max_augmentations_per_image:
            raise ValueError("data_augmentation default augmentation count exceeds its limit")
        if settings.default_task_type not in settings.supported_task_types:
            raise ValueError("data_augmentation default task type is not supported")
        for lower, upper, name in (
            (settings.brightness_alpha_min, settings.brightness_alpha_max, "brightness alpha"),
            (settings.hsv_scale_min, settings.hsv_scale_max, "HSV scale"),
            (settings.motion_blur_min, settings.motion_blur_max, "motion blur"),
            (settings.scale_min, settings.scale_max, "scale"),
            (settings.cutout_count_min, settings.cutout_count_max, "cutout count"),
            (settings.cutout_fraction_min, settings.cutout_fraction_max, "cutout fraction"),
        ):
            if lower > upper:
                raise ValueError(f"data_augmentation {name} minimum exceeds maximum")
        return settings


__all__ = ["DatasetAugmentationSettings"]
