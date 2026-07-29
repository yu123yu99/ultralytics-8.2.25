"""Validated compatibility API for checking paired YOLO datasets."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.utils.data.image_extensions import get_configured_image_extensions


LOGGER = logging.getLogger(__name__)
_MISSING = object()


@dataclass(frozen=True, slots=True)
class ValidationError:
    """One actionable dataset validation error."""

    file_path: str
    error_type: str
    detail: str
    line_no: int | None = None


def _empty_summary() -> dict[str, int]:
    return {
        "total_images": 0,
        "total_labels": 0,
        "corrupt_images": 0,
        "out_of_bound_labels": 0,
        "invalid_labels": 0,
        "invalid_classes": 0,
        "duplicate_images": 0,
        "duplicate_labels": 0,
        "orphan_images": 0,
        "orphan_labels": 0,
    }


@dataclass(slots=True)
class ValidationReport:
    """Complete compatibility report for a dataset validation run."""

    dataset_dir: str
    is_valid: bool = True
    errors: list[ValidationError] = field(default_factory=list)
    summary: dict[str, int] = field(default_factory=_empty_summary)


def _read_mapping(config: Mapping[str, Any], key: str) -> Any:
    if key in config:
        return config[key]
    current: Any = config
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _read_config(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        return _read_mapping(config, key)
    getter = getattr(config, "get", None)
    if not callable(getter):
        return _MISSING
    try:
        return getter(key, default=_MISSING)
    except TypeError:
        return getter(key, _MISSING)


def _configured_value(config: Any, fallback: Any, key: str) -> Any:
    value = _read_config(config, key)
    if value is not _MISSING and value is not None:
        return value
    value = _read_config(fallback, key)
    return value if value is not _MISSING and value is not None else _MISSING


def _configured_bool(config: Any, fallback: Any, key: str, default: bool) -> bool:
    value = _configured_value(config, fallback, key)
    if value is _MISSING:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError:
            return default
        return bool(number) if math.isfinite(number) else default
    text = str(value).strip().casefold()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _configured_positive_int(
    config: Any,
    fallback: Any,
    key: str,
    default: int,
) -> int:
    value = _configured_value(config, fallback, key)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        return default
    return int(number)


def _sample_key(path: Path, root: Path) -> str:
    return path.relative_to(root).with_suffix("").as_posix().casefold()


def _index_files(
    paths: list[Path],
    root: Path,
) -> tuple[dict[str, Path], list[Path]]:
    indexed: dict[str, Path] = {}
    duplicates: list[Path] = []
    for path in paths:
        key = _sample_key(path, root)
        if key in indexed:
            duplicates.append(path)
        else:
            indexed[key] = path
    return indexed, duplicates


def _decode_image(path: Path) -> np.ndarray | None:
    try:
        payload = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if payload.size == 0:
        return None
    try:
        return cv2.imdecode(payload, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


class DatasetValidator:
    """Validate the legacy ``validate_dataset`` report contract rigorously."""

    def __init__(self, config: Any = None, logger: logging.Logger | None = None):
        from yolov8.utils.config import get_config_manager

        fallback = get_config_manager()
        self._config = fallback if config is None else config
        prefix = "data_pipeline.dataset_validation."
        self._check_bounds = _configured_bool(
            self._config,
            fallback,
            prefix + "check_label_bounds",
            True,
        )
        self._check_empty = _configured_bool(
            self._config,
            fallback,
            prefix + "check_empty_images",
            True,
        )
        self._check_orphans = _configured_bool(
            self._config,
            fallback,
            prefix + "check_orphan_files",
            True,
        )
        self._max_workers = _configured_positive_int(
            self._config,
            fallback,
            prefix + "max_workers",
            4,
        )
        self._num_classes = _configured_positive_int(
            self._config,
            fallback,
            "data.num_classes",
            80,
        )
        self._img_extensions = set(get_configured_image_extensions(self._config))
        self._logger = logger if logger is not None else LOGGER

    def validate_dataset(self, dataset_dir: str | Path) -> ValidationReport:
        """Validate images, labels, pairings, and YOLO detection rows."""

        if not str(dataset_dir).strip():
            raise ValueError("dataset_dir must not be empty")
        root = Path(dataset_dir).expanduser()
        report = ValidationReport(dataset_dir=str(root))
        image_dir = root / "images"
        label_dir = root / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            self._append_error(
                report,
                root,
                "INVALID_FORMAT",
                "Dataset must contain images/ and labels/ directories",
            )
            report.is_valid = False
            return report

        image_paths = sorted(
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.casefold() in self._img_extensions
        )
        label_paths = sorted(
            path
            for path in label_dir.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".txt"
        )
        report.summary["total_images"] = len(image_paths)
        report.summary["total_labels"] = len(label_paths)
        if not image_paths:
            self._append_error(
                report,
                image_dir,
                "INVALID_FORMAT",
                "No supported image files were found",
            )

        images, duplicate_images = _index_files(image_paths, image_dir)
        labels, duplicate_labels = _index_files(label_paths, label_dir)
        self._record_duplicates(
            report,
            duplicate_images,
            "duplicate_images",
            "Multiple images use the same relative sample key",
        )
        self._record_duplicates(
            report,
            duplicate_labels,
            "duplicate_labels",
            "Multiple labels use the same relative sample key",
        )

        image_keys = set(images)
        label_keys = set(labels)
        if self._check_orphans:
            for key in sorted(image_keys - label_keys):
                report.summary["orphan_images"] += 1
                self._append_error(
                    report,
                    images[key],
                    "ORPHAN",
                    "Image has no matching label file",
                )
            for key in sorted(label_keys - image_keys):
                report.summary["orphan_labels"] += 1
                self._append_error(
                    report,
                    labels[key],
                    "ORPHAN",
                    "Label has no matching image file",
                )

        pairs = [(images[key], labels[key]) for key in sorted(image_keys & label_keys)]
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            results = executor.map(lambda pair: self._check_item(*pair), pairs)
            for errors, stats in results:  # pragma: no branch
                report.errors.extend(errors)
                for key, value in stats.items():
                    report.summary[key] += value

        report.is_valid = not report.errors
        self._logger.info(
            "Dataset validation completed: root=%s images=%d labels=%d errors=%d",
            root,
            len(image_paths),
            len(label_paths),
            len(report.errors),
        )
        return report

    def _check_item(
        self,
        image_path: Path,
        label_path: Path,
    ) -> tuple[list[ValidationError], dict[str, int]]:
        errors: list[ValidationError] = []
        stats = {
            "corrupt_images": 0,
            "out_of_bound_labels": 0,
            "invalid_labels": 0,
            "invalid_classes": 0,
        }
        if self._check_empty and _decode_image(image_path) is None:
            errors.append(
                ValidationError(
                    str(image_path),
                    "CORRUPT",
                    "Image cannot be decoded or has no pixels",
                )
            )
            stats["corrupt_images"] += 1

        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append(
                ValidationError(
                    str(label_path),
                    "INVALID_FORMAT",
                    f"Unable to read label file: {exc}",
                )
            )
            stats["invalid_labels"] += 1
            return errors, stats

        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                errors.append(
                    ValidationError(
                        str(label_path),
                        "INVALID_FORMAT",
                        "YOLO detection rows must contain exactly five fields",
                        line_number,
                    )
                )
                stats["invalid_labels"] += 1
                continue
            try:
                class_id = int(parts[0])
                center_x, center_y, width, height = (
                    float(value) for value in parts[1:]
                )
            except (TypeError, ValueError, OverflowError):
                errors.append(
                    ValidationError(
                        str(label_path),
                        "INVALID_FORMAT",
                        "YOLO detection row contains non-numeric values",
                        line_number,
                    )
                )
                stats["invalid_labels"] += 1
                continue

            if class_id < 0 or class_id >= self._num_classes:
                errors.append(
                    ValidationError(
                        str(label_path),
                        "INVALID_CLASS",
                        (
                            f"class_id {class_id} is outside "
                            f"[0, {self._num_classes - 1}]"
                        ),
                        line_number,
                    )
                )
                stats["invalid_classes"] += 1

            coordinates = (center_x, center_y, width, height)
            if not all(math.isfinite(value) for value in coordinates):
                errors.append(
                    ValidationError(
                        str(label_path),
                        "INVALID_FORMAT",
                        "YOLO coordinates must be finite",
                        line_number,
                    )
                )
                stats["invalid_labels"] += 1
                continue
            if not self._check_bounds:
                continue
            normalized = (
                0.0 <= center_x <= 1.0
                and 0.0 <= center_y <= 1.0
                and 0.0 < width <= 1.0
                and 0.0 < height <= 1.0
            )
            inside_image = (
                center_x - width / 2.0 >= 0.0
                and center_x + width / 2.0 <= 1.0
                and center_y - height / 2.0 >= 0.0
                and center_y + height / 2.0 <= 1.0
            )
            if not normalized or not inside_image:
                errors.append(
                    ValidationError(
                        str(label_path),
                        "OUT_OF_BOUNDS",
                        "YOLO box must have positive size and stay inside [0, 1]",
                        line_number,
                    )
                )
                stats["out_of_bound_labels"] += 1
        return errors, stats

    @staticmethod
    def _append_error(
        report: ValidationReport,
        path: Path,
        error_type: str,
        detail: str,
    ) -> None:
        report.errors.append(ValidationError(str(path), error_type, detail))

    def _record_duplicates(
        self,
        report: ValidationReport,
        paths: list[Path],
        summary_key: str,
        detail: str,
    ) -> None:
        report.summary[summary_key] += len(paths)
        for path in paths:
            self._append_error(report, path, "DUPLICATE", detail)


__all__ = ["DatasetValidator", "ValidationError", "ValidationReport"]
