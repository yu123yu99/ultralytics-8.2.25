#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public facade for input validation and sanitization."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from threading import RLock
from typing import Any, ClassVar, Optional, Union

# These imports remain public for compatibility with existing monkeypatch-based
# integrations. The implementation services use the same module objects.
import cv2  # noqa: F401
import numpy as np

from yolov8.utils.data.input_validation_services import (
    DatasetStructureValidator,
    DatasetValidationResult,
    FileValidationService,
    InputSanitizer,
    ValidationResult,
)
from yolov8.utils.data.input_validator_config import InputValidatorSettings

try:
    import magic
except ImportError:
    magic = None


_DEFAULT_SETTINGS = InputValidatorSettings.from_config()


class InputValidator:
    """Thread-safe compatibility facade for all input validation operations."""

    ALLOWED_IMAGE_EXTENSIONS: ClassVar[frozenset[str]] = frozenset(
        _DEFAULT_SETTINGS.allowed_image_extensions
    )
    ALLOWED_VIDEO_EXTENSIONS: ClassVar[frozenset[str]] = frozenset(
        _DEFAULT_SETTINGS.allowed_video_extensions
    )
    MAX_FILE_SIZE: ClassVar[int] = _DEFAULT_SETTINGS.max_image_file_size_bytes
    MAX_IMAGE_DIMENSION: ClassVar[int] = _DEFAULT_SETTINGS.max_image_dimension

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        config: Any = None,
        settings: InputValidatorSettings | None = None,
    ) -> None:
        if config is not None and settings is not None:
            raise ValueError("config and settings cannot be provided together")
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.settings = settings or InputValidatorSettings.from_config(config)
        self._stats_lock = RLock()
        self._total_validations = 0
        self._successful_validations = 0
        self._failed_validations = 0
        self._validation_by_type: dict[str, dict[str, int]] = {}

        self._file_service = FileValidationService(
            self.settings,
            self.logger,
            self._create_magic_detector(),
        )
        self._dataset_service = DatasetStructureValidator(self.settings)
        self._sanitizer = InputSanitizer(self.settings)

    def _create_magic_detector(self) -> Any:
        if not self.settings.mime_detection_enabled:
            return None
        if magic is None:
            self.logger.debug("python-magic不可用，使用图像解码验证")
            return None
        try:
            return magic.Magic(mime=True)
        except Exception as exc:
            self.logger.debug(
                "python-magic初始化失败: %s，使用图像解码验证",
                exc,
                exc_info=True,
            )
            return None

    @property
    def _magic(self) -> Any:
        """Compatibility access for integrations that replace the MIME detector."""
        return self._file_service.mime_detector

    @_magic.setter
    def _magic(self, value: Any) -> None:
        self._file_service.mime_detector = value

    def _record_result(self, validation_type: str, result: tuple[bool, Any]) -> None:
        success = bool(result[0])
        with self._stats_lock:
            self._total_validations += 1
            if success:
                self._successful_validations += 1
            else:
                self._failed_validations += 1
            type_stats = self._validation_by_type.setdefault(
                validation_type,
                {"total": 0, "success": 0, "fail": 0},
            )
            type_stats["total"] += 1
            type_stats["success" if success else "fail"] += 1

    def validate_path(
        self,
        path: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
        must_exist: bool = True,
        must_be_file: bool = False,
        must_be_dir: bool = False,
    ) -> ValidationResult:
        result = self._file_service.validate_path(
            path,
            base_dir=base_dir,
            must_exist=must_exist,
            must_be_file=must_be_file,
            must_be_dir=must_be_dir,
        )
        self._record_result("path", result)
        return result

    def validate_image_file(
        self,
        image_path: Union[str, Path],
        check_size: bool = True,
        check_format: bool = True,
        max_size: Optional[int] = None,
    ) -> ValidationResult:
        result = self._file_service.validate_image_file(
            image_path,
            check_size=check_size,
            check_format=check_format,
            max_size=max_size,
        )
        self._record_result("image", result)
        return result

    def validate_video_file(
        self,
        video_path: Union[str, Path],
        check_size: bool = True,
        check_format: bool = True,
        max_size: Optional[int] = None,
    ) -> ValidationResult:
        result = self._file_service.validate_video_file(
            video_path,
            check_size=check_size,
            check_format=check_format,
            max_size=max_size,
        )
        self._record_result("video", result)
        return result

    def validate_model_path(
        self,
        model_path: Union[str, Path],
        allowed_extensions: Optional[Sequence[str]] = None,
        check_size: bool = True,
        max_size: Optional[int] = None,
    ) -> ValidationResult:
        result = self._file_service.validate_model_path(
            model_path,
            allowed_extensions=allowed_extensions,
            check_size=check_size,
            max_size=max_size,
        )
        self._record_result("model", result)
        return result

    def sanitize_filename(self, filename: str) -> str:
        return self._sanitizer.sanitize_filename(filename)

    def sanitize_data(self, data: Any, data_type: str = "string") -> Any:
        return self._sanitizer.sanitize_data(data, data_type)

    def validate_image_data(self, image_data: np.ndarray) -> ValidationResult:
        result = self._file_service.validate_image_data(image_data)
        self._record_result("image_data", result)
        return result

    def validate_dataset_structure(
        self,
        images_dir: Union[str, Path],
        labels_dir: Union[str, Path],
        classes_file: Optional[Union[str, Path]] = None,
    ) -> DatasetValidationResult:
        result = self._dataset_service.validate(images_dir, labels_dir, classes_file)
        self._record_result("dataset", result)
        return result

    def get_statistics(self) -> dict[str, Any]:
        with self._stats_lock:
            total = self._total_validations
            successful = self._successful_validations
            by_type = {
                key: value.copy()
                for key, value in self._validation_by_type.items()
            }
            return {
                "total_validations": total,
                "successful_validations": successful,
                "failed_validations": self._failed_validations,
                "success_rate": successful / total if total else 0.0,
                "validation_by_type": by_type,
            }

    def reset_statistics(self) -> None:
        with self._stats_lock:
            self._total_validations = 0
            self._successful_validations = 0
            self._failed_validations = 0
            self._validation_by_type.clear()
        self.logger.info("输入验证统计信息已重置。")

    def __enter__(self) -> "InputValidator":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.logger.info("输入验证器退出。")
        return False


def create_input_validator(
    logger: Optional[logging.Logger] = None,
    config: Any = None,
    settings: InputValidatorSettings | None = None,
) -> InputValidator:
    """Create an input validator with validated global or injected settings."""
    return InputValidator(logger=logger, config=config, settings=settings)


__all__ = [
    "InputValidator",
    "InputValidatorSettings",
    "create_input_validator",
]
