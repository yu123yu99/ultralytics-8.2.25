"""Focused services used by the public input validation facade."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.utils.data.input_validator_config import InputValidatorSettings


ValidationResult = tuple[bool, str]
DatasetValidationResult = tuple[bool, list[str]]
_WINDOWS_RESERVED_NAMES = {
    "aux",
    "clock$",
    "con",
    "nul",
    "prn",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}
_INVALID_FILENAME_PATTERN = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]')
_CONTROL_CHARACTER_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _normalized_extensions(value: Sequence[str]) -> frozenset[str]:
    extensions: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("扩展名必须是非空字符串")
        extension = item.strip().casefold()
        if not extension.startswith("."):
            extension = f".{extension}"
        extensions.add(extension)
    if not extensions:
        raise ValueError("允许的扩展名不能为空")
    return frozenset(extensions)


def _positive_limit(value: Any, default: int) -> tuple[int | None, str]:
    if value is None:
        return default, ""
    if isinstance(value, bool):
        return None, "最大文件大小必须是正整数"
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, "最大文件大小必须是正整数"
    if not np.isfinite(number) or not number.is_integer() or number <= 0:
        return None, "最大文件大小必须是正整数"
    return int(number), ""


class FileValidationService:
    """Validate paths and file-backed media without maintaining shared state."""

    def __init__(
        self,
        settings: InputValidatorSettings,
        logger: Any,
        mime_detector: Any = None,
    ) -> None:
        self.settings = settings
        self.logger = logger
        self.mime_detector = mime_detector
        self._image_extensions = frozenset(settings.allowed_image_extensions)
        self._video_extensions = frozenset(settings.allowed_video_extensions)

    def validate_path(
        self,
        path: str | Path,
        base_dir: str | Path | None = None,
        must_exist: bool = True,
        must_be_file: bool = False,
        must_be_dir: bool = False,
    ) -> ValidationResult:
        if must_be_file and must_be_dir:
            return False, "路径不能同时要求为文件和目录"
        raw_path, error = self._path_text(path, "路径")
        if error:
            return False, error
        raw_base: str | None = None
        if base_dir is not None:
            raw_base, error = self._path_text(base_dir, "基础目录")
            if error:
                return False, error

        try:
            path_obj = Path(raw_path)
            if raw_base is not None:
                base_obj = Path(raw_base).resolve(strict=False)
                if not path_obj.is_absolute():
                    path_obj = base_obj / path_obj
                path_obj = path_obj.resolve(strict=False)
                try:
                    path_obj.relative_to(base_obj)
                except ValueError:
                    return False, f"路径不在允许的目录内: {path}"
            else:
                path_obj = path_obj.resolve(strict=False)

            if must_exist and not path_obj.exists():
                return False, f"路径不存在: {path}"
            if must_be_file and not path_obj.is_file():
                return False, f"路径不是文件: {path}"
            if must_be_dir and not path_obj.is_dir():
                return False, f"路径不是目录: {path}"
        except (OSError, RuntimeError, ValueError) as exc:
            return False, f"路径验证失败: {exc}"
        return True, ""

    @staticmethod
    def _path_text(path: Any, label: str) -> tuple[str, str]:
        try:
            raw_path = os.fspath(path)
        except TypeError:
            return "", f"{label}类型无效"
        if not isinstance(raw_path, str):
            return "", f"{label}必须是文本路径"
        if not raw_path.strip():
            return "", f"{label}不能为空"
        for char in ("\x00", "\r", "\n"):
            if char in raw_path:
                return "", f"{label}包含危险控制字符"
        return raw_path, ""

    def validate_image_file(
        self,
        image_path: str | Path,
        check_size: bool = True,
        check_format: bool = True,
        max_size: int | None = None,
    ) -> ValidationResult:
        is_valid, error = self.validate_path(image_path, must_exist=True, must_be_file=True)
        if not is_valid:
            return False, error
        path = Path(os.fspath(image_path)).resolve(strict=False)

        if check_format and path.suffix.casefold() not in self._image_extensions:
            return False, f"不支持的图像格式: {path.suffix}"
        if check_size:
            limit, error = _positive_limit(max_size, self.settings.max_image_file_size_bytes)
            if error:
                return False, error
            try:
                file_size = path.stat().st_size
            except OSError as exc:
                return False, f"读取图像文件信息失败: {exc}"
            if file_size == 0:
                return False, "文件为空"
            if limit is not None and file_size > limit:
                return False, f"文件过大: {file_size} 字节（最大: {limit} 字节）"

        try:
            path_text = str(path)
            if os.name == "nt" and not path_text.isascii():
                encoded = np.fromfile(path, dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            else:
                image = cv2.imread(path_text)
                if image is None:
                    encoded = np.fromfile(path, dtype=np.uint8)
                    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except (cv2.error, OSError, ValueError) as exc:
            return False, f"图像验证失败: {exc}"
        if image is None:
            return False, "无法读取图像文件，可能已损坏"

        is_valid, error = self.validate_image_data(image)
        if not is_valid:
            return False, error

        if self.mime_detector is not None:
            try:
                from_buffer = getattr(self.mime_detector, "from_buffer", None)
                if callable(from_buffer):
                    with path.open("rb") as file:
                        header = file.read(self.settings.mime_probe_bytes)
                    mime_type = str(from_buffer(header)).casefold()
                else:
                    mime_type = str(self.mime_detector.from_file(str(path))).casefold()
                if not any(
                    mime_type.startswith(prefix)
                    for prefix in self.settings.allowed_image_mime_prefixes
                ):
                    return False, f"文件MIME类型不匹配: {mime_type}"
            except Exception as exc:
                self.logger.warning("MIME inspection failed for %s: %s", path, exc)

        try:
            if np.max(image) > 255 or np.min(image) < 0:
                return False, "图像数据异常（超出正常范围）"
        except Exception as exc:
            self.logger.debug(
                "Image range validation skipped: %s",
                exc,
                exc_info=True,
            )
        return True, ""

    def validate_video_file(
        self,
        video_path: str | Path,
        check_size: bool = True,
        check_format: bool = True,
        max_size: int | None = None,
    ) -> ValidationResult:
        is_valid, error = self.validate_path(video_path, must_exist=True, must_be_file=True)
        if not is_valid:
            return False, error
        path = Path(os.fspath(video_path)).resolve(strict=False)

        if check_format and path.suffix.casefold() not in self._video_extensions:
            return False, f"不支持的视频格式: {path.suffix}"
        if check_size:
            limit, error = _positive_limit(max_size, self.settings.max_video_file_size_bytes)
            if error:
                return False, error
            try:
                file_size = path.stat().st_size
            except OSError as exc:
                return False, f"读取视频文件信息失败: {exc}"
            if file_size == 0:
                return False, "文件为空"
            if limit is not None and file_size > limit:
                return False, f"文件过大: {file_size} 字节（最大: {limit} 字节）"

        capture: Any = None
        try:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                result = (False, "无法打开视频文件，可能已损坏")
            else:
                has_frame, frame = capture.read()
                if not has_frame or frame is None:
                    result = (False, "视频文件没有有效帧")
                else:
                    result = self.validate_image_data(frame)
        except Exception as exc:
            result = (False, f"视频验证失败: {exc}")
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception as exc:
                    self.logger.debug(
                        "Video capture release failed for %s: %s",
                        path,
                        exc,
                        exc_info=True,
                    )
        return result

    def validate_model_path(
        self,
        model_path: str | Path,
        allowed_extensions: Sequence[str] | None = None,
        check_size: bool = True,
        max_size: int | None = None,
    ) -> ValidationResult:
        is_valid, error = self.validate_path(model_path, must_exist=True, must_be_file=True)
        if not is_valid:
            return False, error
        path = Path(os.fspath(model_path)).resolve(strict=False)
        try:
            extensions = _normalized_extensions(
                self.settings.allowed_model_extensions
                if allowed_extensions is None
                else allowed_extensions
            )
        except (TypeError, ValueError) as exc:
            return False, f"模型扩展名配置无效: {exc}"
        if path.suffix.casefold() not in extensions:
            return False, f"不支持的模型格式: {path.suffix}"

        if check_size:
            limit, error = _positive_limit(max_size, self.settings.max_model_file_size_bytes)
            if error:
                return False, error
            try:
                file_size = path.stat().st_size
            except OSError as exc:
                return False, f"读取模型文件信息失败: {exc}"
            if file_size == 0:
                return False, "模型文件为空"
            if limit is not None and file_size > limit:
                return False, f"模型文件过大: {file_size} 字节（最大: {limit} 字节）"
        return True, ""

    def validate_image_data(self, image_data: np.ndarray) -> ValidationResult:
        if not isinstance(image_data, np.ndarray):
            return False, "图像数据必须是numpy数组"
        if image_data.size == 0:
            return False, "图像数据为空"
        if image_data.ndim not in {2, 3}:
            return False, "图像数据必须是二维或三维数组"

        height, width = image_data.shape[:2]
        maximum = self.settings.max_image_dimension
        if height > maximum or width > maximum:
            return False, f"图像尺寸过大: {width}x{height}（最大: {maximum}x{maximum}）"
        if image_data.ndim == 3 and image_data.shape[2] not in self.settings.allowed_image_channels:
            return False, f"不支持的图像通道数: {image_data.shape[2]}"
        if not (
            np.issubdtype(image_data.dtype, np.integer)
            or np.issubdtype(image_data.dtype, np.floating)
        ):
            return False, f"不支持的图像数据类型: {image_data.dtype}"
        if np.issubdtype(image_data.dtype, np.floating) and not np.isfinite(image_data).all():
            return False, "图像数据包含NaN或无穷值"
        return True, ""


class DatasetStructureValidator:
    """Validate the image/label pairing and optional class-name file."""

    def __init__(self, settings: InputValidatorSettings) -> None:
        self.settings = settings
        self._image_extensions = frozenset(settings.allowed_image_extensions)

    def validate(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        classes_file: str | Path | None = None,
    ) -> DatasetValidationResult:
        try:
            images_root = Path(os.fspath(images_dir))
            labels_root = Path(os.fspath(labels_dir))
        except TypeError:
            return False, ["图像目录和标签目录必须是有效路径"]

        errors: list[str] = []
        self._validate_directory(images_root, "图像目录", errors)
        self._validate_directory(labels_root, "标签目录", errors)
        if errors:
            return False, errors

        try:
            image_keys, duplicate_images = self._index_files(
                images_root,
                self._image_extensions,
            )
            label_keys, duplicate_labels = self._index_files(
                labels_root,
                frozenset({self.settings.label_extension}),
            )
        except OSError as exc:
            return False, [f"扫描数据集失败: {exc}"]

        if self.settings.require_non_empty_dataset and not image_keys:
            errors.append("图像目录中没有受支持的图像文件")
        if self.settings.require_non_empty_dataset and not label_keys:
            errors.append("标签目录中没有标签文件")
        if duplicate_images:
            errors.append(f"发现 {duplicate_images} 组重复图像标识")
        if duplicate_labels:
            errors.append(f"发现 {duplicate_labels} 组重复标签标识")

        missing_labels = image_keys - label_keys
        if missing_labels:
            errors.append(f"发现 {len(missing_labels)} 个图像文件没有对应的标签文件")
        missing_images = label_keys - image_keys
        if missing_images:
            errors.append(f"发现 {len(missing_images)} 个标签文件没有对应的图像文件")

        if classes_file is not None:
            self._validate_classes_file(classes_file, errors)
        return not errors, errors

    @staticmethod
    def _validate_directory(path: Path, label: str, errors: list[str]) -> None:
        if not path.exists():
            errors.append(f"{label}不存在: {path}")
        elif not path.is_dir():
            errors.append(f"{label}不是目录: {path}")

    def _index_files(
        self,
        root: Path,
        extensions: frozenset[str],
    ) -> tuple[set[str], int]:
        pattern = "**/*" if self.settings.recursive_dataset_scan else "*"
        counts: dict[str, int] = {}
        for path in sorted(root.glob(pattern)):
            if path.is_file() and path.suffix.casefold() in extensions:
                key = path.relative_to(root).with_suffix("").as_posix().casefold()
                counts[key] = counts.get(key, 0) + 1
        return set(counts), sum(count - 1 for count in counts.values() if count > 1)

    @staticmethod
    def _validate_classes_file(classes_file: str | Path, errors: list[str]) -> None:
        try:
            path = Path(os.fspath(classes_file))
        except TypeError:
            errors.append("类别文件路径无效")
            return
        if not path.exists():
            errors.append(f"类别文件不存在: {classes_file}")
            return
        if not path.is_file():
            errors.append(f"类别文件不是文件: {classes_file}")
            return
        try:
            classes = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeError) as exc:
            errors.append(f"读取类别文件失败: {exc}")
            return
        if not classes:
            errors.append("类别文件为空")
        elif len({name.casefold() for name in classes}) != len(classes):
            errors.append("类别文件包含重复类别名称")


class InputSanitizer:
    """Normalize user-provided names and remove unsafe control characters."""

    def __init__(self, settings: InputValidatorSettings) -> None:
        self.settings = settings

    def sanitize_filename(self, filename: str) -> str:
        if not isinstance(filename, str):
            raise TypeError("filename must be a string")
        if not filename.strip(" ."):
            return self.settings.sanitized_filename_fallback
        replacement = self.settings.sanitized_filename_replacement
        sanitized = unicodedata.normalize("NFC", filename)
        sanitized = sanitized.replace("..", replacement)
        sanitized = _INVALID_FILENAME_PATTERN.sub(replacement, sanitized)
        sanitized = sanitized.strip(" .")

        suffix = Path(sanitized).suffix
        stem = sanitized[: -len(suffix)] if suffix else sanitized
        if stem.casefold() in _WINDOWS_RESERVED_NAMES:
            sanitized = f"{replacement}{sanitized}"
        return self._truncate_filename(sanitized)

    def _truncate_filename(self, filename: str) -> str:
        maximum = self.settings.max_filename_length
        if len(filename) <= maximum:
            return filename
        suffix = Path(filename).suffix
        if suffix and len(suffix) < maximum:
            return f"{filename[: maximum - len(suffix)]}{suffix}"
        return filename[:maximum]

    def sanitize_data(self, data: Any, data_type: str = "string") -> Any:
        normalized_type = str(data_type).strip().casefold()
        return self._sanitize(data, normalized_type, depth=0, active_ids=set())

    def _sanitize(
        self,
        data: Any,
        data_type: str,
        *,
        depth: int,
        active_ids: set[int],
    ) -> Any:
        if depth > self.settings.max_sanitize_depth:
            raise ValueError("数据嵌套层级超过允许上限")
        if data_type == "string" and isinstance(data, str):
            return _CONTROL_CHARACTER_PATTERN.sub("", data).strip()
        if data_type not in {"dict", "list"}:
            return data
        if data_type == "dict" and not isinstance(data, dict):
            return data
        if data_type == "list" and not isinstance(data, list):
            return data

        identity = id(data)
        if identity in active_ids:
            raise ValueError("数据包含循环引用")
        active_ids.add(identity)
        if isinstance(data, dict):
            cleaned: Any = {}
            for key, value in data.items():
                cleaned[key] = self._sanitize(
                    value,
                    self._nested_type(value),
                    depth=depth + 1,
                    active_ids=active_ids,
                )
        else:
            cleaned = []
            for item in data:
                cleaned.append(
                    self._sanitize(
                    item,
                    self._nested_type(item),
                    depth=depth + 1,
                    active_ids=active_ids,
                    )
                )
        active_ids.remove(identity)
        return cleaned

    @staticmethod
    def _nested_type(value: Any) -> str:
        if isinstance(value, str):
            return "string"
        if isinstance(value, dict):
            return "dict"
        if isinstance(value, list):
            return "list"
        return type(value).__name__.casefold()


__all__ = [
    "DatasetStructureValidator",
    "DatasetValidationResult",
    "FileValidationService",
    "InputSanitizer",
    "ValidationResult",
]
