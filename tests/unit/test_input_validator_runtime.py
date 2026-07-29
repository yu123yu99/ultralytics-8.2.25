from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yolov8.utils.data import input_validator_config as config_module
from yolov8.utils.data.input_validation_services import (
    DatasetStructureValidator,
    FileValidationService,
    InputSanitizer,
    _normalized_extensions,
    _positive_limit,
)
from yolov8.utils.data.input_validator import (
    InputValidator,
    create_input_validator,
)
from yolov8.utils.data.input_validator_config import InputValidatorSettings


@pytest.fixture
def settings() -> InputValidatorSettings:
    return InputValidatorSettings.from_config()


@pytest.fixture
def logger() -> Mock:
    return Mock()


@pytest.fixture
def service(settings: InputValidatorSettings, logger: Mock) -> FileValidationService:
    return FileValidationService(settings, logger)


def _write_image(path: Path, shape: tuple[int, int, int] = (12, 16, 3)) -> None:
    success, encoded = cv2.imencode(".png", np.zeros(shape, dtype=np.uint8))
    assert success
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _full_config() -> dict:
    return {
        "data_pipeline": {
            "image": {"extensions": [".jpg", ".png"]},
            "input_validation": {
                "max_image_file_size_bytes": 1000,
                "max_video_file_size_bytes": 2000,
                "max_model_file_size_bytes": 3000,
                "max_image_dimension": 64,
                "max_filename_length": 32,
                "max_sanitize_depth": 4,
                "mime_probe_bytes": 64,
                "allowed_video_extensions": [".avi"],
                "allowed_model_extensions": [".pt"],
                "allowed_image_mime_prefixes": ["image/"],
                "allowed_image_channels": [1, 3],
                "label_extension": ".txt",
                "sanitized_filename_fallback": "unnamed",
                "sanitized_filename_replacement": "_",
                "recursive_dataset_scan": True,
                "require_non_empty_dataset": True,
                "mime_detection_enabled": False,
            },
        }
    }


class _PositionalConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key, fallback):
        return self.values.get(key, fallback)


class _PathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"path"


class _FalseyLogger:
    def __bool__(self) -> bool:
        return False

    def debug(self, *args, **kwargs) -> None:
        return None

    def info(self, *args, **kwargs) -> None:
        return None

    def warning(self, *args, **kwargs) -> None:
        return None


class _MimeDetector:
    def __init__(self, result: str = "image/png", error: Exception | None = None) -> None:
        self.result = result
        self.error = error

    def from_file(self, _path: str) -> str:
        if self.error is not None:
            raise self.error
        return self.result


class _Capture:
    def __init__(
        self,
        *,
        opened: bool = True,
        read_result: tuple[bool, object] | None = None,
        read_error: Exception | None = None,
        release_error: Exception | None = None,
    ) -> None:
        self.opened = opened
        self.read_result = read_result or (
            True,
            np.zeros((4, 5, 3), dtype=np.uint8),
        )
        self.read_error = read_error
        self.release_error = release_error
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if self.read_error is not None:
            raise self.read_error
        return self.read_result

    def release(self) -> None:
        self.released = True
        if self.release_error is not None:
            raise self.release_error


def test_config_read_helpers_and_required_fallback() -> None:
    missing = config_module._MISSING
    nested = {"group": {"key": 3}, "direct.key": 4}
    assert config_module._read(nested, "direct.key") == 4
    assert config_module._read(nested, "group.key") == 3
    assert config_module._read(nested, "group.missing") is missing
    assert config_module._read(object(), "key") is missing
    assert config_module._read(_PositionalConfig({"key": 5}), "key") == 5
    assert config_module._required_value({}, {"key": 6}, "key") == 6
    assert config_module._required_value({"key": 7}, {}, "key") == 7
    with pytest.raises(KeyError, match="Missing required"):
        config_module._required_value({}, {}, "key")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (0, False), (1.0, True), (" yes ", True), ("OFF", False)],
)
def test_boolean_config_accepts_supported_values(value, expected) -> None:
    assert config_module._boolean(value, "flag") is expected


@pytest.mark.parametrize("value", [2, float("inf"), 10**400, "maybe", object()])
def test_boolean_config_rejects_ambiguous_values(value) -> None:
    with pytest.raises(ValueError, match="boolean"):
        config_module._boolean(value, "flag")


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, float("inf"), object()])
def test_positive_integer_rejects_invalid_values(value) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        config_module._positive_integer(value, "limit")
    assert config_module._positive_integer("2", "limit") == 2


def test_sequence_config_helpers_validate_shape() -> None:
    assert config_module._non_empty_string(" x ", "name") == "x"
    with pytest.raises(ValueError, match="non-empty"):
        config_module._non_empty_string("", "name")
    assert config_module._string_sequence(["Image/", "image/", "Other/"], "types") == (
        "image/",
        "other/",
    )
    for invalid in ("image/", 3, []):
        with pytest.raises(ValueError):
            config_module._string_sequence(invalid, "types")
    assert config_module._extension_sequence(["JPG", ".PNG"], "ext") == (
        ".jpg",
        ".png",
    )
    with pytest.raises(ValueError):
        config_module._extension_sequence([], "ext")
    assert config_module._channel_sequence([3, 1, 3], "channels") == (3, 1)
    for invalid in ("3", [], [0]):
        with pytest.raises(ValueError):
            config_module._channel_sequence(invalid, "channels")


def test_settings_load_complete_mapping_and_reject_unsafe_names(monkeypatch) -> None:
    configured = InputValidatorSettings.from_config(_full_config())
    assert configured.max_image_file_size_bytes == 1000
    assert configured.allowed_image_extensions == (".jpg", ".png")
    assert configured.allowed_video_extensions == (".avi",)
    assert configured.mime_detection_enabled is False

    invalid = _full_config()
    invalid["data_pipeline"]["input_validation"]["sanitized_filename_fallback"] = "../bad"
    with pytest.raises(ValueError, match="fallback contains unsafe"):
        InputValidatorSettings.from_config(invalid)
    invalid = _full_config()
    invalid["data_pipeline"]["input_validation"]["sanitized_filename_replacement"] = "/"
    with pytest.raises(ValueError, match="replacement contains unsafe"):
        InputValidatorSettings.from_config(invalid)

    monkeypatch.setattr(config_module, "get_configured_image_extensions", lambda _config: ())
    with pytest.raises(ValueError, match="extensions must not be empty"):
        InputValidatorSettings.from_config(_full_config())


def test_extension_and_size_helpers_cover_boundaries() -> None:
    assert _normalized_extensions(["PT", ".pt", "onnx"]) == {".pt", ".onnx"}
    for invalid in ([], [""]):
        with pytest.raises(ValueError):
            _normalized_extensions(invalid)
    with pytest.raises(ValueError):
        _normalized_extensions([1])

    assert _positive_limit(None, 10) == (10, "")
    assert _positive_limit("2", 10) == (2, "")
    for invalid in (True, object(), 0, -1, 1.5, float("nan")):
        assert _positive_limit(invalid, 10)[0] is None


def test_path_validation_security_and_type_contracts(
    service: FileValidationService,
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    file_path = base / "file.txt"
    file_path.write_text("ok", encoding="utf-8")

    assert service.validate_path("file.txt", base_dir=base, must_be_file=True) == (
        True,
        "",
    )
    assert not service.validate_path(tmp_path / "outside.txt", base_dir=base)[0]
    assert not service.validate_path("", must_exist=False)[0]
    assert not service.validate_path("bad\npath", must_exist=False)[0]
    assert not service.validate_path(123, must_exist=False)[0]
    assert not service.validate_path(_PathLikeBytes(), must_exist=False)[0]
    assert not service.validate_path(file_path, must_be_file=True, must_be_dir=True)[0]
    assert not service.validate_path("file.txt", base_dir="", must_exist=False)[0]
    assert not service.validate_path(base / "missing")[0]
    assert not service.validate_path(base, must_be_file=True)[0]
    assert not service.validate_path(file_path, must_be_dir=True)[0]
    assert service.validate_path(base, must_be_dir=True) == (True, "")


def test_path_validation_handles_resolution_failure(
    service: FileValidationService,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, strict=False: (_ for _ in ()).throw(OSError("resolve failed")),
    )
    assert "resolve failed" in service.validate_path("file", must_exist=False)[1]


def test_image_validation_unicode_fallback_and_single_mime_check(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "中文图像.png"
    _write_image(image_path)
    monkeypatch.setattr(cv2, "imread", lambda _path: None)
    detector = Mock()
    detector.from_buffer.return_value = "image/png"
    service.mime_detector = detector

    assert service.validate_image_file(image_path) == (True, "")
    detector.from_buffer.assert_called_once()
    assert len(detector.from_buffer.call_args.args[0]) <= service.settings.mime_probe_bytes
    detector.from_buffer.return_value = "application/octet-stream"
    assert "MIME" in service.validate_image_file(image_path)[1]


def test_image_validation_logs_mime_failure_and_accepts_decoded_file(
    service: FileValidationService,
    logger: Mock,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    _write_image(image_path)
    service.mime_detector = _MimeDetector(error=RuntimeError("probe failed"))
    assert service.validate_image_file(image_path) == (True, "")
    logger.warning.assert_called_once()


def test_image_validation_rejects_path_format_and_size_failures(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    missing = tmp_path / "missing.png"
    assert not service.validate_image_file(missing)[0]

    wrong = tmp_path / "image.xyz"
    wrong.write_bytes(b"x")
    assert "不支持" in service.validate_image_file(wrong)[1]

    image_path = tmp_path / "image.png"
    _write_image(image_path)
    assert "正整数" in service.validate_image_file(image_path, max_size=0)[1]
    assert "文件过大" in service.validate_image_file(image_path, max_size=1)[1]

    empty = tmp_path / "empty.png"
    empty.touch()
    assert service.validate_image_file(empty)[1] == "文件为空"

    original_stat = Path.stat

    def failing_stat(path: Path, *args, **kwargs):
        if path == image_path:
            raise OSError("stat failed")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    assert "stat failed" in service.validate_image_file(image_path)[1]


def test_file_validators_report_direct_stat_failures(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    image = tmp_path / "image.png"
    video = tmp_path / "video.avi"
    model = tmp_path / "model.pt"
    for path in (image, video, model):
        path.write_bytes(b"x")
    monkeypatch.setattr(service, "validate_path", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self: (_ for _ in ()).throw(OSError(f"{self.suffix} stat failed")),
    )
    assert ".png stat failed" in service.validate_image_file(image)[1]
    assert ".avi stat failed" in service.validate_video_file(video)[1]
    assert ".pt stat failed" in service.validate_model_path(model)[1]


def test_image_validation_rejects_decode_and_data_failures(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    assert "无法读取" in service.validate_image_file(corrupt)[1]

    monkeypatch.setattr(
        cv2,
        "imread",
        lambda _path: (_ for _ in ()).throw(cv2.error("decode failed")),
    )
    assert "decode failed" in service.validate_image_file(corrupt)[1]

    monkeypatch.setattr(cv2, "imread", lambda _path: np.zeros((2, 2, 2), dtype=np.uint8))
    assert "通道数" in service.validate_image_file(corrupt)[1]
    monkeypatch.setattr(cv2, "imread", lambda _path: np.full((2, 2, 3), 256, dtype=np.int16))
    assert "超出正常范围" in service.validate_image_file(corrupt)[1]
    monkeypatch.setattr(cv2, "imread", lambda _path: np.full((2, 2, 3), -1, dtype=np.int16))
    assert "超出正常范围" in service.validate_image_file(corrupt)[1]


def test_image_validation_can_disable_preflight_checks(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "custom.data"
    path.write_bytes(b"x")
    monkeypatch.setattr(cv2, "imread", lambda _path: np.zeros((2, 2, 3), dtype=np.uint8))
    assert service.validate_image_file(path, check_size=False, check_format=False) == (
        True,
        "",
    )


def test_image_validation_logs_range_probe_failure(
    service: FileValidationService,
    logger: Mock,
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(b"x")
    monkeypatch.setattr(cv2, "imread", lambda _path: np.zeros((2, 2, 3), dtype=np.uint8))
    monkeypatch.setattr(
        np,
        "max",
        lambda _image: (_ for _ in ()).throw(RuntimeError("range failed")),
    )
    assert service.validate_image_file(path) == (True, "")
    logger.debug.assert_called_once()


def test_video_validation_releases_capture_for_all_runtime_outcomes(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
    logger: Mock,
) -> None:
    video_path = tmp_path / "video.avi"
    video_path.write_bytes(b"video")

    closed = _Capture(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: closed)
    assert "无法打开" in service.validate_video_file(video_path)[1]
    assert closed.released

    empty = _Capture(read_result=(False, None))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: empty)
    assert "没有有效帧" in service.validate_video_file(video_path)[1]
    assert empty.released

    valid = _Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: valid)
    assert service.validate_video_file(video_path) == (True, "")
    assert valid.released

    failing = _Capture(
        read_error=RuntimeError("read failed"),
        release_error=RuntimeError("release failed"),
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: failing)
    assert "read failed" in service.validate_video_file(video_path)[1]
    logger.debug.assert_called()

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda _path: (_ for _ in ()).throw(cv2.error("open failed")),
    )
    assert "open failed" in service.validate_video_file(video_path)[1]


def test_video_validation_rejects_preflight_failures(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert not service.validate_video_file(tmp_path / "missing.avi")[0]

    wrong = tmp_path / "video.txt"
    wrong.write_bytes(b"x")
    assert "不支持" in service.validate_video_file(wrong)[1]

    video_path = tmp_path / "video.avi"
    video_path.write_bytes(b"1234")
    assert "正整数" in service.validate_video_file(video_path, max_size=False)[1]
    assert "文件过大" in service.validate_video_file(video_path, max_size=1)[1]

    empty = tmp_path / "empty.avi"
    empty.touch()
    assert service.validate_video_file(empty)[1] == "文件为空"

    original_stat = Path.stat

    def failing_stat(path: Path, *args, **kwargs):
        if path == video_path:
            raise OSError("video stat failed")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    assert "video stat failed" in service.validate_video_file(video_path)[1]


def test_video_validation_can_skip_preflight_checks(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "video.custom"
    path.write_bytes(b"x")
    capture = _Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    assert service.validate_video_file(path, check_size=False, check_format=False) == (
        True,
        "",
    )


def test_model_validation_covers_extension_and_size_contracts(
    service: FileValidationService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert not service.validate_model_path(tmp_path / "missing.pt")[0]

    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    assert service.validate_model_path(model) == (True, "")
    assert service.validate_model_path(model, allowed_extensions=["PT"]) == (True, "")
    assert "不支持" in service.validate_model_path(model, allowed_extensions=["onnx"])[1]
    assert "配置无效" in service.validate_model_path(model, allowed_extensions=[])[1]
    assert "配置无效" in service.validate_model_path(model, allowed_extensions=[1])[1]
    assert "正整数" in service.validate_model_path(model, max_size=0)[1]
    assert "文件过大" in service.validate_model_path(model, max_size=1)[1]
    assert service.validate_model_path(model, check_size=False) == (True, "")

    empty = tmp_path / "empty.pt"
    empty.touch()
    assert service.validate_model_path(empty)[1] == "模型文件为空"

    original_stat = Path.stat

    def failing_stat(path: Path, *args, **kwargs):
        if path == model:
            raise OSError("model stat failed")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    assert "model stat failed" in service.validate_model_path(model)[1]


@pytest.mark.parametrize(
    ("image", "message"),
    [
        ("bad", "numpy"),
        (np.array([], dtype=np.uint8), "为空"),
        (np.zeros((4,), dtype=np.uint8), "二维或三维"),
        (np.zeros((1, 1, 1, 1), dtype=np.uint8), "二维或三维"),
        (np.zeros((2, 2, 2), dtype=np.uint8), "通道数"),
        (np.zeros((2, 2), dtype=np.bool_), "数据类型"),
        (np.array([[np.nan]], dtype=np.float32), "NaN"),
        (np.array([[np.inf]], dtype=np.float32), "NaN"),
    ],
)
def test_image_data_rejects_invalid_arrays(
    service: FileValidationService,
    image,
    message: str,
) -> None:
    assert message in service.validate_image_data(image)[1]


def test_image_data_accepts_numeric_arrays_and_enforces_dimensions(
    settings: InputValidatorSettings,
    logger: Mock,
) -> None:
    constrained = replace(settings, max_image_dimension=4)
    service = FileValidationService(constrained, logger)
    assert service.validate_image_data(np.zeros((4, 4), dtype=np.uint16)) == (True, "")
    assert service.validate_image_data(np.zeros((2, 2, 3), dtype=np.float32)) == (True, "")
    assert "尺寸过大" in service.validate_image_data(np.zeros((5, 2), dtype=np.uint8))[1]


def test_dataset_structure_matches_recursive_relative_paths(
    settings: InputValidatorSettings,
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "a" / "same.png")
    _write_image(images / "b" / "same.jpg")
    (labels / "a").mkdir(parents=True)
    (labels / "b").mkdir(parents=True)
    (labels / "a" / "same.txt").write_text("0 0.5 0.5 1 1", encoding="utf-8")
    (labels / "b" / "same.txt").write_text("0 0.5 0.5 1 1", encoding="utf-8")

    validator = DatasetStructureValidator(settings)
    assert validator.validate(images, labels) == (True, [])


def test_dataset_structure_reports_empty_duplicate_and_orphan_files(
    settings: InputValidatorSettings,
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    validator = DatasetStructureValidator(settings)
    valid, errors = validator.validate(images, labels)
    assert not valid
    assert len(errors) == 2

    _write_image(images / "sample.png")
    _write_image(images / "sample.jpg")
    _write_image(images / "image_only.png")
    (labels / "sample.txt").write_text("", encoding="utf-8")
    (labels / "label_only.txt").write_text("", encoding="utf-8")
    valid, errors = validator.validate(images, labels)
    assert not valid
    assert any("重复图像" in error for error in errors)
    assert any("没有对应的标签" in error for error in errors)
    assert any("没有对应的图像" in error for error in errors)

    duplicate_validator = DatasetStructureValidator(settings)
    duplicate_validator._index_files = Mock(
        side_effect=[({"sample"}, 0), ({"sample"}, 1)]
    )
    assert "重复标签" in duplicate_validator.validate(images, labels)[1][0]


def test_dataset_structure_reports_directory_and_scan_failures(
    settings: InputValidatorSettings,
    tmp_path: Path,
    monkeypatch,
) -> None:
    validator = DatasetStructureValidator(settings)
    assert not validator.validate(1, 2)[0]
    valid, errors = validator.validate(tmp_path / "missing-images", tmp_path / "missing-labels")
    assert not valid
    assert len(errors) == 2

    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")
    valid, errors = validator.validate(file_path, file_path)
    assert not valid
    assert all("不是目录" in error for error in errors)

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    monkeypatch.setattr(
        validator,
        "_index_files",
        lambda *_args: (_ for _ in ()).throw(OSError("scan failed")),
    )
    assert "scan failed" in validator.validate(images, labels)[1][0]


def test_dataset_structure_non_recursive_mode_ignores_nested_files(
    settings: InputValidatorSettings,
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "nested" / "sample.png")
    (labels / "nested").mkdir(parents=True)
    (labels / "nested" / "sample.txt").write_text("", encoding="utf-8")
    non_recursive = DatasetStructureValidator(
        replace(settings, recursive_dataset_scan=False)
    )
    assert not non_recursive.validate(images, labels)[0]


def test_dataset_structure_validates_classes_file(
    settings: InputValidatorSettings,
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "sample.png")
    labels.mkdir()
    (labels / "sample.txt").write_text("", encoding="utf-8")
    validator = DatasetStructureValidator(settings)

    assert "路径无效" in validator.validate(images, labels, 1)[1][-1]
    assert "不存在" in validator.validate(images, labels, tmp_path / "missing.names")[1][-1]
    assert "不是文件" in validator.validate(images, labels, tmp_path)[1][-1]

    classes = tmp_path / "classes.txt"
    classes.write_bytes(b"\xff")
    assert "读取" in validator.validate(images, labels, classes)[1][-1]
    classes.write_text("\n", encoding="utf-8")
    assert "为空" in validator.validate(images, labels, classes)[1][-1]
    classes.write_text("person\nPerson\n", encoding="utf-8")
    assert "重复" in validator.validate(images, labels, classes)[1][-1]
    classes.write_text("person\ncar\n", encoding="utf-8")
    assert validator.validate(images, labels, classes) == (True, [])


def test_sanitizer_filename_contracts(settings: InputValidatorSettings) -> None:
    sanitizer = InputSanitizer(replace(settings, max_filename_length=12))
    with pytest.raises(TypeError):
        sanitizer.sanitize_filename(1)
    assert sanitizer.sanitize_filename("../../etc/passwd") == "____etc_pass"
    assert sanitizer.sanitize_filename(" ... ") == settings.sanitized_filename_fallback
    assert sanitizer.sanitize_filename("CON.txt").startswith("_")
    assert sanitizer.sanitize_filename("very-long-filename.png").endswith(".png")
    no_suffix = sanitizer.sanitize_filename("very-long-filename")
    assert len(no_suffix) == 12
    assert "\n" not in sanitizer.sanitize_filename("a\nb.txt")


def test_sanitizer_data_is_recursive_without_corrupting_sql_text(
    settings: InputValidatorSettings,
) -> None:
    sanitizer = InputSanitizer(settings)
    payload = {
        "query": " SELECT *\x00 FROM table ",
        "items": ["<b>kept</b>\n", 3],
        "nested": {"value": " ok\r"},
    }
    cleaned = sanitizer.sanitize_data(payload, "dict")
    assert cleaned == {
        "query": "SELECT * FROM table",
        "items": ["<b>kept</b>", 3],
        "nested": {"value": "ok"},
    }
    assert sanitizer.sanitize_data(" x\x00 ") == "x"
    assert sanitizer.sanitize_data(3) == 3
    assert sanitizer.sanitize_data({}, "dict") == {}
    assert sanitizer.sanitize_data([], "list") == []
    assert sanitizer.sanitize_data([], "dict") == []
    assert sanitizer.sanitize_data({}, "list") == {}


def test_sanitizer_rejects_cycles_and_excessive_depth(
    settings: InputValidatorSettings,
) -> None:
    sanitizer = InputSanitizer(replace(settings, max_sanitize_depth=1))
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="循环引用"):
        sanitizer.sanitize_data(cyclic, "list")
    with pytest.raises(ValueError, match="层级"):
        sanitizer.sanitize_data({"a": {"b": "value"}}, "dict")


def test_facade_records_each_public_validation_exactly_once(
    settings: InputValidatorSettings,
    tmp_path: Path,
) -> None:
    validator = InputValidator(settings=settings)
    image = tmp_path / "image.png"
    _write_image(image)
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "sample.png")
    labels.mkdir()
    (labels / "sample.txt").write_text("", encoding="utf-8")

    assert validator.validate_path(image)[0]
    assert validator.validate_image_file(image)[0]
    assert validator.validate_model_path(model)[0]
    assert validator.validate_image_data(np.zeros((2, 2, 3), dtype=np.uint8))[0]
    assert validator.validate_dataset_structure(images, labels)[0]
    assert not validator.validate_path(tmp_path / "missing")[0]

    stats = validator.get_statistics()
    assert stats["total_validations"] == 6
    assert stats["successful_validations"] == 5
    assert stats["failed_validations"] == 1
    assert stats["validation_by_type"]["image"] == {
        "total": 1,
        "success": 1,
        "fail": 0,
    }
    stats["validation_by_type"]["image"]["total"] = 999
    assert validator.get_statistics()["validation_by_type"]["image"]["total"] == 1


def test_facade_factory_context_reset_and_compatibility_properties(
    settings: InputValidatorSettings,
) -> None:
    falsey_logger = _FalseyLogger()
    validator = create_input_validator(logger=falsey_logger, settings=settings)
    assert validator.logger is falsey_logger
    detector = object()
    validator._magic = detector
    assert validator._magic is detector
    assert validator.sanitize_filename("../name.txt").endswith("name.txt")
    assert validator.sanitize_data(" value\x00 ") == "value"
    with validator as entered:
        assert entered is validator
        entered.validate_path("missing", must_exist=True)
    validator.reset_statistics()
    assert validator.get_statistics() == {
        "total_validations": 0,
        "successful_validations": 0,
        "failed_validations": 0,
        "success_rate": 0.0,
        "validation_by_type": {},
    }
    with pytest.raises(ValueError, match="cannot be provided"):
        InputValidator(config={}, settings=settings)


def test_magic_initialization_modes(
    settings: InputValidatorSettings,
    monkeypatch,
    logger: Mock,
) -> None:
    import yolov8.utils.data.input_validator as module

    disabled = InputValidator(
        logger=logger,
        settings=replace(settings, mime_detection_enabled=False),
    )
    assert disabled._magic is None

    monkeypatch.setattr(module, "magic", None)
    unavailable = InputValidator(
        logger=logger,
        settings=replace(settings, mime_detection_enabled=True),
    )
    assert unavailable._magic is None

    monkeypatch.setattr(module, "magic", SimpleNamespace(Magic=lambda mime: _MimeDetector()))
    enabled = InputValidator(logger=logger, settings=replace(settings, mime_detection_enabled=True))
    assert isinstance(enabled._magic, _MimeDetector)

    monkeypatch.setattr(
        module,
        "magic",
        SimpleNamespace(
            Magic=lambda mime: (_ for _ in ()).throw(RuntimeError("magic failed"))
        ),
    )
    failed = InputValidator(logger=logger, settings=replace(settings, mime_detection_enabled=True))
    assert failed._magic is None
    logger.debug.assert_called()


def test_module_import_falls_back_when_magic_is_unavailable(monkeypatch) -> None:
    import builtins
    import runpy
    import yolov8.utils.data.input_validator as module

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "magic":
            raise ImportError("magic unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    namespace = runpy.run_path(module.__file__)
    assert namespace["magic"] is None


def test_facade_video_wrapper_and_thread_safe_statistics(
    settings: InputValidatorSettings,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    validator = InputValidator(settings=settings)
    video = tmp_path / "video.avi"
    video.write_bytes(b"x")
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: _Capture())
    assert validator.validate_video_file(video)[0]

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _index: validator.validate_path(tmp_path, must_be_dir=True),
                range(100),
            )
        )
    assert all(result[0] for result in results)
    stats = validator.get_statistics()
    assert stats["total_validations"] == 101
    assert stats["successful_validations"] == 101


def test_facade_exit_propagates_exceptions(settings: InputValidatorSettings) -> None:
    validator = InputValidator(settings=settings)
    with pytest.raises(RuntimeError, match="boom"):
        with validator:
            raise RuntimeError("boom")
