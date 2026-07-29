from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.utils.data import yolo_preprocessor as module
from yolov8.utils.data.yolo_preprocessor_config import (
    YOLOPreprocessorSettings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _config(**overrides):
    values = {
        "target_shape": 8,
        "letterbox_fill_color": [114, 114, 114],
        "normalize_mean": [0.0, 0.0, 0.0],
        "normalize_std": [1.0, 1.0, 1.0],
        "auto_orient": True,
        "auto_pad": False,
        "scale_fill": False,
        "scale_up": True,
        "stride": 32,
        "output_color_order": "rgb",
    }
    values.update(overrides)
    return {
        "training": {"imgsz": values["target_shape"]},
        "data_pipeline": {
            "preprocess": {
                key: value
                for key, value in values.items()
                if key != "target_shape"
            }
        },
    }


def _preprocessor(**overrides):
    return module.YOLOPreprocessor(config=_config(**overrides))


def test_canonical_preprocess_configuration_is_synchronized_and_valid() -> None:
    sections = []
    image_sizes = []
    for relative_path in CONFIG_FILES:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["data_pipeline"]["preprocess"])
        image_sizes.append(payload["training"]["imgsz"])

    assert all(section == sections[0] for section in sections[1:])
    assert image_sizes == [640] * len(CONFIG_FILES)
    settings = YOLOPreprocessorSettings.from_config()
    assert settings.target_shape == (640, 640)
    assert settings.fill_color == (114, 114, 114)
    assert settings.output_color_order == "rgb"


def test_configuration_supports_flat_and_keyword_only_sources() -> None:
    nested = _config(target_shape=[12, 20], stride=16)
    flat = {
        "training.imgsz": nested["training"]["imgsz"],
        **{
            f"data_pipeline.preprocess.{key}": value
            for key, value in nested["data_pipeline"]["preprocess"].items()
        },
    }

    class KeywordOnlyGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert YOLOPreprocessorSettings.from_config(flat).target_shape == (12, 20)
    assert YOLOPreprocessorSettings.from_config(KeywordOnlyGetter()).stride == 16


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"target_shape": True}, "positive integer"),
        ({"target_shape": 0}, "positive integer"),
        ({"target_shape": [8]}, "height/width pair"),
        ({"target_shape": [8, 0]}, "positive integer"),
        ({"target_shape": object()}, "height/width pair"),
        ({"letterbox_fill_color": "114"}, "three integer channels"),
        ({"letterbox_fill_color": [1, 2]}, "three integer channels"),
        ({"letterbox_fill_color": [1, 2, 3.5]}, "integers"),
        ({"letterbox_fill_color": [1, 2, 256]}, r"\[0, 255\]"),
        ({"letterbox_fill_color": [1, 2, "bad"]}, "finite"),
        ({"normalize_mean": [0, 0]}, "three finite"),
        ({"normalize_mean": [0, 0, float("nan")]}, "finite"),
        ({"normalize_std": [1, 0, 1]}, "positive"),
        ({"normalize_std": "1 1 1"}, "three finite"),
        ({"auto_orient": 2}, "boolean"),
        ({"auto_orient": "maybe"}, "boolean"),
        ({"auto_pad": True, "scale_fill": True}, "cannot both"),
        ({"scale_up": object()}, "boolean"),
        ({"stride": True}, "finite"),
        ({"stride": 0}, "positive integer"),
        ({"stride": 1.5}, "positive integer"),
        ({"output_color_order": 1}, "must be one of"),
        ({"output_color_order": "xyz"}, "must be one of"),
    ],
)
def test_configuration_rejects_invalid_values(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        YOLOPreprocessorSettings.from_config(_config(**overrides))


@pytest.mark.parametrize(
    ("auto_orient", "auto_pad", "scale_up", "expected"),
    [
        (1, 0, "yes", (True, False, True)),
        ("off", "true", "false", (False, True, False)),
    ],
)
def test_configuration_normalizes_boolean_forms(
    auto_orient,
    auto_pad,
    scale_up,
    expected,
) -> None:
    settings = YOLOPreprocessorSettings.from_config(
        _config(
            auto_orient=auto_orient,
            auto_pad=auto_pad,
            scale_up=scale_up,
        )
    )
    assert (settings.auto_orient, settings.auto_pad, settings.scale_up) == expected


def test_configuration_rejects_missing_and_non_getter_sources() -> None:
    missing = _config()
    del missing["data_pipeline"]["preprocess"]["stride"]
    with pytest.raises(ValueError, match="Missing YOLO preprocessor config"):
        YOLOPreprocessorSettings.from_config(missing)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        YOLOPreprocessorSettings.from_config(object())


def test_letterbox_preserves_aspect_ratio_and_fill_color() -> None:
    prep = _preprocessor(target_shape=[8, 10])
    image = np.zeros((4, 8, 3), dtype=np.uint8)

    processed, ratio, pad = prep.letterbox(image, color=[1, 2, 3])

    assert processed.shape == (8, 10, 3)
    assert ratio == (1.25, 1.25)
    assert pad == (0.0, 1.5)
    assert processed[0, 0].tolist() == [1, 2, 3]


def test_letterbox_modes_and_no_resize_branch() -> None:
    prep = _preprocessor(target_shape=8, stride=4)
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    unchanged, ratio, pad = prep.letterbox(image)
    assert unchanged.shape == image.shape
    assert ratio == (1.0, 1.0)
    assert pad == (0.0, 0.0)

    small = np.zeros((4, 8, 3), dtype=np.uint8)
    auto, ratio, pad = prep.letterbox(
        small,
        new_shape=12,
        auto=True,
        stride=4,
    )
    assert auto.shape == (8, 12, 3)
    assert ratio == (1.5, 1.5)
    assert pad == (0.0, 1.0)

    stretched, ratio, pad = prep.letterbox(
        small,
        new_shape=[6, 10],
        scaleFill=True,
    )
    assert stretched.shape == (6, 10, 3)
    assert ratio == (1.25, 1.5)
    assert pad == (0.0, 0.0)

    no_upscale, ratio, pad = prep.letterbox(
        small,
        new_shape=12,
        scaleup=False,
    )
    assert no_upscale.shape == (12, 12, 3)
    assert ratio == (1.0, 1.0)
    assert pad == (2.0, 4.0)


def test_letterbox_extreme_aspect_ratio_never_resizes_to_zero() -> None:
    prep = _preprocessor(target_shape=8)
    image = np.zeros((1, 1000, 3), dtype=np.uint8)

    processed, ratio, _pad = prep.letterbox(image)

    assert processed.shape == (8, 8, 3)
    assert ratio == (0.008, 1.0)


def test_letterbox_rejects_conflicting_and_invalid_runtime_overrides() -> None:
    prep = _preprocessor()
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="cannot both"):
        prep.letterbox(image, auto=True, scaleFill=True)
    with pytest.raises(TypeError, match="auto must be boolean"):
        prep.letterbox(image, auto=1)
    with pytest.raises(TypeError, match="scaleFill must be boolean"):
        prep.letterbox(image, scaleFill=1)
    with pytest.raises(TypeError, match="scaleup must be boolean"):
        prep.letterbox(image, scaleup=1)
    with pytest.raises(ValueError, match="stride must be a positive integer"):
        prep.letterbox(image, stride=0)
    with pytest.raises(ValueError, match="new_shape"):
        prep.letterbox(image, new_shape=0)
    with pytest.raises(ValueError, match="color"):
        prep.letterbox(image, color=[0, 0])


def test_normalize_and_tensor_conversion_are_numerically_correct() -> None:
    prep = _preprocessor(
        normalize_mean=[0.1, 0.2, 0.3],
        normalize_std=[0.5, 0.25, 0.1],
    )
    image = np.array([[[255, 127.5, 0]]], dtype=np.float32)

    normalized = prep.normalize(image)
    tensor = prep.to_tensor(normalized)

    expected = np.array([0.9 / 0.5, (0.5 - 0.2) / 0.25, -3.0])
    assert np.allclose(normalized[0, 0], expected)
    assert tensor.shape == (3, 1, 1)
    assert tensor.flags.c_contiguous


def test_process_for_inference_converts_bgr_to_rgb_and_returns_metadata() -> None:
    prep = _preprocessor(target_shape=2)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:] = [10, 20, 30]

    result = prep.process_for_inference(image)

    assert result["processed"].shape == (3, 2, 2)
    assert np.allclose(
        result["processed"][:, 0, 0],
        np.array([30, 20, 10]) / 255.0,
        atol=1e-6,
    )
    assert result["color_order"] == "RGB"
    assert result["original_shape"] == (2, 2)
    assert result["network_shape"] == (2, 2)
    assert result["ratio"] == (1.0, 1.0)
    assert result["transform"].original_shape == (2, 2)
    assert result["transform"].network_shape == (2, 2)


def test_process_for_inference_can_preserve_bgr_order() -> None:
    prep = _preprocessor(target_shape=1, output_color_order="bgr")
    image = np.array([[[10, 20, 30]]], dtype=np.uint8)

    result = prep.process_for_inference(image)

    assert np.allclose(
        result["processed"][:, 0, 0],
        np.array([10, 20, 30]) / 255.0,
        atol=1e-6,
    )
    assert result["color_order"] == "BGR"


@pytest.mark.parametrize(
    ("image", "error", "match"),
    [
        (None, TypeError, "numpy array"),
        (np.zeros((2, 2), dtype=np.uint8), ValueError, "shape"),
        (np.zeros((2, 2, 4), dtype=np.uint8), ValueError, "shape"),
        (np.empty((0, 2, 3), dtype=np.uint8), ValueError, "non-empty"),
        (np.zeros((2, 2, 3), dtype=bool), TypeError, "real numeric"),
        (np.zeros((2, 2, 3), dtype=np.complex64), TypeError, "real numeric"),
        (
            np.full((2, 2, 3), np.nan, dtype=np.float32),
            ValueError,
            "finite",
        ),
        (
            np.full((2, 2, 3), -1, dtype=np.int16),
            ValueError,
            r"\[0, 255\]",
        ),
        (
            np.full((2, 2, 3), 256, dtype=np.int16),
            ValueError,
            r"\[0, 255\]",
        ),
    ],
)
def test_image_validation_rejects_invalid_inputs(image, error, match) -> None:
    with pytest.raises(error, match=match):
        _preprocessor().letterbox(image)


def test_path_loading_honors_orientation_flag_and_unicode_path(monkeypatch, tmp_path) -> None:
    path = tmp_path / "图像.jpg"
    path.write_bytes(b"encoded")
    decoded = np.zeros((2, 3, 3), dtype=np.uint8)
    calls = []

    def fake_decode(buffer, flags):
        calls.append((buffer.copy(), flags))
        return decoded.copy()

    monkeypatch.setattr(module.cv2, "imdecode", fake_decode)
    prep = _preprocessor(target_shape=4, auto_orient=False)

    result = prep.process_for_inference(path)

    assert result["original_shape"] == (2, 3)
    assert calls[0][1] & cv2.IMREAD_IGNORE_ORIENTATION


def test_path_loading_reports_all_io_and_decode_failures(monkeypatch, tmp_path) -> None:
    prep = _preprocessor()
    directory = tmp_path / "directory"
    directory.mkdir()
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    encoded = tmp_path / "encoded.jpg"
    encoded.write_bytes(b"x")

    with pytest.raises(TypeError, match="numpy array or image path"):
        prep.process_for_inference(object())
    with pytest.raises(FileNotFoundError, match="does not exist"):
        prep.process_for_inference(tmp_path / "missing.jpg")
    with pytest.raises(IsADirectoryError, match="not a file"):
        prep.process_for_inference(directory)
    with pytest.raises(ValueError, match="empty"):
        prep.process_for_inference(empty)

    original_fromfile = module.np.fromfile

    def fail_read(*_args, **_kwargs):
        raise OSError("denied")

    monkeypatch.setattr(module.np, "fromfile", fail_read)
    with pytest.raises(OSError, match="Unable to read"):
        prep.process_for_inference(encoded)
    monkeypatch.setattr(module.np, "fromfile", original_fromfile)

    monkeypatch.setattr(module.cv2, "imdecode", lambda *_args: None)
    with pytest.raises(ValueError, match="Unable to decode"):
        prep.process_for_inference(encoded)

    def fail_decode(*_args):
        raise cv2.error("decode failed")

    monkeypatch.setattr(module.cv2, "imdecode", fail_decode)
    with pytest.raises(ValueError, match="Unable to decode"):
        prep.process_for_inference(encoded)


def test_constructor_preserves_falsey_logger() -> None:
    class FalseyLogger:
        def __bool__(self):
            return False

    logger = FalseyLogger()
    assert module.YOLOPreprocessor(_config(), logger=logger).logger is logger


@pytest.mark.parametrize(
    "original_shape",
    [
        None,
        "2x3",
        [2],
        [2, 3, 4],
        [0, 3],
        [2.0, 3],
        [True, 3],
    ],
)
def test_transform_rejects_invalid_original_shapes(original_shape) -> None:
    with pytest.raises(ValueError, match="original_shape"):
        _preprocessor().compute_letterbox_transform(original_shape)
