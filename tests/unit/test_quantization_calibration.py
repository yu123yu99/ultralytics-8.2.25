from __future__ import annotations

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from yolov8.optimization.quantization_calibration import (
    _ImageSizeConfig,
    ONNXCalibrationDataReader,
    build_onnx_calibration_reader,
    resolve_calibration_images,
)


class DictConfig:
    def __init__(self, values: dict | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def write_image(path: Path, value: int = 127) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((12, 20, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


def install_fake_onnxruntime(monkeypatch, input_name: str = "images") -> None:
    module = types.ModuleType("onnxruntime")

    class Input:
        name = input_name

    class Session:
        def __init__(self, model_path, providers):
            assert Path(model_path).suffix == ".onnx"
            assert providers == ["CPUExecutionProvider"]

        @staticmethod
        def get_inputs():
            return [Input()]

    module.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", module)


def test_image_size_config_supports_config_signatures_and_missing_getter() -> None:
    adapter = _ImageSizeConfig(DictConfig({"other": "value"}), 48)
    assert adapter.get("training.imgsz") == 48
    assert adapter.get("other") == "value"
    assert _ImageSizeConfig(object(), 48).get("missing", "fallback") == "fallback"

    class PositionalDefaultConfig:
        def get(self, key, default, /):
            return f"{key}:{default}"

    positional = _ImageSizeConfig(PositionalDefaultConfig(), 48)
    assert positional.get("other", "fallback") == "other:fallback"


def test_resolve_calibration_images_from_yaml_directory_and_list(
    tmp_path: Path,
) -> None:
    config = DictConfig()
    image_a = write_image(tmp_path / "dataset" / "images" / "b.jpg", 10)
    image_b = write_image(tmp_path / "dataset" / "images" / "a.png", 20)
    dataset_yaml = tmp_path / "dataset" / "data.yaml"
    dataset_yaml.write_text("val: images\n", encoding="utf-8")

    resolved = resolve_calibration_images(
        dataset_yaml,
        max_images=1,
        config=config,
    )

    assert resolved == [image_b.resolve()]

    list_file = tmp_path / "dataset" / "val.txt"
    list_file.write_text(
        f"images/b.jpg\n\n{image_b.as_posix()}\nmissing.jpg\n",
        encoding="utf-8",
    )
    dataset_yaml.write_text("path: .\nval: val.txt\n", encoding="utf-8")
    listed = resolve_calibration_images(
        dataset_yaml,
        max_images=5,
        config=config,
    )
    assert listed == sorted([image_a.resolve(), image_b.resolve()])

    dataset_yaml.write_text(
        "val:\n  - ''\n  - images/b.jpg\n",
        encoding="utf-8",
    )
    assert resolve_calibration_images(
        dataset_yaml,
        max_images=5,
        config=config,
    ) == [image_a.resolve()]

    dataset_yaml.write_text("val: images/a.png\n", encoding="utf-8")
    assert resolve_calibration_images(
        dataset_yaml,
        max_images=5,
        config=config,
    ) == [image_b.resolve()]
    assert resolve_calibration_images(
        image_b,
        max_images=1,
        config=config,
    ) == [image_b.resolve()]


def test_resolve_calibration_images_supports_absolute_root_and_train_fallback(
    tmp_path: Path,
) -> None:
    image = write_image(tmp_path / "external" / "train" / "sample.jpg")
    dataset_yaml = tmp_path / "config" / "data.yaml"
    dataset_yaml.parent.mkdir()
    dataset_yaml.write_text(
        f"path: {image.parents[1].as_posix()}\ntrain: train\n",
        encoding="utf-8",
    )

    assert resolve_calibration_images(
        dataset_yaml,
        max_images=2,
        config=DictConfig(),
    ) == [image.resolve()]


@pytest.mark.parametrize(
    ("source_factory", "error_type", "match"),
    [
        (lambda root: root / "missing", FileNotFoundError, "不存在"),
        (
            lambda root: (root / "bad.yaml"),
            ValueError,
            "映射",
        ),
        (
            lambda root: (root / "empty"),
            ValueError,
            "没有可用图像",
        ),
    ],
)
def test_resolve_calibration_images_rejects_invalid_sources(
    tmp_path: Path,
    source_factory,
    error_type,
    match: str,
) -> None:
    source = source_factory(tmp_path)
    if source.name == "bad.yaml":
        source.write_text("- invalid\n", encoding="utf-8")
    elif source.name == "empty":
        source.mkdir()

    with pytest.raises(error_type, match=match):
        resolve_calibration_images(
            source,
            max_images=2,
            config=DictConfig(),
        )

    with pytest.raises(ValueError, match="positive"):
        resolve_calibration_images(
            source,
            max_images=0,
            config=DictConfig(),
        )


def test_reader_preprocesses_batches_rewinds_and_skips_late_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    install_fake_onnxruntime(monkeypatch)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"onnx")
    first = write_image(tmp_path / "first.jpg")
    second = write_image(tmp_path / "second.jpg")
    reader = ONNXCalibrationDataReader(
        model_path,
        [first, second],
        image_size=32,
        config=DictConfig(),
    )
    original_imread = cv2.imread

    def fail_second_after_validation(path: str):
        if Path(path) == second:
            return None
        return original_imread(path)

    monkeypatch.setattr(cv2, "imread", fail_second_after_validation)
    batch = reader.get_next()

    assert batch is not None
    assert list(batch) == ["images"]
    assert batch["images"].shape == (1, 3, 32, 32)
    assert batch["images"].dtype == np.float32
    assert batch["images"].flags.c_contiguous
    assert reader.get_next() is None
    reader.rewind()
    assert reader.get_next() is not None


def test_reader_rejects_unreadable_images_and_builder_resolves_source(
    tmp_path: Path,
    monkeypatch,
) -> None:
    install_fake_onnxruntime(monkeypatch, input_name="input")
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"onnx")
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not-an-image")

    with pytest.raises(ValueError, match="无法读取"):
        ONNXCalibrationDataReader(
            model_path,
            [broken],
            image_size=16,
            config=DictConfig(),
        )

    image = write_image(tmp_path / "images" / "sample.jpg")
    reader = build_onnx_calibration_reader(
        model_path,
        tmp_path / "images",
        image_size=16,
        max_images=1,
        config=DictConfig(),
    )
    assert reader.input_name == "input"
    assert reader.get_next() is not None
    assert image.is_file()
