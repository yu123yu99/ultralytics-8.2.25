from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from yolov8.data.loaders.preprocessor import Preprocessor
from yolov8.utils.data.yolo_preprocessor import LetterboxTransform


def _config(**overrides):
    values = {
        "target_shape": 640,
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


def _preprocessor(**overrides) -> Preprocessor:
    return Preprocessor(_config(**overrides))


def test_batch_facade_reuses_validated_backend_and_returns_metadata() -> None:
    preprocessor = _preprocessor(target_shape=[8, 10])
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    image[:] = [10, 20, 30]

    result = preprocessor.preprocess_with_metadata(image)

    assert preprocessor.img_size == (8, 10)
    assert result["processed"].shape == (1, 3, 8, 10)
    assert result["processed"].dtype == np.float32
    assert result["processed"].flags.c_contiguous
    assert result["color_order"] == "RGB"
    assert isinstance(result["transform"], LetterboxTransform)
    assert result["transform"].original_shape == (4, 8)
    assert result["transform"].network_shape == (8, 10)
    assert np.array_equal(preprocessor(image), result["processed"])
    assert preprocessor.letterbox(image).shape == (8, 10, 3)
    with pytest.raises(FrozenInstanceError):
        result["transform"].pad = (0.0, 0.0)


def test_coordinate_restore_is_not_corrupted_by_later_frame() -> None:
    preprocessor = _preprocessor()
    wide = np.zeros((100, 200, 3), dtype=np.uint8)
    tall = np.zeros((200, 100, 3), dtype=np.uint8)
    wide_network_box = [0, 160, 640, 480]

    preprocessor.letterbox(wide)
    before = preprocessor.postprocess_coords([wide_network_box], (100, 200))
    preprocessor.letterbox(tall)
    after = preprocessor.postprocess_coords([wide_network_box], (100, 200))

    assert before == [[0.0, 0.0, 200.0, 100.0]]
    assert after == before
    assert not hasattr(preprocessor, "_scale")
    assert not hasattr(preprocessor, "_pad_top")
    assert not hasattr(preprocessor, "_pad_left")


def test_explicit_transform_and_clipping_preserve_extra_values() -> None:
    preprocessor = _preprocessor(target_shape=[8, 10])
    transform = preprocessor._backend.compute_letterbox_transform((4, 8))

    restored = preprocessor.postprocess_coords(
        np.array([[-100, -100, 1000, 1000, 0.9, 2]], dtype=np.float64),
        (4, 8),
        transform=transform,
    )

    assert restored == [[0.0, 0.0, 8.0, 4.0, 0.9, 2.0]]
    mismatch = preprocessor._backend.compute_letterbox_transform((8, 4))
    with pytest.raises(ValueError, match="does not match"):
        preprocessor.postprocess_coords([], (4, 8), transform=mismatch)


def test_shared_instance_is_safe_for_concurrent_geometry() -> None:
    preprocessor = _preprocessor(target_shape=64)
    shapes = [(8, 32), (32, 8), (16, 16), (7, 31)] * 8

    def run(shape):
        image = np.zeros((*shape, 3), dtype=np.uint8)
        result = preprocessor.preprocess_with_metadata(image)
        transform = result["transform"]
        resized_h, resized_w = transform.resized_shape
        pad_x, pad_y = transform.pad
        network_box = [
            pad_x,
            pad_y,
            pad_x + resized_w,
            pad_y + resized_h,
        ]
        implicit = preprocessor.postprocess_coords([network_box], shape)[0]
        explicit = preprocessor.postprocess_coords(
            [network_box],
            shape,
            transform=transform,
        )[0]
        return result["processed"].shape, implicit, explicit

    with ThreadPoolExecutor(max_workers=8) as executor:
        outputs = list(executor.map(run, shapes))

    for shape, (tensor_shape, implicit, explicit) in zip(shapes, outputs):
        assert tensor_shape == (1, 3, 64, 64)
        expected = [0.0, 0.0, float(shape[1]), float(shape[0])]
        assert np.allclose(implicit, expected)
        assert np.allclose(explicit, expected)


@pytest.mark.parametrize(
    ("boxes", "error", "match"),
    [
        ("bad", TypeError, "iterable"),
        (["bad"], ValueError, "coordinate sequence"),
        ([[1, 2, 3]], ValueError, "at least four"),
        ([[1, 2, 3, "bad"]], ValueError, "numeric"),
        ([[1, 2, 3, float("inf")]], ValueError, "finite"),
        (None, TypeError, "iterable"),
    ],
)
def test_postprocess_rejects_malformed_boxes(boxes, error, match) -> None:
    with pytest.raises(error, match=match):
        _preprocessor(target_shape=8).postprocess_coords(boxes, (4, 8))


@pytest.mark.parametrize(
    "original_shape",
    [
        None,
        "4x8",
        [4],
        [4, 8, 3],
        [0, 8],
        [4.0, 8],
        [True, 8],
    ],
)
def test_postprocess_rejects_invalid_original_shapes(original_shape) -> None:
    with pytest.raises(ValueError, match="original_shape"):
        _preprocessor(target_shape=8).postprocess_coords([], original_shape)


def test_square_size_and_falsey_logger_compatibility() -> None:
    class FalseyLogger:
        def __bool__(self):
            return False

        def info(self, *_args, **_kwargs):
            return None

    logger = FalseyLogger()
    preprocessor = Preprocessor(_config(target_shape=8), logger=logger)
    assert preprocessor.img_size == 8
    assert preprocessor.logger is logger
    assert preprocessor._fill_color == (114, 114, 114)
    assert preprocessor._normalize_mean == (0.0, 0.0, 0.0)
    assert preprocessor._normalize_std == (1.0, 1.0, 1.0)
    assert preprocessor._auto_orient is True
