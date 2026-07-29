import base64
import json
from pathlib import Path

import pytest
from PIL import Image, UnidentifiedImageError

from yolov8.api import grpc_config, grpc_image, grpc_protocol


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _ArrayLike:
    def tolist(self):
        return [1, 2, 3]


class _NamedValue:
    def __str__(self):
        return "named"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_ArrayLike(), [1, 2, 3]),
        (Path("weights/model.pt"), "weights\\model.pt"),
        (_NamedValue(), "named"),
    ],
)
def test_json_default_handles_supported_fallback_values(value, expected):
    assert grpc_protocol.json_default(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (b"abc", b"abc"),
        (bytearray(b"abc"), b"abc"),
        (memoryview(b"abc"), b"abc"),
        (base64.b64encode(b"abc").decode("ascii"), b"abc"),
    ],
)
def test_decode_image_field_accepts_binary_and_base64(value, expected):
    assert grpc_protocol.decode_image_field(value) == expected


@pytest.mark.parametrize("value", [123, object(), "你好"])
def test_decode_image_field_rejects_unsupported_or_non_ascii_values(value):
    with pytest.raises(ValueError):
        grpc_protocol.decode_image_field(value)


def test_load_json_payload_supports_raw_binary_and_plain_text_images():
    binary = b"\xff\xd8\xff"
    plain_text = b"raw-image-placeholder"

    assert grpc_protocol.load_json_payload(b"") == {}
    assert grpc_protocol.load_json_payload(binary) == {"image_data": binary}
    assert grpc_protocol.load_json_payload(plain_text) == {"image_data": plain_text}


def test_load_json_payload_rejects_non_object_json():
    with pytest.raises(ValueError, match="must be an object"):
        grpc_protocol.load_json_payload(b"[]")


def test_deserialize_batch_request_validates_and_decodes_images():
    encoded = base64.b64encode(b"image").decode("ascii")
    request = grpc_protocol.deserialize_batch_request(json.dumps({"images": [encoded]}).encode())

    assert request.images == [b"image"]

    with pytest.raises(ValueError, match="images must be a list"):
        grpc_protocol.deserialize_batch_request(b'{"images": "not-a-list"}')


@pytest.mark.parametrize(
    ("function", "value", "message"),
    [
        (grpc_config.validated_int, "not-int", "must be an integer"),
        (grpc_config.validated_float, "not-float", "must be a number"),
    ],
)
def test_numeric_config_validation_reports_conversion_errors(function, value, message):
    with pytest.raises(ValueError, match=message):
        function("test.value", value, minimum=0)


def test_configured_value_falls_back_only_when_primary_is_empty():
    config = _Config({"primary": "", "fallback": "value", "present": "kept"})

    assert grpc_config.configured_value(config, "primary", "fallback") == "value"
    assert grpc_config.configured_value(config, "present", "fallback") == "kept"


def test_stop_poll_interval_requires_a_positive_configured_value():
    with pytest.raises(ValueError, match="Missing"):
        grpc_config.resolve_stop_poll_interval(_Config({}))
    with pytest.raises(ValueError, match="must be positive"):
        grpc_config.resolve_stop_poll_interval(_Config({"api.grpc.stop_poll_interval_sec": 0}))

    assert grpc_config.resolve_stop_poll_interval(
        _Config({"api.grpc.stop_poll_interval_sec": "0.25"})
    ) == pytest.approx(0.25)


def test_image_decoder_bypasses_ultralytics_lazy_dependency_wrapper():
    import ultralytics.utils.patches as ultralytics_patches

    assert Image.open is ultralytics_patches.image_open
    assert grpc_image.resolve_pillow_open() is ultralytics_patches._image_open

    with pytest.raises(UnidentifiedImageError):
        grpc_image.decode_image_payload(
            b"not-an-image",
            max_image_bytes=1024,
            max_image_pixels=1024,
        )
