from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from yolov8.deployment.tensorrt_validation import (
    TensorRTValidationSettings,
    load_tensorrt_validation_settings,
    validate_tensorrt_engine,
)


def _settings(**overrides) -> TensorRTValidationSettings:
    values = {
        "minimum_engine_bytes": 1,
        "minimum_inputs": 1,
        "minimum_outputs": 1,
    }
    values.update(overrides)
    return TensorRTValidationSettings(**values)


def _fake_tensorrt(engine):
    class Logger:
        ERROR = 1

        def __init__(self, severity):
            self.severity = severity

    class Runtime:
        def __init__(self, logger):
            self.logger = logger

        def deserialize_cuda_engine(self, payload):
            assert payload == b"engine"
            return engine

    return SimpleNamespace(
        __version__="10.13.0",
        Logger=Logger,
        Runtime=Runtime,
        TensorIOMode=SimpleNamespace(INPUT="input", OUTPUT="output"),
    )


def test_load_validation_settings_requires_positive_config_values():
    config = {
        "optimization": {
            "tensorrt_validation": {
                "minimum_engine_bytes": 1024,
                "minimum_inputs": 1,
                "minimum_outputs": 2,
            }
        }
    }

    assert load_tensorrt_validation_settings(config) == TensorRTValidationSettings(
        minimum_engine_bytes=1024,
        minimum_inputs=1,
        minimum_outputs=2,
    )
    config["optimization"]["tensorrt_validation"]["minimum_inputs"] = 0
    with pytest.raises(ValueError, match="minimum_inputs"):
        load_tensorrt_validation_settings(config)


def test_validate_tensorrt_10_engine_deserializes_and_collects_io(tmp_path, monkeypatch):
    engine_path = tmp_path / "model.engine"
    metadata = json.dumps({"task": "detect", "imgsz": [32, 32]}).encode("utf-8")
    engine_path.write_bytes(
        len(metadata).to_bytes(4, byteorder="little", signed=True)
        + metadata
        + b"engine"
    )

    class Engine:
        num_io_tensors = 2

        @staticmethod
        def get_tensor_name(index):
            return ("images", "output0")[index]

        @staticmethod
        def get_tensor_mode(name):
            return "input" if name == "images" else "output"

        @staticmethod
        def get_tensor_dtype(_name):
            return "DataType.HALF"

        @staticmethod
        def get_tensor_shape(name):
            return (-1, 3, 32, 32) if name == "images" else (-1, 84, 21)

        @staticmethod
        def create_execution_context():
            return object()

    monkeypatch.setitem(sys.modules, "tensorrt", _fake_tensorrt(Engine()))

    result = validate_tensorrt_engine(engine_path, _settings())

    assert result.input_count == 1
    assert result.output_count == 1
    assert result.dynamic_input_count == 1
    assert result.context_created is True
    assert result.metadata_present is True
    assert result.serialized_size_bytes == len(b"engine")
    assert [tensor.name for tensor in result.tensors] == ["images", "output0"]


def test_validate_legacy_binding_engine_and_reject_missing_context(tmp_path, monkeypatch):
    engine_path = tmp_path / "legacy.engine"
    engine_path.write_bytes(b"engine")

    class Engine:
        num_bindings = 2

        @staticmethod
        def get_binding_name(index):
            return ("images", "output0")[index]

        @staticmethod
        def binding_is_input(index):
            return index == 0

        @staticmethod
        def get_binding_dtype(_index):
            return "DataType.FLOAT"

        @staticmethod
        def get_binding_shape(index):
            return (1, 3, 32, 32) if index == 0 else (1, 84, 21)

        @staticmethod
        def create_execution_context():
            return None

    monkeypatch.setitem(sys.modules, "tensorrt", _fake_tensorrt(Engine()))

    with pytest.raises(RuntimeError, match="returned no context"):
        validate_tensorrt_engine(engine_path, _settings())


def test_validate_engine_rejects_small_or_invalid_serialized_artifact(tmp_path, monkeypatch):
    engine_path = tmp_path / "invalid.engine"
    engine_path.write_bytes(b"engine")

    with pytest.raises(RuntimeError, match="smaller than"):
        validate_tensorrt_engine(
            engine_path,
            _settings(minimum_engine_bytes=engine_path.stat().st_size + 1),
        )

    monkeypatch.setitem(sys.modules, "tensorrt", _fake_tensorrt(None))
    with pytest.raises(RuntimeError, match="returned no engine"):
        validate_tensorrt_engine(engine_path, _settings())
