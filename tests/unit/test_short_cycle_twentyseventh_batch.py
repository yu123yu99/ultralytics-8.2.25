from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.error_messages: list[str] = []
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.debug_messages.append(text)

    def error(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.error_messages.append(text)

    def info(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.info_messages.append(text)

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )


def test_deployer_load_config_normalizes_string_booleans_and_bad_numbers():
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    manager = object.__new__(UnifiedEdgeDeployer)
    manager.config = DictConfig(
        {
            "deployment.target_platform": "",
            "deployment.max_memory": "not-a-number",
            "deployment.optimization.quantization": "",
            "deployment.optimization.pruning": "yes",
            "deployment.optimization.tensorrt": "false",
            "deployment.optimization.onnx": "ON",
            "deployment.optimization.openvino": "0",
            "deployment.optimization.fp16": "true",
            "deployment.package_name": "  edge_pkg  ",
            "deployment.include_dependencies": "no",
            "deployment.compress": "1",
            "edge.auto_detect": "false",
        }
    )
    manager.logger = TestLogger()

    manager._load_deployment_config()

    assert manager.target_platform == "edge"
    assert manager.max_memory == 1024
    assert manager.quantization == "int8"
    assert manager.pruning is True
    assert manager.tensorrt is False
    assert manager.onnx is True
    assert manager.openvino is False
    assert manager.fp16 is True
    assert manager.package_name == "edge_pkg"
    assert manager.include_dependencies is False
    assert manager.compress is True
    assert manager._get_auto_detect_setting() is False


def test_deployer_create_package_rejects_empty_packager_path(tmp_path):
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    class EmptyPackager:
        def create_package(self, **_kwargs):
            return "   "

    manager = object.__new__(UnifiedEdgeDeployer)
    manager.logger = TestLogger()
    manager.package_name = "edge_pkg"
    manager.include_dependencies = True
    manager.compress = False
    manager.packager = EmptyPackager()
    manager.optimize_model = lambda model_path=None, run_benchmark=False: str(
        tmp_path / "model.onnx"
    )

    with pytest.raises(RuntimeError, match="empty path"):
        manager.create_deployment_package("weights.pt")


def test_validation_utils_coerces_tuple_and_bytes_versions(monkeypatch):
    from yolov8.deployment.validation_utils import (
        validate_deployment_environment,
    )

    versions = {
        "torch": (1, 12, 0),
        "ultralytics": b"7.9.0",
        "numpy": (1, 20, 0),
        "cv2": b"4.4.0",
        "tensorrt": (7, 0, 0),
        "openvino": b"2023.3.0",
    }

    unified = ModuleType("yolov8.utils.unified_error_handler")
    unified.safe_import = lambda name, _pkg, _logger: SimpleNamespace(
        __version__=versions[name]
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.utils.unified_error_handler",
        unified,
    )
    logger = TestLogger()

    validate_deployment_environment(logger)

    warning_text = "\n".join(logger.warning_messages)
    assert "PyTorch version too low" in warning_text
    assert "Ultralytics YOLO version too low" in warning_text
    assert "NumPy version too low" in warning_text
    assert "OpenCV version too low" in warning_text
    assert "TensorRT version might be low" in warning_text
    assert "OpenVINO version might be low" in warning_text


def test_validation_utils_empty_versions_do_not_emit_parse_warnings(
    monkeypatch,
) -> None:
    from yolov8.deployment.validation_utils import (
        validate_deployment_environment,
    )

    unified = ModuleType("yolov8.utils.unified_error_handler")
    unified.safe_import = lambda _name, _pkg, _logger: SimpleNamespace(
        __version__=""
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.utils.unified_error_handler",
        unified,
    )
    monkeypatch.setitem(
        sys.modules,
        "tensorrt",
        SimpleNamespace(__version__="8.6.0"),
    )
    monkeypatch.setitem(
        sys.modules,
        "openvino",
        SimpleNamespace(__version__="2024.1.0"),
    )
    logger = TestLogger()

    validate_deployment_environment(logger)

    assert any(
        "All necessary dependencies" in message
        for message in logger.info_messages
    )
    assert "version too low" not in "\n".join(logger.warning_messages)
