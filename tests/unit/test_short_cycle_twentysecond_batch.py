from __future__ import annotations

import argparse
import sys
from types import ModuleType

import pytest


class TestLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.infos.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def test_deploy_command_uses_unified_package_flow(monkeypatch) -> None:
    from yolov8.commands.deploy import DeployCommand
    from yolov8.utils import config as config_module

    created = []

    class FakeConfig:
        def get(self, key, default=None):
            return {"model.weights_path": "weights/best.pt"}.get(key, default)

    class FakeDeployer:
        def __init__(self, config_path):
            self.config_path = config_path
            self.onnx = True
            self.tensorrt = False
            self.openvino = False
            self.fp16 = False
            created.append(self)

        def create_deployment_package(self, model_path, run_benchmark=False):
            self.model_path = model_path
            self.run_benchmark = run_benchmark
            return "deploy/package"

    deployer_module = ModuleType("yolov8.deployment.deployer")
    deployer_module.UnifiedEdgeDeployer = FakeDeployer
    monkeypatch.setitem(
        sys.modules,
        "yolov8.deployment.deployer",
        deployer_module,
    )
    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda config: FakeConfig(),
    )

    args = argparse.Namespace(
        config="custom.yaml",
        format="openvino",
        half=True,
        dynamic=True,
    )

    assert DeployCommand().execute(args) == 0
    assert len(created) == 1
    assert created[0].config_path == "custom.yaml"
    assert created[0].model_path == "weights/best.pt"
    assert created[0].run_benchmark is False
    assert created[0].onnx is False
    assert created[0].tensorrt is False
    assert created[0].openvino is True
    assert created[0].fp16 is True


def test_deploy_command_rejects_missing_weights(monkeypatch) -> None:
    from yolov8.commands.deploy import DeployCommand
    from yolov8.utils import config as config_module

    class FakeConfig:
        def get(self, _key, default=None):
            return default

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda config: FakeConfig(),
    )
    args = argparse.Namespace(
        config="custom.yaml",
        format="onnx",
        half=False,
        dynamic=False,
    )

    assert DeployCommand().execute(args) == 1


def test_unified_deployer_loads_openvino_optimization_flag() -> None:
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    class FakeConfig:
        def get(self, key, default=None):
            values = {
                "deployment.optimization.onnx": False,
                "deployment.optimization.tensorrt": False,
                "deployment.optimization.openvino": True,
            }
            return values.get(key, default)

    deployer = object.__new__(UnifiedEdgeDeployer)
    deployer.config = FakeConfig()
    deployer.logger = TestLogger()

    deployer._load_deployment_config()

    assert deployer.onnx is False
    assert deployer.tensorrt is False
    assert deployer.openvino is True


def test_voc_class_loaders_normalize_yaml_txt_and_reject_bad_roots(
    tmp_path,
) -> None:
    from yolov8.data.voc_converter import (
        load_classes_from_txt,
        load_classes_from_yaml,
    )

    yaml_path = tmp_path / "classes.yaml"
    yaml_path.write_text(
        "names:\n  1: forklift\n  0: person\n",
        encoding="utf-8",
    )
    txt_path = tmp_path / "classes.txt"
    txt_path.write_text("# comment\nperson\n\n forklift \n", encoding="utf-8")
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("names: person\n", encoding="utf-8")

    assert load_classes_from_yaml(str(yaml_path)) == ["person", "forklift"]
    assert load_classes_from_txt(str(txt_path)) == ["person", "forklift"]
    with pytest.raises(ValueError, match="names"):
        load_classes_from_yaml(str(empty_yaml))
    with pytest.raises(ValueError, match="names"):
        load_classes_from_yaml(str(bad_yaml))


def test_voc_convert_dir_counts_missing_empty_and_malformed_inputs(
    tmp_path,
) -> None:
    from yolov8.data.voc_converter import VOCToYOLOConverter

    converter = VOCToYOLOConverter(["person"])
    converter.logger = TestLogger()

    converter.convert_dir(str(tmp_path / "missing"), str(tmp_path / "out"))
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    converter.convert_dir(str(empty_dir), str(tmp_path / "out-empty"))
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "broken.xml").write_text("<annotation>", encoding="utf-8")
    converter.convert_dir(str(bad_dir), str(tmp_path / "out-bad"))

    stats = converter.get_statistics()
    assert stats["total_conversions"] == 3
    assert stats["successful_conversions"] == 0
    assert stats["failed_conversions"] == 3
    assert stats["total_files_converted"] == 0
    assert converter.logger.errors
    assert converter.logger.warnings
