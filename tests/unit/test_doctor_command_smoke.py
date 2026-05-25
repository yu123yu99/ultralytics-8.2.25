import argparse
import importlib
import json
import shutil
import sys
import types
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DummyConfig:
    def __init__(self, values, config_file, defaults_file):
        self._values = values
        self._config_file = config_file
        self._defaults_file = defaults_file

    def get(self, key, default=None):
        value = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def _load_doctor_module(monkeypatch, cfg):
    config_module = types.ModuleType("yolov8.utils.config")
    config_module.get_config = lambda *_args, **_kwargs: cfg
    config_module.get_env_manager = lambda: types.SimpleNamespace(
        check_gpu=lambda: {"available": False, "error": "mock gpu unavailable"}
    )

    migration_module = types.ModuleType("yolov8.utils.config_migration")
    migration_module.ALIAS_TO_CANONICAL = {
        "inference.conf_threshold": "prediction.conf",
    }

    inference_module = types.ModuleType("yolov8.utils.inference_config")
    inference_module.get_inference_model_path = lambda _cfg: _cfg.get("prediction.model_path", "weights.pt")

    monkeypatch.setitem(sys.modules, "yolov8.utils.config", config_module)
    monkeypatch.setitem(sys.modules, "yolov8.utils.config_migration", migration_module)
    monkeypatch.setitem(sys.modules, "yolov8.utils.inference_config", inference_module)
    monkeypatch.delitem(sys.modules, "yolov8.commands.base", raising=False)
    monkeypatch.delitem(sys.modules, "yolov8.commands.doctor", raising=False)

    return importlib.import_module("yolov8.commands.doctor")


def test_doctor_command_outputs_json_and_warns_on_legacy_keys(monkeypatch, capsys):
    temp_path = PROJECT_ROOT / "tests" / ".tmp_doctor_smoke" / uuid.uuid4().hex
    temp_path.mkdir(parents=True, exist_ok=True)

    try:
        config_file = temp_path / "config.yaml"
        defaults_file = temp_path / "defaults.yaml"
        model_file = temp_path / "weights.pt"

        config_file.write_text("inference:\n  conf_threshold: 0.61\n", encoding="utf-8")
        defaults_file.write_text("version: 1.0.0\n", encoding="utf-8")
        model_file.write_text("stub", encoding="utf-8")

        cfg = DummyConfig(
            {"prediction": {"model_path": str(model_file)}},
            config_file,
            defaults_file,
        )
        module = _load_doctor_module(monkeypatch, cfg)
        monkeypatch.setattr(module.importlib.util, "find_spec", lambda _name: object())

        command = module.DoctorCommand()
        exit_code = command.execute(argparse.Namespace(config="config.yaml", json=True, strict=False))

        payload = json.loads(capsys.readouterr().out)
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)

    assert exit_code == 0
    assert payload["summary"]["failed"] == 0
    assert any(item["name"] == "model_path" and item["status"] == "pass" for item in payload["checks"])
    assert any(item["name"] == "legacy_config_keys" and item["status"] == "warn" for item in payload["checks"])
