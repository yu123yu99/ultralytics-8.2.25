import argparse
import importlib
import sys
import types
from unittest.mock import MagicMock


def _load_train_module(monkeypatch, cfg, trainer_calls):
    config_module = types.ModuleType("yolov8.utils.config")
    config_module.get_config = lambda *_args, **_kwargs: cfg

    trainer_module = types.ModuleType("yolov8.core.trainer")

    class DummyTrainer:
        def __init__(self, current_cfg):
            trainer_calls["cfg"] = current_cfg

        def run(self):
            trainer_calls["ran"] = True

    trainer_module.YOLOTrainer = DummyTrainer

    monkeypatch.setitem(sys.modules, "yolov8.utils.config", config_module)
    monkeypatch.setitem(sys.modules, "yolov8.core.trainer", trainer_module)
    monkeypatch.delitem(sys.modules, "yolov8.commands.base", raising=False)
    monkeypatch.delitem(sys.modules, "yolov8.commands.train", raising=False)

    return importlib.import_module("yolov8.commands.train")


def test_train_command_overrides_training_device(monkeypatch):
    cfg = MagicMock()
    cfg.override = MagicMock()
    trainer_calls = {}
    module = _load_train_module(monkeypatch, cfg, trainer_calls)

    command = module.TrainCommand()
    args = argparse.Namespace(config="config.yaml", epochs=None, batch=None, resume=False, device="cpu")

    exit_code = command.execute(args)

    assert exit_code == 0
    assert trainer_calls["cfg"] is cfg
    assert trainer_calls["ran"] is True
    cfg.override.assert_any_call("training.device", "cpu")
