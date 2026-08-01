import importlib.util
import sys
import types
from pathlib import Path

import pytest

from yolov8.cli import COMMANDS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAIN_PATH = PROJECT_ROOT / "main.py"


class DummyConfig:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def _load_main_module(monkeypatch, cfg, calls):
    config_manager_module = types.ModuleType("yolov8.utils.config_manager")
    config_manager_module.ConfigManager = lambda *_args, **_kwargs: cfg

    inference_config_module = types.ModuleType("yolov8.utils.inference_config")
    inference_config_module.get_inference_model_path = lambda _cfg: _cfg.get("model.weights_path", "weights.pt")
    inference_config_module.build_inference_params = lambda _cfg: {
        "conf": _cfg.get("prediction.conf", 0.25),
        "iou": _cfg.get("prediction.iou", 0.45),
    }

    predict_module = types.ModuleType("yolov8.core.predict")
    predict_module.main = lambda **kwargs: calls.setdefault("predict", kwargs)

    api_server_module = types.ModuleType("yolov8.api.server")
    api_server_module.start_server = lambda config: calls.setdefault("api", config)

    monkeypatch.setitem(sys.modules, "yolov8.utils.config_manager", config_manager_module)
    monkeypatch.setitem(sys.modules, "yolov8.utils.inference_config", inference_config_module)
    monkeypatch.setitem(sys.modules, "yolov8.core.predict", predict_module)
    monkeypatch.setitem(sys.modules, "yolov8.api.server", api_server_module)

    spec = importlib.util.spec_from_file_location("testable_main_module", MAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_main_infer_dispatches_to_predict_pipeline(monkeypatch):
    cfg = DummyConfig(
        {
            "app.mode": "infer",
            "inference.source": "demo.jpg",
            "model.weights_path": "weights.pt",
            "prediction.conf": 0.33,
            "prediction.iou": 0.44,
        }
    )
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)

    monkeypatch.setattr(sys, "argv", ["main.py"])
    module.main()

    assert calls["predict"] == {
        "source": "demo.jpg",
        "model": "weights.pt",
        "conf": 0.33,
        "iou": 0.44,
    }


def test_main_api_dispatches_to_start_server(monkeypatch):
    cfg = DummyConfig({"app.mode": "api"})
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)

    monkeypatch.setattr(sys, "argv", ["main.py"])
    module.main()

    assert calls["api"] is cfg


def test_main_initializes_utf8_standard_streams(monkeypatch):
    cfg = DummyConfig({"app.mode": "api"})
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)
    monkeypatch.setattr(
        module,
        "configure_utf8_standard_streams",
        lambda: calls.setdefault("stdio", True),
    )
    monkeypatch.setattr(sys, "argv", ["main.py"])

    module.main()

    assert calls["stdio"] is True


@pytest.mark.parametrize(
    ("argv", "expected_text"),
    [
        (["main.py", "api", "--help"], "REST API"),
        (["main.py", "--api", "--help"], "REST API"),
        (["main.py", "gui", "--help"], "PySide6 GUI"),
        (["main.py", "--gui", "--help"], "PySide6 GUI"),
        (["main.py", "infer", "--help"], "config.yaml"),
        (["main.py", "--infer", "--help"], "config.yaml"),
        (["main.py", "val", "--help"], "config.yaml"),
        (["main.py", "--val", "--help"], "config.yaml"),
        (["main.py", "--train", "--help"], "config.yaml"),
    ],
)
def test_main_legacy_mode_help_exits_without_starting_runtime(monkeypatch, capsys, argv, expected_text):
    cfg = DummyConfig({"app.mode": None})
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)

    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "usage: main.py" in output
    assert expected_text in output
    assert calls == {}


def test_main_train_dispatches_to_trainer(monkeypatch):
    cfg = DummyConfig({"app.mode": "train"})
    calls = {}

    trainer_module = types.ModuleType("yolov8.core.trainer")

    class DummyTrainer:
        def __init__(self, current_cfg):
            calls["train_cfg"] = current_cfg

        def run(self):
            calls["train_ran"] = True

    trainer_module.YOLOTrainer = DummyTrainer
    monkeypatch.setitem(sys.modules, "yolov8.core.trainer", trainer_module)

    module = _load_main_module(monkeypatch, cfg, calls)

    monkeypatch.setattr(sys, "argv", ["main.py"])
    module.main()

    assert calls["train_cfg"] is cfg
    assert calls["train_ran"] is True


def test_main_help_dispatches_to_cli(monkeypatch):
    cfg = DummyConfig({"app.mode": None})
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)

    cli_module = types.ModuleType("yolov8.cli")

    def fake_cli(argv):
        calls["cli"] = list(argv)
        return 0

    cli_module.main = fake_cli
    cli_module.COMMANDS = COMMANDS
    monkeypatch.setitem(sys.modules, "yolov8.cli", cli_module)
    monkeypatch.setattr(sys, "argv", ["main.py", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 0
    assert calls["cli"] == ["--help"]


def test_main_regular_cli_subcommand_dispatches_to_cli(monkeypatch):
    cfg = DummyConfig({"app.mode": None})
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)

    cli_module = types.ModuleType("yolov8.cli")

    def fake_cli(argv):
        calls["cli"] = list(argv)
        return 0

    cli_module.main = fake_cli
    cli_module.COMMANDS = COMMANDS
    monkeypatch.setitem(sys.modules, "yolov8.cli", cli_module)
    monkeypatch.setattr(sys, "argv", ["main.py", "doctor"])

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 0
    assert calls["cli"] == ["doctor"]


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_main_public_cli_help_subcommands_dispatch_to_cli(monkeypatch, command):
    cfg = DummyConfig({"app.mode": None})
    calls = {}
    module = _load_main_module(monkeypatch, cfg, calls)

    cli_module = types.ModuleType("yolov8.cli")

    def fake_cli(argv):
        calls["cli"] = list(argv)
        return 0

    cli_module.main = fake_cli
    cli_module.COMMANDS = COMMANDS
    monkeypatch.setitem(sys.modules, "yolov8.cli", cli_module)
    monkeypatch.setattr(sys, "argv", ["main.py", command, "--help"])

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 0
    assert calls["cli"] == [command, "--help"]
