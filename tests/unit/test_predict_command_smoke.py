import argparse
import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest


def _load_predict_module(monkeypatch, cfg, engine_calls):
    config_module = types.ModuleType("yolov8.utils.config")
    config_module.get_config = lambda *_args, **_kwargs: cfg

    helper_module = types.ModuleType("yolov8.utils.inference_config")
    helper_module.get_inference_model_path = lambda _cfg: "weights.pt"
    helper_module.get_inference_output_dir = lambda _cfg: "runs/predict"

    engine_module = types.ModuleType("yolov8.core.inference.inference_engine")

    class DummyEngine:
        def __init__(self, _cfg):
            self.cfg = _cfg

        def load_model(self, path=None):
            engine_calls["load_model"] = path
            if engine_calls.get("load_error") is not None:
                raise engine_calls["load_error"]

        def predict(self, source, **kwargs):
            engine_calls["predict"] = (source, kwargs)
            if engine_calls.get("predict_error") is not None:
                raise engine_calls["predict_error"]
            return types.SimpleNamespace(detections=[], inference_time_ms=1.0)

        def release(self):
            engine_calls["release_count"] = engine_calls.get("release_count", 0) + 1

    engine_module.InferenceEngine = DummyEngine

    monkeypatch.setitem(sys.modules, "yolov8.utils.config", config_module)
    monkeypatch.setitem(sys.modules, "yolov8.utils.inference_config", helper_module)
    monkeypatch.setitem(sys.modules, "yolov8.core.inference.inference_engine", engine_module)
    monkeypatch.delitem(sys.modules, "yolov8.commands.base", raising=False)
    monkeypatch.delitem(sys.modules, "yolov8.commands.predict", raising=False)

    return importlib.import_module("yolov8.commands.predict")


def test_predict_command_uses_unified_helpers(monkeypatch):
    cfg = MagicMock()
    cfg.override = MagicMock()
    engine_calls = {}
    module = _load_predict_module(monkeypatch, cfg, engine_calls)

    command = module.PredictCommand()
    args = argparse.Namespace(source="0", config="config.yaml", conf=0.61, save=False)

    exit_code = command.execute(args)

    assert exit_code == 0
    assert engine_calls["load_model"] is None
    assert engine_calls["predict"] == (0, {"conf": 0.61})
    assert engine_calls["release_count"] == 1
    cfg.override.assert_called_once_with("prediction.conf", 0.61)


def test_predict_command_preserves_explicit_model_override(monkeypatch):
    cfg = MagicMock()
    engine_calls = {}
    module = _load_predict_module(monkeypatch, cfg, engine_calls)
    command = module.PredictCommand()
    args = argparse.Namespace(
        source="image.jpg",
        config="config.yaml",
        model="weights/explicit.onnx",
        conf=None,
        save=False,
    )

    assert command.execute(args) == 0
    assert engine_calls["load_model"] == "weights/explicit.onnx"
    assert engine_calls["release_count"] == 1


@pytest.mark.parametrize("failure_stage", ("load", "predict"))
def test_predict_command_releases_engine_after_failure(monkeypatch, failure_stage):
    cfg = MagicMock()
    engine_calls = {}
    engine_calls[f"{failure_stage}_error"] = RuntimeError(
        f"{failure_stage} failed"
    )
    module = _load_predict_module(monkeypatch, cfg, engine_calls)
    command = module.PredictCommand()
    args = argparse.Namespace(
        source="image.jpg",
        config="config.yaml",
        conf=None,
        save=False,
    )

    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        command.execute(args)

    assert engine_calls["release_count"] == 1
