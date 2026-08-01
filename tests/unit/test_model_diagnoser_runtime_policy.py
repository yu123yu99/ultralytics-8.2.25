from __future__ import annotations

import pytest
import torch.nn as nn

from yolov8.optimization.model_diagnoser import ModelDiagnoser


def _config(tmp_path):
    return {
        "prediction": {
            "conf": 0.25,
            "iou": 0.45,
            "device": "cpu",
            "imgsz": 16,
            "half_precision": False,
            "max_det": 300,
        },
        "paths": {"output": str(tmp_path)},
    }


def test_model_diagnoser_uses_runtime_and_unwraps_torch_model(tmp_path):
    network = nn.Sequential(nn.Conv2d(3, 4, kernel_size=1))
    config = _config(tmp_path)

    class YoloLikeWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = network

    class Runtime:
        def __init__(self):
            self.model = YoloLikeWrapper()
            self.loaded = []
            self.closed = False

        def load(self, path, *, device=None):
            self.loaded.append((path, device))

        def close(self):
            self.closed = True

        release = close

    runtime = Runtime()
    diagnoser = ModelDiagnoser(
        "model.pt",
        cfg=config,
        runtime_factory=lambda runtime_config: (
            runtime
            if runtime_config is config
            else pytest.fail("unexpected runtime config")
        ),
    )

    assert diagnoser._get_yolo_model() is runtime
    assert diagnoser._get_torch_model() is network
    assert runtime.loaded == [("model.pt", "cpu")]

    diagnoser.close()
    assert runtime.closed is True
    assert diagnoser._yolo_model is None
    assert diagnoser._torch_model is None


def test_model_diagnoser_releases_runtime_after_load_failure(tmp_path):
    class FailingRuntime:
        def __init__(self):
            self.released = False

        def load(self, _path, *, device=None):
            raise RuntimeError(f"load failed on {device}")

        def release(self):
            self.released = True

    runtime = FailingRuntime()
    diagnoser = ModelDiagnoser(
        "model.pt",
        cfg=_config(tmp_path),
        runtime_factory=lambda _config: runtime,
    )

    with pytest.raises(RuntimeError, match="load failed on cpu"):
        diagnoser._get_yolo_model()

    assert runtime.released is True


def test_model_diagnoser_releases_incompatible_runtime_model(tmp_path):
    class IncompatibleRuntime:
        def __init__(self):
            self.model = object()
            self.released = False

        def load(self, _path, *, device=None):
            assert device == "cpu"

        def release(self):
            self.released = True

    runtime = IncompatibleRuntime()
    diagnoser = ModelDiagnoser(
        "model.onnx",
        cfg=_config(tmp_path),
        runtime_factory=lambda _config: runtime,
    )

    with pytest.raises(TypeError, match="PyTorch nn.Module"):
        diagnoser._get_torch_model()

    assert runtime.released is True
    assert diagnoser._yolo_model is None
    assert diagnoser._torch_model is None
