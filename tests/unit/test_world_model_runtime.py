from types import SimpleNamespace
import sys

import pytest
import torch

from yolov8.models.yolov8.world import WorldModel


class _TextModel:
    @staticmethod
    def tokenize(classes):
        return torch.arange(1, len(classes) + 1, dtype=torch.float32).reshape(-1, 1)

    @staticmethod
    def encode_text(tokens):
        return tokens.repeat(1, 512)


def _world_model():
    return WorldModel("yolov8s-world.yaml", nc=2, verbose=False)


def test_world_model_requires_classes_before_public_inference():
    model = _world_model().eval()

    with pytest.raises(RuntimeError, match="call set_classes"):
        model(torch.zeros(1, 3, 64, 64))


def test_world_model_set_classes_encodes_text_without_rebuilding_head(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "ultralytics.nn.text_model",
        SimpleNamespace(build_text_model=lambda *_args, **_kwargs: _TextModel()),
    )
    model = _world_model().eval()
    head = model.model[-1]
    parameter_count = sum(parameter.numel() for parameter in head.parameters())

    model.set_classes(["person", "bus"], batch=1)
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 64, 64))

    assert model.model[-1] is head
    assert sum(parameter.numel() for parameter in head.parameters()) == parameter_count
    assert model.names == {0: "person", 1: "bus"}
    assert model.txt_feats.shape == (1, 2, 512)
    assert isinstance(output, tuple)
    assert output[0].shape[:2] == (1, 6)


def test_world_model_rejects_mismatched_text_feature_batch():
    model = _world_model().eval()
    image = torch.zeros(2, 3, 64, 64)
    text_features = torch.ones(3, 2, 512)

    with pytest.raises(ValueError, match="batch size"):
        model.predict(image, txt_feats=text_features)
