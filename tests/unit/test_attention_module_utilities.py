from __future__ import annotations

import builtins
import importlib
import json

import pytest
import torch
import torch.nn as nn

from yolov8.attention_modules import config_history as config_history_module
from yolov8.attention_modules import attention_visualizer as attention_visualizer_module
from yolov8.attention_modules.attention_combiner import ParallelAttentionCombiner
from yolov8.attention_modules.attention_utils import register_attention_to_layers
from yolov8.attention_modules.config_history import AttentionConfigHistory
from yolov8.attention_modules.remover import (
    remove_all_attention,
    remove_attention_from_model,
)
from yolov8.attention_modules.smart_suggestions import analyze_history_performance


class ScaleModule(nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


class ChannelAwareAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class DummyYoloModel:
    def __init__(self) -> None:
        self.model = type("InnerModel", (), {})()
        self.model.model = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(3, 4, kernel_size=1)),
                nn.Sequential(nn.Conv2d(4, 8, kernel_size=1)),
            ]
        )


def test_attention_visualizer_does_not_require_matplotlib(monkeypatch) -> None:
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise AssertionError("attention visualization must not import matplotlib")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    reloaded = importlib.reload(attention_visualizer_module)

    assert reloaded.VISUALIZATION_AVAILABLE is True


def test_attention_history_analysis_accepts_injected_manager() -> None:
    class HistoryManager:
        @staticmethod
        def get_history():
            return [
                {
                    "config": {"modules": ["eca"], "combination_type": "serial"},
                    "metadata": {"mAP": 0.8, "accuracy": 0.7},
                }
            ]

    result = analyze_history_performance(HistoryManager())

    assert result["total_configs"] == 1
    assert result["module_performance"]["eca"] > 0


def test_attention_config_history_uses_unique_ids_within_same_second(
    monkeypatch, tmp_path
) -> None:
    class FixedDatetime:
        @classmethod
        def now(cls):
            return cls()

        def strftime(self, fmt: str) -> str:
            return "20260526_090000"

        def isoformat(self) -> str:
            return "2026-05-26T09:00:00"

    monkeypatch.setattr(config_history_module, "datetime", FixedDatetime)
    history = AttentionConfigHistory(str(tmp_path / "history.json"))

    first_id = history.add_config({"modules": ["se"]})
    second_id = history.add_config({"modules": ["cbam"]})

    assert first_id != second_id
    assert history.get_config(first_id) == {"modules": ["se"]}
    assert history.get_config(second_id) == {"modules": ["cbam"]}


def test_attention_config_history_limit_zero_returns_empty(tmp_path) -> None:
    history = AttentionConfigHistory(str(tmp_path / "history.json"))
    history.add_config({"modules": ["se"]})

    assert history.get_history(limit=0) == []


def test_attention_config_history_ignores_non_list_history_file(tmp_path) -> None:
    history_file = tmp_path / "history.json"
    history_file.write_text(json.dumps({"bad": "shape"}), encoding="utf-8")

    history = AttentionConfigHistory(str(history_file))
    config_id = history.add_config({"modules": ["se"]})

    assert history.get_config(config_id) == {"modules": ["se"]}


def test_attention_config_history_default_file_uses_configured_path(
    monkeypatch, tmp_path
) -> None:
    configured_path = tmp_path / "attention" / "history.json"

    class ConfiguredPathHelper:
        def get_path(self, key: str, default: str = "", create: bool = False):
            assert key == "paths.attention_history.file"
            assert default
            assert create is False
            return configured_path

    monkeypatch.setattr(
        config_history_module, "_get_path_helper", lambda: ConfiguredPathHelper()
    )

    history = AttentionConfigHistory()

    assert history.history_file == configured_path


def test_parallel_attention_combiner_rejects_empty_modules() -> None:
    with pytest.raises(ValueError, match="attention_modules"):
        ParallelAttentionCombiner([], fusion="add", channels=4)


def test_parallel_attention_combiner_rejects_unknown_fusion() -> None:
    with pytest.raises(ValueError, match="fusion"):
        ParallelAttentionCombiner([ScaleModule(1.0)], fusion="multiply", channels=4)


def test_parallel_attention_combiner_adds_parallel_outputs() -> None:
    combiner = ParallelAttentionCombiner(
        [ScaleModule(1.0), ScaleModule(2.0)], fusion="add", channels=4
    )
    x = torch.ones(1, 4, 3, 3)

    y = combiner(x)

    torch.testing.assert_close(y, torch.full_like(x, 3.0))


def test_register_attention_to_layers_rejects_negative_indices() -> None:
    model = DummyYoloModel()

    register_attention_to_layers(
        model, ChannelAwareAttention, "Demo", default_indices=[-1]
    )

    assert not hasattr(model.model.model[-1], "demo_attention")
    assert not hasattr(model, "_attention_hooks")


def test_register_attention_to_layers_uses_inferred_channels_and_skips_duplicates() -> (
    None
):
    model = DummyYoloModel()

    register_attention_to_layers(
        model, ChannelAwareAttention, "Demo", default_indices=[0]
    )
    register_attention_to_layers(
        model, ChannelAwareAttention, "Demo", default_indices=[0]
    )

    layer = model.model.model[0]
    assert layer.demo_attention.channels == 4
    assert len(model._attention_hooks) == 1


def test_remove_attention_detaches_only_selected_layer_hooks() -> None:
    model = DummyYoloModel()
    register_attention_to_layers(
        model,
        ChannelAwareAttention,
        "Demo",
        default_indices=[0, 1],
    )
    first_layer, second_layer = model.model.model

    assert len(model._attention_hooks) == 2
    assert len(first_layer._forward_hooks) == 1
    assert len(second_layer._forward_hooks) == 1

    removed = remove_attention_from_model(model, layer_indices=[0])

    assert removed == 1
    assert not hasattr(first_layer, "demo_attention")
    assert hasattr(second_layer, "demo_attention")
    assert len(model._attention_hooks) == 1
    assert len(first_layer._forward_hooks) == 0
    assert len(second_layer._forward_hooks) == 1

    assert remove_all_attention(model) == 1
    assert not hasattr(second_layer, "demo_attention")
    assert model._attention_hooks == []
    assert len(second_layer._forward_hooks) == 0
