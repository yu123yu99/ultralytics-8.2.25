from __future__ import annotations

from yolov8.core import model_pruning as compatibility_module
from yolov8.optimization import pruner as canonical_module


def test_core_pruning_imports_resolve_to_verified_implementation() -> None:
    assert compatibility_module.ModelPruner is canonical_module.ModelPruner
    assert compatibility_module.Pruner is canonical_module.Pruner
    assert compatibility_module.ChannelPruner is canonical_module.ChannelPruner
    assert compatibility_module.__all__ == [
        "ModelPruner",
        "Pruner",
        "ChannelPruner",
    ]
    assert not hasattr(compatibility_module.ModelPruner, "prune_by_l1_norm")
    assert not hasattr(
        compatibility_module.ModelPruner,
        "structured_channel_pruning",
    )
