"""Compatibility imports for the verified structural pruning implementation."""

from yolov8.optimization.pruner import ChannelPruner, ModelPruner, Pruner

__all__ = ["ModelPruner", "Pruner", "ChannelPruner"]
