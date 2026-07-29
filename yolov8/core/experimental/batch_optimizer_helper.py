"""Backward-compatible import for the canonical batch optimizer helper."""

from yolov8.core.batch_optimizer_helper import (
    BatchConfig,
    BatchOptimizer,
    init_batch_optimizer,
    torch,
)


__all__ = [
    "BatchConfig",
    "BatchOptimizer",
    "init_batch_optimizer",
    "torch",
]
