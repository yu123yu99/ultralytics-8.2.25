"""Factory for the optional adaptive inference batch optimizer."""

from __future__ import annotations

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from yolov8.utils.model.batch_optimizer import (  # type: ignore
        BatchConfig,
        BatchOptimizer,
    )
except ImportError:
    BatchOptimizer = None  # type: ignore[assignment,misc]
    BatchConfig = None  # type: ignore[assignment,misc]

try:
    from yolov8.utils.common.standardized_logger import get_logger

    _logger = get_logger(__name__)
except Exception:
    import logging

    _logger = logging.getLogger(__name__)


def init_batch_optimizer(config, device, logger_instance=None):
    """Create an enabled GPU batch optimizer, or return ``None`` safely."""
    log = logger_instance if logger_instance is not None else _logger

    try:
        if BatchConfig is None:
            log.warning("Batch optimizer configuration is unavailable; using default inference")
            return None
        if not BatchConfig.enabled_from_config(config):
            return None

        device_str = str(device).strip().lower()
        if device_str == "cpu" or device_str.startswith("cpu:"):
            log.debug("Batch optimization is disabled for CPU inference")
            return None

        if torch is None or BatchOptimizer is None:
            log.warning("Batch optimizer dependencies are unavailable; using default inference")
            return None

        batch_config = BatchConfig.from_config(config)
        torch_device = torch.device(
            device if isinstance(device, str) else f"cuda:{device}"
        )
        optimizer = BatchOptimizer(device=torch_device, config=batch_config)
        log.info(
            "Batch optimizer enabled with initial batch size %s",
            batch_config.initial_batch_size,
        )
        return optimizer
    except Exception as exc:
        log.warning(
            "Batch optimizer initialization failed; using default inference: %s",
            exc,
        )
        return None


__all__ = ["init_batch_optimizer", "BatchOptimizer", "BatchConfig", "torch"]
