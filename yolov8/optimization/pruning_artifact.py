"""Atomic persistence and semantic validation for pruned checkpoints."""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrunedCheckpointArtifact:
    """Verified metadata for a physically pruned checkpoint."""

    path: Path
    original_bytes: int
    pruned_bytes: int
    original_parameters: int
    pruned_parameters: int

    @property
    def file_reduction_ratio(self) -> float:
        return 1.0 - self.pruned_bytes / self.original_bytes

    @property
    def parameter_reduction_ratio(self) -> float:
        return 1.0 - self.pruned_parameters / self.original_parameters


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _default_loader(path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(path)


def validate_pruned_checkpoint(
    checkpoint_path: str | Path,
    source_path: str | Path,
    *,
    original_parameters: int,
    expected_pruned_parameters: int,
    image_size: int,
    minimum_file_reduction: float,
    loader_factory: Callable[[str], Any] | None = None,
) -> PrunedCheckpointArtifact:
    """Reload a checkpoint and prove size, parameter, and forward contracts."""
    artifact = Path(checkpoint_path).expanduser()
    source = Path(source_path).expanduser()
    if not source.is_file() or source.stat().st_size <= 0:
        raise RuntimeError(f"source checkpoint is missing or empty: {source}")
    if not artifact.is_file() or artifact.stat().st_size <= 0:
        raise RuntimeError(f"pruned checkpoint is missing or empty: {artifact}")
    if artifact.resolve() == source.resolve():
        raise RuntimeError("pruning returned the original checkpoint path")
    if artifact.suffix.lower() != ".pt":
        raise RuntimeError("pruned checkpoint must use the .pt format")

    loader = loader_factory or _default_loader
    try:
        wrapper = loader(str(artifact))
    except Exception as exc:
        raise RuntimeError(f"pruned checkpoint cannot be reloaded: {artifact}") from exc
    module = getattr(wrapper, "model", None)
    if not isinstance(module, torch.nn.Module):
        raise RuntimeError("reloaded pruned checkpoint does not contain a PyTorch model")

    reloaded_parameters = sum(
        parameter.numel()
        for parameter in module.parameters()
    )
    if reloaded_parameters != expected_pruned_parameters:
        raise RuntimeError(
            "reloaded parameter count does not match the pruned model "
            f"({reloaded_parameters} != {expected_pruned_parameters})"
        )
    if reloaded_parameters >= original_parameters:
        raise RuntimeError(
            "reloaded checkpoint did not reduce the physical parameter count"
        )

    module.cpu().eval()
    example = torch.zeros(1, 3, image_size, image_size)
    try:
        with torch.inference_mode():
            outputs = module(example)
    except Exception as exc:
        raise RuntimeError("reloaded pruned checkpoint failed a forward pass") from exc
    tensors = list(_iter_tensors(outputs))
    if not tensors:
        raise RuntimeError("reloaded pruned checkpoint returned no tensors")
    if any(not torch.isfinite(tensor).all().item() for tensor in tensors):
        raise RuntimeError(
            "reloaded pruned checkpoint produced non-finite forward values"
        )

    metadata = PrunedCheckpointArtifact(
        path=artifact.resolve(),
        original_bytes=source.stat().st_size,
        pruned_bytes=artifact.stat().st_size,
        original_parameters=original_parameters,
        pruned_parameters=reloaded_parameters,
    )
    if metadata.file_reduction_ratio < minimum_file_reduction:
        raise RuntimeError(
            "pruned checkpoint file reduction "
            f"{metadata.file_reduction_ratio:.2%} is below the configured "
            f"minimum {minimum_file_reduction:.2%}"
        )
    return metadata


def save_pruned_checkpoint_atomically(
    wrapper: Any,
    destination: str | Path,
    source_path: str | Path,
    *,
    original_parameters: int,
    expected_pruned_parameters: int,
    image_size: int,
    minimum_file_reduction: float,
    loader_factory: Callable[[str], Any] | None = None,
    additional_validator: Callable[[Path], None] | None = None,
    filesystem_retry_settings: FilesystemRetrySettings | None = None,
) -> PrunedCheckpointArtifact:
    """Save to a temporary checkpoint, validate it, then atomically publish it."""
    target = Path(destination).expanduser()
    source = Path(source_path).expanduser()
    if target.suffix.lower() != ".pt":
        raise ValueError("pruned checkpoint destination must end with .pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() == source.resolve():
        raise ValueError("pruned checkpoint destination must differ from source")
    retry_settings = (
        filesystem_retry_settings or load_filesystem_retry_settings()
    )

    temporary = target.with_name(
        f".{target.stem}.{uuid.uuid4().hex}.tmp.pt"
    )
    try:
        wrapper.save(str(temporary))
        metadata = validate_pruned_checkpoint(
            temporary,
            source,
            original_parameters=original_parameters,
            expected_pruned_parameters=expected_pruned_parameters,
            image_size=image_size,
            minimum_file_reduction=minimum_file_reduction,
            loader_factory=loader_factory,
        )
        if additional_validator is not None:
            additional_validator(temporary)
        retry_filesystem_access_error(
            lambda: os.replace(temporary, target),
            retry_settings,
        )
        return replace(metadata, path=target.resolve())
    finally:
        if temporary.exists():
            try:
                retry_filesystem_access_error(
                    lambda: temporary.unlink(missing_ok=True),
                    retry_settings,
                )
            except OSError:
                logger.warning(
                    "Failed to remove pruning temporary file %s",
                    temporary,
                    exc_info=True,
                )


__all__ = [
    "PrunedCheckpointArtifact",
    "save_pruned_checkpoint_atomically",
    "validate_pruned_checkpoint",
]
