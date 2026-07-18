"""Physical dependency-graph channel pruning for Ultralytics models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch import nn
from ultralytics.nn.modules import Bottleneck, C2f, Conv, Detect

from yolov8.optimization.pruning_config import StructuralPruningConfig


@dataclass(frozen=True)
class StructuralPruningMetrics:
    """Measured structural changes produced by a pruning operation."""

    original_parameters: int
    pruned_parameters: int
    original_macs: int
    pruned_macs: int
    dependency_groups: int
    replaced_c2f_modules: int

    @property
    def parameter_reduction_ratio(self) -> float:
        return 1.0 - self.pruned_parameters / self.original_parameters

    @property
    def macs_reduction_ratio(self) -> float:
        return 1.0 - self.pruned_macs / self.original_macs


class PrunableC2f(nn.Module):
    """C2f equivalent with explicit branches that dependency graphs can prune."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv0 = Conv(c1, self.c, 1, 1)
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(
                self.c,
                self.c,
                shortcut,
                g,
                k=((3, 3), (3, 3)),
                e=1.0,
            )
            for _ in range(n)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        branches = [self.cv0(inputs), self.cv1(inputs)]
        branches.extend(block(branches[-1]) for block in self.m)
        return self.cv2(torch.cat(branches, dim=1))


def _infer_shortcut(block: nn.Module) -> bool:
    return bool(
        block.cv1.conv.in_channels == block.cv2.conv.out_channels
        and getattr(block, "add", False)
    )


def _split_first_dimension(value: torch.Tensor, split_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    if value.ndim == 0:
        return value, value
    return value[:split_index], value[split_index:]


def _transfer_c2f_weights(source: C2f, target: PrunableC2f) -> None:
    target.cv2 = source.cv2
    target.m = source.m
    target.to(
        device=source.cv1.conv.weight.device,
        dtype=source.cv1.conv.weight.dtype,
    )
    source_state = source.state_dict()
    target_state = target.state_dict()
    split_index = source.cv1.conv.out_channels // 2

    for key, value in source_state.items():
        if key.startswith("cv1."):
            suffix = key.removeprefix("cv1.")
            first, second = _split_first_dimension(value, split_index)
            target_state[f"cv0.{suffix}"] = first
            target_state[f"cv1.{suffix}"] = second
        else:
            target_state[key] = value
    target.load_state_dict(target_state, strict=True)
    target.train(source.training)

    for attribute in ("i", "f", "type", "np"):
        if hasattr(source, attribute):
            setattr(target, attribute, getattr(source, attribute))


def replace_c2f_modules(module: nn.Module) -> int:
    """Replace every C2f chunk operation with an equivalent explicit graph."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, PrunableC2f):
            continue
        if isinstance(child, C2f):
            if not child.m:
                raise RuntimeError("C2f module does not contain a bottleneck block")
            first_block = child.m[0]
            replacement = PrunableC2f(
                child.cv1.conv.in_channels,
                child.cv2.conv.out_channels,
                n=len(child.m),
                shortcut=_infer_shortcut(first_block),
                g=first_block.cv2.conv.groups,
                e=child.c / child.cv2.conv.out_channels,
            )
            _transfer_c2f_weights(child, replacement)
            setattr(module, name, replacement)
            replaced += 1
            continue
        replaced += replace_c2f_modules(child)
    return replaced


def _resolve_device(config: StructuralPruningConfig) -> torch.device:
    device = torch.device(config.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"configured pruning device {config.device} is unavailable"
            )
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"configured pruning device cuda:{index} is unavailable "
                f"(detected {torch.cuda.device_count()} CUDA device(s))"
            )
    return device


def _importance(torch_pruning: Any, method: str) -> Any:
    normalized = str(method).strip().lower()
    if normalized == "l1":
        return torch_pruning.importance.GroupMagnitudeImportance(p=1)
    if normalized == "l2":
        return torch_pruning.importance.GroupMagnitudeImportance(p=2)
    if normalized == "random":
        return torch_pruning.importance.RandomImportance()
    raise ValueError("pruning_method must be one of: l1, l2, random")


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _validate_forward(module: nn.Module, example_inputs: torch.Tensor) -> None:
    module.eval()
    with torch.inference_mode():
        outputs = module(example_inputs)
    tensors = list(_iter_tensors(outputs))
    if not tensors:
        raise RuntimeError("pruned model forward pass returned no tensors")
    if any(not torch.isfinite(tensor).all().item() for tensor in tensors):
        raise RuntimeError("pruned model forward pass produced non-finite values")


def prune_structural_channels(
    module: nn.Module,
    pruning_ratio: float,
    pruning_method: str,
    config: StructuralPruningConfig,
) -> StructuralPruningMetrics:
    """Physically remove coupled channels and prove parameter/MAC reduction."""
    try:
        import torch_pruning as tp
    except ImportError as exc:
        raise RuntimeError(
            "structural pruning requires torch-pruning==1.6.1"
        ) from exc

    ratio = config.validate_ratio(pruning_ratio)
    device = _resolve_device(config)
    torch.manual_seed(config.random_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.random_seed)

    module.to(device).eval()
    replaced_count = replace_c2f_modules(module)
    example_inputs = torch.zeros(
        1,
        3,
        config.image_size,
        config.image_size,
        device=device,
    )
    original_macs, original_parameters = tp.utils.count_ops_and_params(
        module,
        example_inputs,
    )
    ignored_layers = [
        candidate
        for candidate in module.modules()
        if isinstance(candidate, Detect)
    ]
    pruner = tp.pruner.GroupNormPruner(
        module,
        example_inputs,
        importance=_importance(tp, pruning_method),
        global_pruning=config.global_pruning,
        pruning_ratio=ratio,
        iterative_steps=1,
        ignored_layers=ignored_layers,
        round_to=config.round_to,
    )
    dependency_groups = sum(
        1
        for _ in pruner.DG.get_all_groups(
            ignored_layers=ignored_layers,
            root_module_types=[nn.Conv2d],
        )
    )
    if dependency_groups <= 0:
        raise RuntimeError(
            "dependency graph found no prunable convolution groups"
        )

    pruner.step()
    _validate_forward(module, example_inputs)
    pruned_macs, pruned_parameters = tp.utils.count_ops_and_params(
        module,
        example_inputs,
    )
    metrics = StructuralPruningMetrics(
        original_parameters=int(original_parameters),
        pruned_parameters=int(pruned_parameters),
        original_macs=int(original_macs),
        pruned_macs=int(pruned_macs),
        dependency_groups=dependency_groups,
        replaced_c2f_modules=replaced_count,
    )
    if metrics.pruned_parameters >= metrics.original_parameters:
        raise RuntimeError(
            "structural pruning did not reduce the physical parameter count"
        )
    if metrics.pruned_macs >= metrics.original_macs:
        raise RuntimeError("structural pruning did not reduce measured MACs")
    if (
        metrics.parameter_reduction_ratio
        < config.minimum_parameter_reduction
    ):
        raise RuntimeError(
            "structural pruning parameter reduction "
            f"{metrics.parameter_reduction_ratio:.2%} is below the configured "
            f"minimum {config.minimum_parameter_reduction:.2%}"
        )
    if metrics.macs_reduction_ratio < config.minimum_macs_reduction:
        raise RuntimeError(
            "structural pruning MAC reduction "
            f"{metrics.macs_reduction_ratio:.2%} is below the configured "
            f"minimum {config.minimum_macs_reduction:.2%}"
        )
    module.cpu().eval()
    return metrics


__all__ = [
    "PrunableC2f",
    "StructuralPruningMetrics",
    "prune_structural_channels",
    "replace_c2f_modules",
]
