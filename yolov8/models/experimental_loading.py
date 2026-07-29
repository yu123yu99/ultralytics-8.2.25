"""Model-loading compatibility for current and optional legacy YOLO families."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from yolov8.models.experimental_config import (
    ExperimentalModelSettings,
    SUPPORTED_MODEL_FAMILIES,
)
from yolov8.models.experimental_layers import Ensemble


class LegacyDependencyError(RuntimeError):
    """Raised when an optional legacy YOLO package is unavailable."""


def _normalize_family(family: Any) -> str:
    if not isinstance(family, str) or not family.strip():
        raise ValueError("family must be a non-empty string")
    normalized = family.strip().lower()
    for candidate in SUPPORTED_MODEL_FAMILIES:
        if candidate in normalized:
            return candidate
    raise ValueError(
        f"Unsupported model family {family!r}; expected one of "
        f"{sorted(SUPPORTED_MODEL_FAMILIES)}"
    )


def resolve_model_family(
    family: Optional[str] = None,
    *,
    config: Any = None,
) -> str:
    if family is not None:
        return _normalize_family(family)
    from yolov8.utils.glo_adapter import get_glo

    glo = get_glo()
    first = glo.get_value("yoloname1")
    second = glo.get_value("yoloname2")
    combined = (
        f"{first or ''}{second or ''}"
        if first or second
        else glo.get_value("yoloname")
    )
    if combined:
        try:
            return _normalize_family(str(combined))
        except ValueError:
            pass
    return ExperimentalModelSettings.from_config(config).default_model_family


def _normalize_weights(weights: Any) -> list[Any]:
    if isinstance(weights, (str, os.PathLike)):
        sources = [weights]
    elif isinstance(weights, Sequence) and not isinstance(
        weights,
        (str, bytes),
    ):
        sources = list(weights)
    else:
        raise TypeError("weights must be a path or a sequence of paths")
    if not sources:
        raise ValueError("weights must not be empty")
    if not all(isinstance(source, (str, os.PathLike)) for source in sources):
        raise TypeError("every weight source must be path-like")
    return sources


def _legacy_runtime(
    family: str,
) -> tuple[Callable[[Any], Any], tuple[type, ...]]:
    modules = {
        "yolov5": (
            "yolocode.yolov5.utils.downloads",
            "attempt_download_YOLOV5",
            "yolocode.yolov5.models.yolo",
            ("Detect_YOLOV5", "Detect", "Model_YOLOV5", "Model"),
        ),
        "yolov7": (
            "yolocode.yolov7.utils.google_utils",
            "attempt_download",
            "yolocode.yolov7.models.yolo",
            ("Detect", "Model"),
        ),
        "yolov9": (
            "yolocode.yolov9.utils.downloads",
            "attempt_download_YOLOV9",
            "yolocode.yolov9.models.yolo",
            ("Detect", "Model"),
        ),
    }
    if family not in modules:
        raise ValueError(f"{family} is not a legacy model family")
    download_module, download_name, model_module, type_names = modules[family]
    try:
        downloader = getattr(importlib.import_module(download_module), download_name)
        definitions = importlib.import_module(model_module)
    except (ImportError, AttributeError) as exc:
        raise LegacyDependencyError(
            f"{family} support requires the optional 'yolocode' integration"
        ) from exc
    detect_types = tuple(
        definition
        for name in type_names
        if isinstance((definition := getattr(definitions, name, None)), type)
    )
    return downloader, detect_types


def _checkpoint_model(checkpoint: Any) -> nn.Module:
    if isinstance(checkpoint, nn.Module):
        return checkpoint
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Legacy checkpoint must be a module or mapping")
    ema = checkpoint.get("ema")
    candidate = ema if ema is not None else checkpoint.get("model")
    if not isinstance(candidate, nn.Module):
        raise ValueError("Legacy checkpoint does not contain a torch model")
    return candidate


def _prepare_model(
    model: nn.Module,
    *,
    device: Any,
    fuse: bool,
    inplace: bool,
    default_stride: float,
    detect_types: tuple[type, ...],
) -> nn.Module:
    if device is not None:
        model = model.to(device)
    model = model.float()
    stride = torch.as_tensor(getattr(model, "stride", []))
    if (
        stride.numel() == 0
        or not torch.isfinite(stride).all()
        or float(stride.max().cpu().item()) <= 0
    ):
        parameter = next(model.parameters(), None)
        stride_device = parameter.device if parameter is not None else None
        model.stride = torch.tensor([default_stride], device=stride_device)
    if hasattr(model, "names") and isinstance(model.names, (list, tuple)):
        model.names = dict(enumerate(model.names))
    if fuse and callable(getattr(model, "fuse", None)):
        fused = model.fuse()
        if fused is not None:
            model = fused
    model = model.eval()

    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = inplace
        if isinstance(module, nn.Upsample) and not hasattr(
            module,
            "recompute_scale_factor",
        ):
            module.recompute_scale_factor = None
        if (
            detect_types
            and isinstance(module, detect_types)
            and hasattr(module, "anchor_grid")
            and not isinstance(module.anchor_grid, list)
            and hasattr(module, "nl")
        ):
            delattr(module, "anchor_grid")
            module.anchor_grid = [
                torch.zeros(1, device=next(module.parameters(), torch.zeros(1)).device)
                for _ in range(int(module.nl))
            ]
    return model


def _stride_max(model: nn.Module) -> float:
    stride = torch.as_tensor(getattr(model, "stride", [0.0]))
    if stride.numel() == 0:
        return 0.0
    return float(stride.detach().max().cpu().item())


def _finalize_ensemble(
    ensemble: Ensemble,
    weights: Sequence[Any],
) -> nn.Module:
    if len(ensemble) == 1:
        return ensemble[0]

    class_counts = [getattr(model, "nc", None) for model in ensemble]
    defined_counts = [count for count in class_counts if count is not None]
    if defined_counts and any(count != defined_counts[0] for count in defined_counts):
        raise ValueError(f"Models have different class counts: {class_counts}")

    names = [getattr(model, "names", None) for model in ensemble]
    defined_names = [value for value in names if value is not None]
    if defined_names and any(value != defined_names[0] for value in defined_names):
        raise ValueError("Models have different class-name mappings")

    first = ensemble[0]
    for attribute in ("names", "nc", "yaml"):
        if hasattr(first, attribute):
            setattr(ensemble, attribute, getattr(first, attribute))
    stride_model = max(ensemble, key=_stride_max)
    ensemble.stride = stride_model.stride
    ensemble.weights = tuple(str(Path(source)) for source in weights)
    return ensemble


def _load_legacy(
    family: str,
    weights: Any,
    *,
    map_location: Any,
    device: Any,
    inplace: bool,
    fuse: bool,
    config: Any = None,
) -> nn.Module:
    if not isinstance(inplace, bool) or not isinstance(fuse, bool):
        raise TypeError("inplace and fuse must be bool values")
    sources = _normalize_weights(weights)
    downloader, detect_types = _legacy_runtime(family)
    settings = ExperimentalModelSettings.from_config(config)
    ensemble = Ensemble()

    from yolov8.utils.security import safe_torch_load

    for source in sources:
        downloaded = downloader(source)
        resolved = source if downloaded is None else downloaded
        checkpoint = safe_torch_load(
            str(resolved),
            map_location="cpu" if map_location is None else map_location,
            weights_only=False,
        )
        model = _checkpoint_model(checkpoint)
        ensemble.append(
            _prepare_model(
                model,
                device=device,
                fuse=fuse,
                inplace=inplace,
                default_stride=settings.legacy_default_stride,
                detect_types=detect_types,
            )
        )
    return _finalize_ensemble(ensemble, sources)


def attempt_load_YOLOv5(
    weights,
    device=None,
    inplace: bool = True,
    fuse: bool = True,
    *,
    config: Any = None,
):
    return _load_legacy(
        "yolov5",
        weights,
        map_location="cpu",
        device=device,
        inplace=inplace,
        fuse=fuse,
        config=config,
    )


def attempt_load_YOLOv7(
    weights,
    map_location=None,
    device=None,
    inplace: bool = True,
    fuse: bool = True,
    *,
    config: Any = None,
):
    return _load_legacy(
        "yolov7",
        weights,
        map_location=map_location,
        device=device,
        inplace=inplace,
        fuse=fuse,
        config=config,
    )


def attempt_load_YOLOv9(
    weights,
    device=None,
    inplace: bool = True,
    fuse: bool = True,
    *,
    config: Any = None,
):
    return _load_legacy(
        "yolov9",
        weights,
        map_location="cpu",
        device=device,
        inplace=inplace,
        fuse=fuse,
        config=config,
    )


def attempt_load(
    weights,
    map_location=None,
    device=None,
    inplace: bool = True,
    fuse: bool = True,
    *,
    family: Optional[str] = None,
    config: Any = None,
):
    selected_family = resolve_model_family(family, config=config)
    if selected_family == "yolov5":
        return attempt_load_YOLOv5(
            weights,
            device=device if device is not None else map_location,
            inplace=inplace,
            fuse=fuse,
            config=config,
        )
    if selected_family == "yolov7":
        return attempt_load_YOLOv7(
            weights,
            map_location=map_location,
            device=device,
            inplace=inplace,
            fuse=fuse,
            config=config,
        )
    if selected_family == "yolov9":
        return attempt_load_YOLOv9(
            weights,
            device=device if device is not None else map_location,
            inplace=inplace,
            fuse=fuse,
            config=config,
        )

    if not isinstance(inplace, bool) or not isinstance(fuse, bool):
        raise TypeError("inplace and fuse must be bool values")
    sources = _normalize_weights(weights)
    from yolov8.models.tasks import attempt_load_weights

    normalized_weights: Any = sources[0] if len(sources) == 1 else sources
    target_device = device if device is not None else map_location
    return attempt_load_weights(
        normalized_weights,
        device=target_device,
        inplace=inplace,
        fuse=fuse,
    )


__all__ = [
    "LegacyDependencyError",
    "attempt_load",
    "attempt_load_YOLOv5",
    "attempt_load_YOLOv7",
    "attempt_load_YOLOv9",
    "resolve_model_family",
]
