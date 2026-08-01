"""Lazy public exports for CLI command classes."""

from __future__ import annotations

from importlib import import_module

_COMMAND_EXPORTS = {
    "BackendDrillCommand": (
        "yolov8.commands.backend_drill",
        "BackendDrillCommand",
    ),
    "BenchmarkBackendsCommand": (
        "yolov8.commands.benchmark_backends",
        "BenchmarkBackendsCommand",
    ),
    "BaseCommand": ("yolov8.commands.base", "BaseCommand"),
    "TrainCommand": ("yolov8.commands.train", "TrainCommand"),
    "PredictCommand": ("yolov8.commands.predict", "PredictCommand"),
    "VideoCommand": ("yolov8.commands.video", "VideoCommand"),
    "WebcamCommand": ("yolov8.commands.webcam", "WebcamCommand"),
    "DeployCommand": ("yolov8.commands.deploy", "DeployCommand"),
}

__all__ = list(_COMMAND_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute_name = _COMMAND_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
