"""Validated configuration objects for deployment package creation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Any

from yolov8.utils.common.env_config import config as _global_config
from yolov8.utils.system.runtime_defaults import config_get


def _value(config: Any, key: str) -> Any:
    value = config_get(config, key)
    if value is None:
        value = config_get(_global_config, key)
    if value is None:
        raise ValueError(f"Missing required deployment configuration: {key}")
    return value


def _text(config: Any, key: str, *, allow_empty: bool = False) -> str:
    value = _value(config, key)
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    parsed = value.strip()
    if not parsed and not allow_empty:
        raise ValueError(f"{key} must not be empty")
    return parsed


def _finite_float(
    config: Any,
    key: str,
    *,
    minimum: float,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    value = _value(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    lower_ok = parsed >= minimum if minimum_inclusive else parsed > minimum
    if (
        not math.isfinite(parsed)
        or not lower_ok
        or maximum is not None
        and parsed > maximum
    ):
        raise ValueError(f"{key} is outside the supported range")
    return parsed


def _integer(config: Any, key: str, *, minimum: int) -> int:
    value = _value(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if (
        parsed < minimum
        or isinstance(value, float)
        and not value.is_integer()
        or isinstance(value, str)
        and str(parsed) != value.strip()
    ):
        raise ValueError(f"{key} must be an integer greater than or equal to {minimum}")
    return parsed


def _boolean(config: Any, key: str) -> bool:
    value = _value(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be boolean")
    return value


@dataclass(frozen=True, slots=True)
class PackageBuildConfig:
    package_dir: Path
    lock_filename: str
    lock_timeout_ms: int
    lock_poll_ms: int
    filesystem_retry_attempts: int
    filesystem_retry_delay_seconds: float
    verify_runner_timeout_sec: float


@dataclass(frozen=True, slots=True)
class DeploymentInferenceConfig:
    source: str
    conf: float
    iou: float
    imgsz: int
    device: str
    save: bool
    show: bool
    project: str
    run_name: str
    max_frames: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_package_build_config(config: Any) -> PackageBuildConfig:
    package_dir = Path(_text(config, "deployment.package_dir")).expanduser()
    if package_dir.exists() and not package_dir.is_dir():
        raise NotADirectoryError(
            f"deployment.package_dir is not a directory: {package_dir}"
        )
    lock_filename = _text(config, "deployment.package_build.lock_filename")
    if (
        Path(lock_filename).name != lock_filename
        or "/" in lock_filename
        or "\\" in lock_filename
        or lock_filename in {".", ".."}
    ):
        raise ValueError(
            "deployment.package_build.lock_filename must be a simple filename"
        )
    return PackageBuildConfig(
        package_dir=package_dir,
        lock_filename=lock_filename,
        lock_timeout_ms=_integer(
            config,
            "deployment.package_build.lock_timeout_ms",
            minimum=1,
        ),
        lock_poll_ms=_integer(
            config,
            "deployment.package_build.lock_poll_ms",
            minimum=1,
        ),
        filesystem_retry_attempts=_integer(
            config,
            "deployment.package_build.filesystem_retry_attempts",
            minimum=1,
        ),
        filesystem_retry_delay_seconds=_finite_float(
            config,
            "deployment.package_build.filesystem_retry_delay_seconds",
            minimum=0.0,
        ),
        verify_runner_timeout_sec=_finite_float(
            config,
            "deployment.verify_runner_timeout_sec",
            minimum=0.0,
            minimum_inclusive=False,
        ),
    )


def resolve_deployment_inference_config(config: Any) -> DeploymentInferenceConfig:
    return DeploymentInferenceConfig(
        source=_text(
            config,
            "deployment.inference.source",
            allow_empty=True,
        ),
        conf=_finite_float(
            config,
            "deployment.inference.conf",
            minimum=0.0,
            maximum=1.0,
        ),
        iou=_finite_float(
            config,
            "deployment.inference.iou",
            minimum=0.0,
            maximum=1.0,
        ),
        imgsz=_integer(
            config,
            "deployment.inference.imgsz",
            minimum=1,
        ),
        device=_text(config, "deployment.inference.device"),
        save=_boolean(config, "deployment.inference.save"),
        show=_boolean(config, "deployment.inference.show"),
        project=_text(config, "deployment.inference.project"),
        run_name=_text(config, "deployment.inference.run_name"),
        max_frames=_integer(
            config,
            "deployment.inference.max_frames",
            minimum=0,
        ),
    )


__all__ = [
    "DeploymentInferenceConfig",
    "PackageBuildConfig",
    "resolve_deployment_inference_config",
    "resolve_package_build_config",
]
