"""Training and validation facade functions for external YOLO runtimes."""
from __future__ import annotations

from typing import Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.utils.yolo_legacy_runtime import parse_legacy_validation_metrics
from yolov8.adapters.yolo_ecosystem_bridge_execution import (
    execute_ecosystem_training,
    execute_ecosystem_validation,
)
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemTrainResult, EcosystemValResult
from yolov8.adapters.yolo_ecosystem_bridge_readiness import build_ecosystem_bridge_reason, ecosystem_bridge_ready
from yolov8.adapters.yolo_ecosystem_bridge_training import (
    _parse_darknet_validation_metrics,
    _write_ppyoloe_config_file,
    build_ecosystem_train_command,
    build_ecosystem_val_command,
)
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _ecosystem_env_overrides,
    _ecosystem_project_dir,
    _ecosystem_run_name,
    _normalize_external_training_outputs,
    _run_streaming_subprocess as _default_run_streaming_subprocess,
)


def _run_streaming_subprocess(*args, **kwargs):
    import sys

    bridge = sys.modules.get("yolov8.adapters.yolo_ecosystem_bridge")
    current = getattr(bridge, "_run_streaming_subprocess", None) if bridge is not None else None
    if current is not None and current is not _run_streaming_subprocess:
        return current(*args, **kwargs)
    return _default_run_streaming_subprocess(*args, **kwargs)


def run_ecosystem_training(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    data: str,
    imgsz: int,
    epochs: int,
    batch: int,
    device: str,
    resume: bool = False,
    run_name: str = "",
    project_dir: str = "",
    cfg: str = "",
    hyp: str = "",
    workers: int | None = None,
    on_line: Callable[[str], None] | None = None,
    on_epoch: Callable[[int, int], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
    enable_map: bool = True,
) -> EcosystemTrainResult:
    return execute_ecosystem_training(
        runtime,
        weights=weights,
        data=data,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        resume=resume,
        run_name=run_name,
        project_dir=project_dir,
        cfg=cfg,
        hyp=hyp,
        workers=workers,
        on_line=on_line,
        on_epoch=on_epoch,
        stop_check=stop_check,
        enable_map=enable_map,
        bridge_ready=ecosystem_bridge_ready,
        build_reason=build_ecosystem_bridge_reason,
        ppyoloe_config_writer=_write_ppyoloe_config_file,
        train_command_builder=build_ecosystem_train_command,
        stream_runner=_run_streaming_subprocess,
        env_overrides_builder=_ecosystem_env_overrides,
        project_dir_factory=_ecosystem_project_dir,
        run_name_factory=_ecosystem_run_name,
        normalize_outputs=_normalize_external_training_outputs,
    )


def run_ecosystem_validation(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    data: str,
    imgsz: int,
    batch: int,
    device: str,
    run_name: str = "",
    project_dir: str = "",
    cfg: str = "",
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> EcosystemValResult:
    return execute_ecosystem_validation(
        runtime,
        weights=weights,
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=device,
        run_name=run_name,
        project_dir=project_dir,
        cfg=cfg,
        on_line=on_line,
        stop_check=stop_check,
        bridge_ready=ecosystem_bridge_ready,
        build_reason=build_ecosystem_bridge_reason,
        ppyoloe_config_writer=_write_ppyoloe_config_file,
        val_command_builder=build_ecosystem_val_command,
        stream_runner=_run_streaming_subprocess,
        env_overrides_builder=_ecosystem_env_overrides,
        project_dir_factory=_ecosystem_project_dir,
        run_name_factory=_ecosystem_run_name,
        darknet_metrics_parser=_parse_darknet_validation_metrics,
        legacy_metrics_parser=parse_legacy_validation_metrics,
    )


__all__ = ["run_ecosystem_training", "run_ecosystem_validation"]
