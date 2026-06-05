#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution orchestration for external YOLO ecosystem train/validation bridges."""
from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any, Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemTrainResult, EcosystemValResult


_EPOCH_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s+")


def execute_ecosystem_training(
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
    bridge_ready: Callable[..., bool],
    build_reason: Callable[..., str],
    ppyoloe_config_writer: Callable[..., str],
    train_command_builder: Callable[..., tuple[list[str], str]],
    stream_runner: Callable[..., str],
    env_overrides_builder: Callable[..., dict[str, str]],
    project_dir_factory: Callable[[str], str],
    run_name_factory: Callable[[str, str], str],
    normalize_outputs: Callable[[str, str], None],
) -> EcosystemTrainResult:
    family = str(runtime.family or "").strip().lower()
    if family == "ppyoloe":
        if not bridge_ready(runtime.family, runtime=runtime, model_path=weights):
            raise RuntimeError(build_reason(runtime, model_path=weights))
        project = project_dir or project_dir_factory("train")
        name = run_name or run_name_factory(weights, "ecosystem_train")
        runtime_config = ppyoloe_config_writer(
            runtime,
            weights=weights,
            data=data,
            epochs=epochs,
            batch=batch,
            device=device,
            project_dir=str(project),
            run_name=name,
            cfg=cfg,
        )
        command = [
            sys.executable,
            runtime.train_entry,
            "-c",
            runtime_config,
        ]
        save_dir = str(Path(project) / name)
    else:
        command, save_dir = train_command_builder(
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
            enable_map=enable_map,
        )

    def forward_line(line: str) -> None:
        if on_line is not None:
            on_line(line)
        if on_epoch is not None:
            match = _EPOCH_RE.match(line)
            if match:
                on_epoch(int(match.group(1)) + 1, int(match.group(2)) + 1)

    stdout = stream_runner(
        command,
        cwd=runtime.root_dir,
        on_line=forward_line,
        stop_check=stop_check,
        env_overrides=env_overrides_builder(family, device, runtime),
    )
    normalize_outputs(family, save_dir)
    return EcosystemTrainResult(save_dir=save_dir, stdout=stdout, command=command)


def execute_ecosystem_validation(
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
    bridge_ready: Callable[..., bool],
    build_reason: Callable[..., str],
    ppyoloe_config_writer: Callable[..., str],
    val_command_builder: Callable[..., tuple[list[str], Any]],
    stream_runner: Callable[..., str],
    env_overrides_builder: Callable[..., dict[str, str]],
    project_dir_factory: Callable[[str], str],
    run_name_factory: Callable[[str, str], str],
    darknet_metrics_parser: Callable[[str], dict[str, float]],
    legacy_metrics_parser: Callable[[str], dict[str, float]],
) -> EcosystemValResult:
    family = str(runtime.family or "").strip().lower()
    if family == "ppyoloe":
        if not bridge_ready(runtime.family, runtime=runtime, model_path=weights):
            raise RuntimeError(build_reason(runtime, model_path=weights))
        project = project_dir or project_dir_factory("val")
        name = run_name or run_name_factory(weights, "ecosystem_val")
        runtime_config = ppyoloe_config_writer(
            runtime,
            weights=weights,
            data=data,
            epochs=1,
            batch=batch,
            device=device,
            project_dir=str(project),
            run_name=name,
            cfg=cfg,
        )
        command = [
            sys.executable,
            runtime.val_entry,
            "-c",
            runtime_config,
            "-o",
            f"weights={Path(str(weights)).resolve().as_posix()}",
        ]
    else:
        command, _ = val_command_builder(
            runtime,
            weights=weights,
            data=data,
            imgsz=imgsz,
            batch=batch,
            device=device,
            run_name=run_name,
            project_dir=project_dir,
            cfg=cfg,
        )
    stdout = stream_runner(
        command,
        cwd=runtime.root_dir,
        on_line=on_line,
        stop_check=stop_check,
        env_overrides=env_overrides_builder(family, device, runtime),
    )
    metrics = darknet_metrics_parser(stdout) if family in {"yolov3", "yolov4"} else legacy_metrics_parser(stdout)
    return EcosystemValResult(metrics=metrics, stdout=stdout, command=command)


__all__ = ["execute_ecosystem_training", "execute_ecosystem_validation"]
