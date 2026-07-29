#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real smoke helpers for PP-YOLOE detect runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
import urllib.request  # noqa: F401 - compatibility hook for patched download openers

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.common.http_utils import open_http_url
from yolov8.utils.yolo_ecosystem_bridge import (
    run_ecosystem_training,
    run_ecosystem_validation,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_modern_smoke import prepare_modern_smoke_datasets
from yolov8.utils.yolo_ppyoloe_device import resolve_ppyoloe_device


@dataclass(slots=True)
class PpYoloeSmokeCase:
    display_name: str
    weights_name: str
    weights_url: str
    config_relpath: str


@dataclass(slots=True)
class PpYoloeSmokeResult:
    dataset_yaml: str
    source_weights: str
    train_save_dir: str
    trained_weights: str
    pre_validation_metrics: dict[str, float]
    post_validation_metrics: dict[str, float]
    device: str


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _weights_dir(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "yolov8" / "weights" / "ppyoloe_smoke"


def prepare_ppyoloe_smoke_dataset(project_root: str | Path | None = None) -> str:
    datasets = prepare_modern_smoke_datasets(
        "ppyoloe_smoke",
        task_order=("detect",),
        project_root=project_root,
    )
    return datasets["detect"]


def _smoke_case(config) -> PpYoloeSmokeCase:
    prefix = "ecosystem_runtime.ppyoloe.acceptance.model"
    return PpYoloeSmokeCase(
        display_name=str(config.get(f"{prefix}.display_name")),
        weights_name=str(config.get(f"{prefix}.weights_name")),
        weights_url=str(config.get(f"{prefix}.weights_url")),
        config_relpath=str(config.get(f"{prefix}.config_relpath")),
    )


def _download_file(
    url: str,
    target: Path,
    *,
    timeout_seconds: float,
    minimum_bytes: int,
    on_step=None,
) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size >= int(minimum_bytes):
        if on_step is not None:
            on_step(f"复用已有权重：{target.name}")
        return str(target)
    if on_step is not None:
        on_step(f"下载权重：{target.name}")
    partial_path = target.with_suffix(target.suffix + ".part")
    partial_path.unlink(missing_ok=True)
    try:
        with open_http_url(
            url,
            timeout=float(timeout_seconds),
        ) as response, partial_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        downloaded_bytes = partial_path.stat().st_size
        if downloaded_bytes < int(minimum_bytes):
            raise RuntimeError(
                f"PP-YOLOE 权重下载不完整：{downloaded_bytes} < {minimum_bytes} bytes"
            )
        partial_path.replace(target)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise
    return str(target)


def ensure_ppyoloe_smoke_weights(
    project_root: str | Path | None = None,
    config=None,
    on_step=None,
) -> tuple[PpYoloeSmokeCase, str]:
    runtime_config = config or default_runtime_config()
    smoke_case = _smoke_case(runtime_config)
    target = _weights_dir(project_root) / smoke_case.weights_name
    return smoke_case, _download_file(
        smoke_case.weights_url,
        target,
        timeout_seconds=float(
            runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.download_timeout_seconds")
        ),
        minimum_bytes=int(
            runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.source_weights_minimum_bytes")
        ),
        on_step=on_step,
    )


def _resolve_trained_weights(save_dir: str) -> str:
    weights_dir = Path(save_dir) / "weights"
    for name in ("best.pdparams", "last.pdparams"):
        candidate = weights_dir / name
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"未在 {weights_dir} 找到 PP-YOLOE 训练输出权重。")


def run_ppyoloe_runtime_smoke(
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str | None = None,
    imgsz: int | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    on_step=None,
) -> PpYoloeSmokeResult:
    runtime_config = config or default_runtime_config()
    runtime = discover_ecosystem_runtime("ppyoloe", config=runtime_config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    prefix = "ecosystem_runtime.ppyoloe.acceptance"
    configured_imgsz = int(imgsz or runtime_config.get(f"{prefix}.image_size"))
    configured_epochs = int(epochs or runtime_config.get(f"{prefix}.epochs"))
    configured_batch = int(batch or runtime_config.get(f"{prefix}.batch_size"))
    smoke_device = resolve_ppyoloe_device(
        str(device or runtime_config.get(f"{prefix}.device")),
        python_executable=str(runtime.export_python or sys.executable),
        timeout_seconds=float(runtime_config.get(f"{prefix}.device_probe_timeout_seconds")),
    )

    dataset_yaml = prepare_ppyoloe_smoke_dataset(project_root)
    smoke_case, weights_path = ensure_ppyoloe_smoke_weights(
        project_root=project_root,
        config=runtime_config,
        on_step=on_step,
    )
    run_root = _project_root(project_root) / "runs" / "ppyoloe_smoke"
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step("PP-YOLOE：先执行官方权重验证 smoke")
    pre_val = run_ecosystem_validation(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=configured_imgsz,
        batch=configured_batch,
        device=smoke_device,
        run_name="ppyoloe_preval",
        project_dir=str(run_root / "val"),
        cfg=smoke_case.config_relpath,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    if on_step is not None:
        on_step(f"PP-YOLOE：执行 {configured_epochs} epoch 训练 smoke")
    train_result = run_ecosystem_training(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=configured_imgsz,
        epochs=configured_epochs,
        batch=configured_batch,
        device=smoke_device,
        run_name="ppyoloe_train",
        project_dir=str(run_root / "train"),
        cfg=smoke_case.config_relpath,
        workers=0,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )
    trained_weights = _resolve_trained_weights(train_result.save_dir)

    if on_step is not None:
        on_step("PP-YOLOE：对训练输出执行验证 smoke")
    post_val = run_ecosystem_validation(
        runtime,
        weights=trained_weights,
        data=dataset_yaml,
        imgsz=configured_imgsz,
        batch=configured_batch,
        device=smoke_device,
        run_name="ppyoloe_postval",
        project_dir=str(run_root / "val"),
        cfg=smoke_case.config_relpath,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    return PpYoloeSmokeResult(
        dataset_yaml=dataset_yaml,
        source_weights=weights_path,
        train_save_dir=train_result.save_dir,
        trained_weights=trained_weights,
        pre_validation_metrics=pre_val.metrics,
        post_validation_metrics=post_val.metrics,
        device=smoke_device,
    )


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "PpYoloeSmokeCase",
    "PpYoloeSmokeResult",
    "default_runtime_config",
    "ensure_ppyoloe_smoke_weights",
    "prepare_ppyoloe_smoke_dataset",
    "run_ppyoloe_runtime_smoke",
]
