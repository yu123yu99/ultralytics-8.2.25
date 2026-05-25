#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real smoke helpers for PP-YOLOE detect runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import urllib.request

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_bridge import (
    run_ecosystem_training,
    run_ecosystem_validation,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_modern_smoke import prepare_modern_smoke_datasets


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


_SMOKE_CASE = PpYoloeSmokeCase(
    display_name="PP-YOLOE",
    weights_name="ppyoloe_plus_crn_t_auxhead_320_300e_coco.pdparams",
    weights_url="https://paddledet.bj.bcebos.com/models/ppyoloe_plus_crn_t_auxhead_320_300e_coco.pdparams",
    config_relpath="configs/ppyoloe/ppyoloe_plus_crn_t_auxhead_320_300e_coco.yml",
)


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


def _download_file(url: str, target: Path, on_step=None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        if on_step is not None:
            on_step(f"复用已有权重：{target.name}")
        return str(target)
    if on_step is not None:
        on_step(f"下载权重：{target.name}")
    with urllib.request.urlopen(url) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return str(target)


def ensure_ppyoloe_smoke_weights(
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[PpYoloeSmokeCase, str]:
    target = _weights_dir(project_root) / _SMOKE_CASE.weights_name
    return _SMOKE_CASE, _download_file(_SMOKE_CASE.weights_url, target, on_step=on_step)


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
    device: str = "cpu",
    imgsz: int = 320,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> PpYoloeSmokeResult:
    runtime = discover_ecosystem_runtime("ppyoloe", config=config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    dataset_yaml = prepare_ppyoloe_smoke_dataset(project_root)
    smoke_case, weights_path = ensure_ppyoloe_smoke_weights(project_root=project_root, on_step=on_step)
    run_root = _project_root(project_root) / "runs" / "ppyoloe_smoke"
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step("PP-YOLOE：先执行官方权重验证 smoke")
    pre_val = run_ecosystem_validation(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        run_name="ppyoloe_preval",
        project_dir=str(run_root / "val"),
        cfg=smoke_case.config_relpath,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    if on_step is not None:
        on_step("PP-YOLOE：执行 1 epoch 训练 smoke")
    train_result = run_ecosystem_training(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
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
        imgsz=imgsz,
        batch=batch,
        device=device,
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
