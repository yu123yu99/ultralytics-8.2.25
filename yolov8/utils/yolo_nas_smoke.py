#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real smoke helpers for YOLO-NAS detect runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import yaml

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_bridge import (
    run_ecosystem_training,
    run_ecosystem_validation,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime


@dataclass(slots=True)
class YoloNasSmokeCase:
    variant: str
    display_name: str
    weights_name: str
    default_imgsz: int = 320


@dataclass(slots=True)
class YoloNasSmokeResult:
    variant: str
    dataset_yaml: str
    source_weights: str
    train_save_dir: str
    trained_weights: str
    pre_validation_metrics: dict[str, float]
    post_validation_metrics: dict[str, float]


_SMOKE_CASES: dict[str, YoloNasSmokeCase] = {
    "yolo_nas_s": YoloNasSmokeCase(
        variant="yolo_nas_s",
        display_name="YOLO-NAS S",
        weights_name="yolo_nas_s_coco.pth",
    ),
    "yolo_nas_m": YoloNasSmokeCase(
        variant="yolo_nas_m",
        display_name="YOLO-NAS M",
        weights_name="yolo_nas_m_coco.pth",
    ),
    "yolo_nas_l": YoloNasSmokeCase(
        variant="yolo_nas_l",
        display_name="YOLO-NAS L",
        weights_name="yolo_nas_l_coco.pth",
    ),
}


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _weights_dir(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "yolov8" / "weights" / "yolo_nas_smoke"


def _load_smoke_names(project_root: str | Path | None = None) -> list[str]:
    config_path = _project_root(project_root) / "yolov8" / "smoke_classes.yaml"
    if not config_path.is_file():
        return [f"class_{index}" for index in range(80)]
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    names = payload.get("names") or {}
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names)]
    return [str(item) for item in names]


def prepare_yolo_nas_smoke_dataset(project_root: str | Path | None = None) -> str:
    root = _project_root(project_root)
    dataset_root = root / "data" / "yolo_nas_smoke" / "detect"
    train_images = dataset_root / "images" / "train"
    val_images = dataset_root / "images" / "val"
    train_labels = dataset_root / "labels" / "train"
    val_labels = dataset_root / "labels" / "val"
    for path in (train_images, val_images, train_labels, val_labels):
        path.mkdir(parents=True, exist_ok=True)

    for image_name, label_name in (("bus.jpg", "bus.txt"), ("zidane.jpg", "zidane.txt")):
        image_source = root / "data" / "samples" / image_name
        label_source = root / "data" / "labels" / "auto_samples" / label_name
        shutil.copy2(image_source, train_images / image_name)
        shutil.copy2(image_source, val_images / image_name)
        shutil.copy2(label_source, train_labels / label_name)
        shutil.copy2(label_source, val_labels / label_name)

    data_yaml = dataset_root / "data.yaml"
    payload = {
        "path": str(dataset_root),
        "train": str(train_images),
        "val": str(val_images),
        "nc": 80,
        "names": _load_smoke_names(root),
    }
    data_yaml.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    for stale_file in (
        dataset_root / "labels" / "train.cache",
        dataset_root / "labels" / "val.cache",
        dataset_root / "images" / ".train_cache.json",
        dataset_root / "images" / ".val_cache.json",
        dataset_root / "annotations" / "instances_val.json",
    ):
        if stale_file.exists():
            stale_file.unlink()
    return str(data_yaml)


def ensure_yolo_nas_smoke_weights(
    variant: str = "yolo_nas_s",
    *,
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[YoloNasSmokeCase, str]:
    normalized_variant = str(variant or "yolo_nas_s").strip().lower().replace("-", "_")
    if normalized_variant not in _SMOKE_CASES:
        raise ValueError(f"不支持的 YOLO-NAS smoke 变体：{variant}")

    case = _SMOKE_CASES[normalized_variant]
    target = _weights_dir(project_root) / case.weights_name
    target.parent.mkdir(parents=True, exist_ok=True)
    if on_step is not None:
        if target.exists() and target.stat().st_size > 0:
            on_step(f"复用现有 YOLO-NAS smoke 权重：{target.name}")
        else:
            on_step(f"{case.display_name} 将在首次运行时由 super-gradients 自动准备 COCO 预训练权重。")
    return case, str(target)


def _resolve_trained_weights(save_dir: str) -> str:
    weights_dir = Path(save_dir) / "weights"
    for name in ("best.pth", "last.pth"):
        candidate = weights_dir / name
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"未在 {weights_dir} 找到 YOLO-NAS 训练输出权重。")


def run_yolo_nas_runtime_smoke(
    *,
    variant: str = "yolo_nas_s",
    config=None,
    project_root: str | Path | None = None,
    device: str = "cpu",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> YoloNasSmokeResult:
    runtime = discover_ecosystem_runtime("yolo_nas", config=config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    case, weights_path = ensure_yolo_nas_smoke_weights(
        variant,
        project_root=project_root,
        on_step=on_step,
    )
    dataset_yaml = prepare_yolo_nas_smoke_dataset(project_root)
    resolved_imgsz = int(imgsz or case.default_imgsz)
    run_root = _project_root(project_root) / "runs" / "yolo_nas_smoke" / case.variant
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step(f"{case.display_name}：先执行 COCO 预训练权重验证 smoke")
    pre_val = run_ecosystem_validation(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=resolved_imgsz,
        batch=batch,
        device=device,
        run_name=f"{case.variant}_preval",
        project_dir=str(run_root / "val"),
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    if on_step is not None:
        on_step(f"{case.display_name}：执行 1 epoch 训练 smoke")
    train_result = run_ecosystem_training(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=resolved_imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        run_name=f"{case.variant}_train",
        project_dir=str(run_root / "train"),
        workers=0,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )
    trained_weights = _resolve_trained_weights(train_result.save_dir)

    if on_step is not None:
        on_step(f"{case.display_name}：对训练产物执行验证 smoke")
    post_val = run_ecosystem_validation(
        runtime,
        weights=trained_weights,
        data=dataset_yaml,
        imgsz=resolved_imgsz,
        batch=batch,
        device=device,
        run_name=f"{case.variant}_postval",
        project_dir=str(run_root / "val"),
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    return YoloNasSmokeResult(
        variant=case.variant,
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
    "YoloNasSmokeCase",
    "YoloNasSmokeResult",
    "default_runtime_config",
    "ensure_yolo_nas_smoke_weights",
    "prepare_yolo_nas_smoke_dataset",
    "run_yolo_nas_runtime_smoke",
]
