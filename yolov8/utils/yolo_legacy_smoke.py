#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real legacy runtime smoke helpers for YOLOv5/v6/v7/v9."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import urllib.request

import yaml

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_legacy_runtime import (
    LEGACY_YOLO_FAMILIES,
    discover_legacy_runtime,
    run_legacy_training,
    run_legacy_validation,
)


@dataclass(slots=True)
class LegacySmokeCase:
    family: str
    display_name: str
    weights_name: str
    weights_url: str
    train_cfg: str = ""
    val_cfg: str = ""


@dataclass(slots=True)
class LegacySmokeResult:
    family: str
    display_name: str
    dataset_yaml: str
    source_weights: str
    train_save_dir: str
    trained_weights: str
    pre_validation_metrics: dict[str, float]
    post_validation_metrics: dict[str, float]


_SMOKE_CASES: dict[str, LegacySmokeCase] = {
    "yolov5": LegacySmokeCase(
        family="yolov5",
        display_name="YOLOv5",
        weights_name="yolov5n.pt",
        weights_url="https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt",
    ),
    "yolov6": LegacySmokeCase(
        family="yolov6",
        display_name="YOLOv6",
        weights_name="yolov6n.pt",
        weights_url="https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6n.pt",
        train_cfg="configs/yolov6n_finetune.py",
        val_cfg="configs/yolov6n.py",
    ),
    "yolov7": LegacySmokeCase(
        family="yolov7",
        display_name="YOLOv7",
        weights_name="yolov7-tiny.pt",
        weights_url="https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt",
        train_cfg="cfg/training/yolov7-tiny.yaml",
    ),
    "yolov9": LegacySmokeCase(
        family="yolov9",
        display_name="YOLOv9",
        weights_name="gelan-s.pt",
        weights_url="https://github.com/WongKinYiu/yolov9/releases/download/v0.1/gelan-s.pt",
        train_cfg="models/detect/gelan-s.yaml",
        val_cfg="models/detect/gelan-s.yaml",
    ),
}


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _weights_dir(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "yolov8" / "weights" / "legacy_smoke"


def _smoke_dataset_root(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "data" / "legacy_smoke"


def _load_smoke_names(project_root: str | Path | None = None) -> list[str]:
    root = _project_root(project_root)
    source = root / "yolov8" / "smoke_classes.yaml"
    if not source.is_file():
        return [f"class_{index}" for index in range(80)]
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    names = data.get("names") or {}
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names)]
    return [str(item) for item in names]


def prepare_legacy_smoke_dataset(project_root: str | Path | None = None) -> str:
    root = _project_root(project_root)
    dataset_root = _smoke_dataset_root(root)
    train_images = dataset_root / "images" / "train"
    val_images = dataset_root / "images" / "val"
    train_labels = dataset_root / "labels" / "train"
    val_labels = dataset_root / "labels" / "val"
    for path in (train_images, val_images, train_labels, val_labels):
        path.mkdir(parents=True, exist_ok=True)

    samples = (
        ("bus.jpg", "bus.txt"),
        ("zidane.jpg", "zidane.txt"),
    )
    for image_name, label_name in samples:
        image_source = root / "data" / "samples" / image_name
        label_source = root / "data" / "labels" / "auto_samples" / label_name
        shutil.copy2(image_source, train_images / image_name)
        shutil.copy2(label_source, train_labels / label_name)
        shutil.copy2(image_source, val_images / image_name)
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


def ensure_legacy_smoke_weights(
    family: str,
    *,
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[LegacySmokeCase, str]:
    case = _SMOKE_CASES[family]
    target = _weights_dir(project_root) / case.weights_name
    return case, _download_file(case.weights_url, target, on_step=on_step)


def _resolve_trained_weights(save_dir: str) -> str:
    weights_dir = Path(save_dir) / "weights"
    for name in ("best.pt", "last.pt", "best_ckpt.pt", "last_ckpt.pt", "best_stop_aug_ckpt.pt"):
        candidate = weights_dir / name
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"未在 {weights_dir} 找到训练输出权重。")


def run_legacy_runtime_smoke(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int = 64,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> LegacySmokeResult:
    family = str(family or "").strip().lower()
    if family not in LEGACY_YOLO_FAMILIES:
        raise ValueError(f"不支持的 legacy 家族：{family}")

    runtime = discover_legacy_runtime(family, config=config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    dataset_yaml = prepare_legacy_smoke_dataset(project_root)
    case, weights_path = ensure_legacy_smoke_weights(
        family,
        project_root=project_root,
        on_step=on_step,
    )
    run_root = _project_root(project_root) / "runs" / "legacy_smoke" / family
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step(f"{case.display_name}：先执行示例权重验证")
    pre_val = run_legacy_validation(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        run_name=f"{family}_preval",
        project_dir=str(run_root / "val"),
        cfg=case.val_cfg,
        workers=0,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    if on_step is not None:
        on_step(f"{case.display_name}：执行 1 epoch 训练 smoke")
    train_result = run_legacy_training(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        run_name=f"{family}_train",
        project_dir=str(run_root / "train"),
        cfg=case.train_cfg,
        workers=0,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )
    trained_weights = _resolve_trained_weights(train_result.save_dir)

    if on_step is not None:
        on_step(f"{case.display_name}：对训练输出权重执行验证 smoke")
    post_val = run_legacy_validation(
        runtime,
        weights=trained_weights,
        data=dataset_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        run_name=f"{family}_postval",
        project_dir=str(run_root / "val"),
        cfg=case.val_cfg,
        workers=0,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    return LegacySmokeResult(
        family=family,
        display_name=case.display_name,
        dataset_yaml=dataset_yaml,
        source_weights=weights_path,
        train_save_dir=train_result.save_dir,
        trained_weights=trained_weights,
        pre_validation_metrics=pre_val.metrics,
        post_validation_metrics=post_val.metrics,
    )


def run_all_legacy_runtime_smokes(
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int = 64,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> list[LegacySmokeResult]:
    results: list[LegacySmokeResult] = []
    for family in LEGACY_YOLO_FAMILIES:
        results.append(
            run_legacy_runtime_smoke(
                family,
                config=config,
                project_root=project_root,
                device=device,
                imgsz=imgsz,
                epochs=epochs,
                batch=batch,
                on_step=on_step,
            )
        )
    return results


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "LegacySmokeCase",
    "LegacySmokeResult",
    "default_runtime_config",
    "ensure_legacy_smoke_weights",
    "prepare_legacy_smoke_dataset",
    "run_all_legacy_runtime_smokes",
    "run_legacy_runtime_smoke",
]
