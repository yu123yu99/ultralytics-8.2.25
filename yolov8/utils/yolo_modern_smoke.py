#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared real-smoke helpers for modern Ultralytics YOLO families."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import os
import shutil

import yaml

from yolov8.utils.yolo_family_adapter import (
    extract_validation_metrics,
    family_to_version,
    load_yolo_family_model,
)

_DETECT_LIKE_TASKS = ("detect", "segment", "pose", "obb")
_CACHE_FILES = (
    "labels/train.cache",
    "labels/val.cache",
    "images/.train_cache.json",
    "images/.val_cache.json",
    "annotations/instances_val.json",
)


@dataclass(slots=True)
class ModernYoloSmokeCase:
    family: str
    task_type: str
    display_name: str
    weights_name: str = ""
    model_cfg_relpath: str = ""
    default_imgsz: int = 64
    train_from_cfg: bool = False


@dataclass(slots=True)
class ModernYoloSmokeResult:
    family: str
    version: str
    task_type: str
    display_name: str
    dataset_ref: str
    pretrained_source_ref: str
    train_source_ref: str
    train_save_dir: str
    trained_weights: str
    pre_validation_metrics: dict[str, object]
    post_validation_metrics: dict[str, object]

    @property
    def source_weights(self) -> str:
        return self.pretrained_source_ref or self.train_source_ref


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _weights_dir(smoke_name: str, project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "yolov8" / "weights" / smoke_name


def _smoke_root(smoke_name: str, project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "data" / smoke_name


def _run_root(smoke_name: str, project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "runs" / smoke_name


def _load_sample_boxes(project_root: str | Path | None = None) -> dict[str, list[tuple[float, float, float, float]]]:
    root = _project_root(project_root)
    labels_dir = root / "data" / "labels" / "auto_samples"
    boxes: dict[str, list[tuple[float, float, float, float]]] = {}
    for stem in ("bus", "zidane"):
        sample_boxes: list[tuple[float, float, float, float]] = []
        for line in (labels_dir / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            sample_boxes.append(tuple(float(value) for value in parts[1:5]))
        if not sample_boxes:
            raise RuntimeError(f"样本 {stem} 缺少可用标注，无法构建 smoke 数据集。")
        boxes[stem] = sample_boxes
    return boxes


def _copy_sample_images(destination: Path, project_root: str | Path | None = None) -> None:
    root = _project_root(project_root)
    destination.mkdir(parents=True, exist_ok=True)
    for stem in ("bus", "zidane"):
        shutil.copy2(root / "data" / "samples" / f"{stem}.jpg", destination / f"{stem}.jpg")


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines).strip()
    path.write_text(f"{content}\n" if content else "", encoding="utf-8")


def _clear_dataset_caches(dataset_root: Path) -> None:
    for relative in _CACHE_FILES:
        target = dataset_root / relative
        if target.exists():
            target.unlink()


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _bbox_to_polygon(xc: float, yc: float, w: float, h: float) -> tuple[float, ...]:
    x1 = _clamp01(xc - w / 2)
    y1 = _clamp01(yc - h / 2)
    x2 = _clamp01(xc + w / 2)
    y2 = _clamp01(yc - h / 2)
    x3 = _clamp01(xc + w / 2)
    y3 = _clamp01(yc + h / 2)
    x4 = _clamp01(xc - w / 2)
    y4 = _clamp01(yc + h / 2)
    return (x1, y1, x2, y2, x3, y3, x4, y4)


def _bbox_to_pose_keypoints(xc: float, yc: float, w: float, h: float) -> list[float]:
    left = _clamp01(xc - w * 0.25)
    right = _clamp01(xc + w * 0.25)
    top = _clamp01(yc - h * 0.35)
    upper = _clamp01(yc - h * 0.18)
    mid = _clamp01(yc)
    lower = _clamp01(yc + h * 0.18)
    bottom = _clamp01(yc + h * 0.35)
    points = [
        (xc, top),
        (xc, upper),
        (left, upper),
        (right, upper),
        (left, mid),
        (right, mid),
        (left, lower),
        (right, lower),
        (left, bottom),
        (right, bottom),
        (_clamp01(xc - w * 0.15), upper),
        (_clamp01(xc + w * 0.15), upper),
        (_clamp01(xc - w * 0.18), lower),
        (_clamp01(xc + w * 0.18), lower),
        (_clamp01(xc - w * 0.08), bottom),
        (_clamp01(xc + w * 0.08), bottom),
        (xc, bottom),
    ]
    keypoints: list[float] = []
    for px, py in points:
        keypoints.extend([round(px, 6), round(py, 6), 2.0])
    return keypoints


def _build_detect_like_dataset(
    smoke_name: str,
    task_type: str,
    *,
    project_root: str | Path | None = None,
) -> str:
    dataset_root = _smoke_root(smoke_name, project_root) / task_type
    train_images = dataset_root / "images" / "train"
    val_images = dataset_root / "images" / "val"
    train_labels = dataset_root / "labels" / "train"
    val_labels = dataset_root / "labels" / "val"
    for path in (train_images, val_images, train_labels, val_labels):
        path.mkdir(parents=True, exist_ok=True)

    _copy_sample_images(train_images, project_root)
    _copy_sample_images(val_images, project_root)

    sample_boxes = _load_sample_boxes(project_root)
    for stem, boxes in sample_boxes.items():
        train_lines: list[str] = []
        val_lines: list[str] = []
        for xc, yc, w, h in boxes:
            if task_type == "detect":
                line = f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
            elif task_type in {"segment", "obb"}:
                polygon = " ".join(f"{value:.6f}" for value in _bbox_to_polygon(xc, yc, w, h))
                line = f"0 {polygon}"
            else:
                keypoints = " ".join(f"{value:.6f}" for value in _bbox_to_pose_keypoints(xc, yc, w, h))
                line = f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {keypoints}"
            train_lines.append(line)
            val_lines.append(line)
            if task_type == "pose":
                break
        _write_lines(train_labels / f"{stem}.txt", train_lines)
        _write_lines(val_labels / f"{stem}.txt", val_lines)

    payload: dict[str, object] = {
        "path": str(dataset_root),
        "train": str(train_images),
        "val": str(val_images),
        "nc": 1,
        "names": ["target"],
    }
    if task_type == "pose":
        payload["kpt_shape"] = [17, 3]
        payload["flip_idx"] = list(range(17))
    data_yaml = dataset_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    _clear_dataset_caches(dataset_root)
    return str(data_yaml)


def _build_classify_dataset(smoke_name: str, project_root: str | Path | None = None) -> str:
    dataset_root = _smoke_root(smoke_name, project_root) / "classify"
    layout = {
        "train/person": ("zidane.jpg",),
        "train/vehicle": ("bus.jpg",),
        "val/person": ("zidane.jpg",),
        "val/vehicle": ("bus.jpg",),
    }
    root = _project_root(project_root)
    for relative_dir, image_names in layout.items():
        target_dir = dataset_root / relative_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for image_name in image_names:
            shutil.copy2(root / "data" / "samples" / image_name, target_dir / image_name)
    return str(dataset_root)


def prepare_modern_smoke_datasets(
    smoke_name: str,
    *,
    task_order: tuple[str, ...],
    project_root: str | Path | None = None,
) -> dict[str, str]:
    dataset_map: dict[str, str] = {}
    for task_type in task_order:
        if task_type == "classify":
            dataset_map[task_type] = _build_classify_dataset(smoke_name, project_root=project_root)
        else:
            dataset_map[task_type] = _build_detect_like_dataset(
                smoke_name,
                task_type,
                project_root=project_root,
            )
    return dataset_map


@contextmanager
def _pushd(target: Path):
    old_cwd = Path.cwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def _download_official_weight(weights_name: str, target: Path, on_step=None) -> str:
    from ultralytics.utils.downloads import attempt_download_asset

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        if on_step is not None:
            on_step(f"复用已有权重：{target.name}")
        return str(target)

    if on_step is not None:
        on_step(f"下载官方权重：{weights_name}")
    with _pushd(target.parent):
        resolved = Path(attempt_download_asset(weights_name, repo="ultralytics/assets")).resolve()
    if resolved != target.resolve():
        shutil.copy2(resolved, target)
    return str(target)


def ensure_modern_smoke_weights(
    case: ModernYoloSmokeCase,
    *,
    smoke_name: str,
    project_root: str | Path | None = None,
    on_step=None,
) -> str:
    if not case.weights_name:
        raise ValueError(f"{case.display_name} 没有配置官方权重。")

    target = _weights_dir(smoke_name, project_root) / case.weights_name
    if target.exists() and target.stat().st_size > 0:
        return str(target)

    root = _project_root(project_root)
    for candidate in (
        root / "yolov8" / "weights" / case.weights_name,
        root / case.weights_name,
    ):
        if candidate.exists() and candidate.stat().st_size > 0:
            target.parent.mkdir(parents=True, exist_ok=True)
            if candidate.resolve() != target.resolve():
                shutil.copy2(candidate, target)
            if on_step is not None:
                on_step(f"复用本地权重：{candidate.name}")
            return str(target)

    return _download_official_weight(case.weights_name, target, on_step=on_step)


def resolve_model_cfg_path(model_cfg_relpath: str) -> str:
    if not model_cfg_relpath:
        raise ValueError("缺少模型配置路径。")
    import ultralytics

    package_root = Path(ultralytics.__file__).resolve().parent
    cfg_path = package_root / model_cfg_relpath
    if not cfg_path.exists():
        raise FileNotFoundError(f"未找到模型配置：{cfg_path}")
    return str(cfg_path)


def resolve_modern_smoke_sources(
    case: ModernYoloSmokeCase,
    *,
    smoke_name: str,
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[str, str]:
    pretrained_ref = ""
    if case.weights_name:
        pretrained_ref = ensure_modern_smoke_weights(
            case,
            smoke_name=smoke_name,
            project_root=project_root,
            on_step=on_step,
        )
    if case.train_from_cfg:
        return pretrained_ref, resolve_model_cfg_path(case.model_cfg_relpath)
    if pretrained_ref:
        return pretrained_ref, pretrained_ref
    if case.model_cfg_relpath:
        return pretrained_ref, resolve_model_cfg_path(case.model_cfg_relpath)
    raise ValueError(f"{case.display_name} 缺少训练来源。")


def _resolve_device(device: str) -> str:
    if str(device or "").lower() != "auto":
        return str(device)
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _resolve_trained_weights(model) -> tuple[str, str]:
    trainer = getattr(model, "trainer", None)
    if trainer is None:
        raise RuntimeError("训练完成后未发现 trainer，无法定位输出权重。")
    save_dir = str(Path(getattr(trainer, "save_dir", "") or ""))
    for attr_name in ("best", "last"):
        candidate = Path(str(getattr(trainer, attr_name, "") or ""))
        if candidate.exists():
            return save_dir, str(candidate)
    raise RuntimeError(f"未在 {save_dir} 找到训练输出权重。")


def _validate_model(
    model_ref: str,
    dataset_ref: str,
    *,
    imgsz: int,
    batch: int,
    device: str,
) -> dict[str, object]:
    model, profile = load_yolo_family_model(model_ref)
    metrics = model.val(
        data=dataset_ref,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        plots=False,
        save_json=False,
        verbose=False,
    )
    return extract_validation_metrics(
        metrics,
        task_type=profile.task_type,
        family=profile.family,
        version=profile.version,
    )


def _train_model(
    model_ref: str,
    dataset_ref: str,
    *,
    smoke_name: str,
    family: str,
    task_type: str,
    imgsz: int,
    epochs: int,
    batch: int,
    device: str,
    project_root: str | Path | None = None,
) -> tuple[str, str]:
    model, _ = load_yolo_family_model(model_ref)
    run_root = _run_root(smoke_name, project_root)
    train_kwargs = {
        "data": dataset_ref,
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": device,
        "workers": 0,
        "project": str(run_root),
        "name": f"{family}_{task_type}_train",
        "exist_ok": True,
        "plots": False,
        "verbose": False,
        "patience": 1,
    }
    if task_type in _DETECT_LIKE_TASKS:
        train_kwargs.update(
            {
                "single_cls": True,
                "mosaic": 0.0,
                "mixup": 0.0,
                "copy_paste": 0.0,
                "degrees": 0.0,
                "translate": 0.0,
                "scale": 0.0,
                "shear": 0.0,
                "perspective": 0.0,
                "fliplr": 0.0,
                "flipud": 0.0,
                "hsv_h": 0.0,
                "hsv_s": 0.0,
                "hsv_v": 0.0,
            }
        )
    else:
        train_kwargs.update({"erasing": 0.0, "auto_augment": None})

    model.train(**train_kwargs)
    return _resolve_trained_weights(model)


def _build_skipped_prevalidation(case: ModernYoloSmokeCase) -> dict[str, object]:
    return {
        "skipped": True,
        "reason": "当前任务没有官方预训练权重，已直接从模型配置执行 1 epoch 训练 smoke。",
        "task_type": case.task_type,
        "family": case.family,
        "version": family_to_version(case.family),
    }


def run_modern_yolo_task_smoke(
    case: ModernYoloSmokeCase,
    *,
    smoke_name: str,
    task_order: tuple[str, ...],
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> ModernYoloSmokeResult:
    pretrained_ref, train_source_ref = resolve_modern_smoke_sources(
        case,
        smoke_name=smoke_name,
        project_root=project_root,
        on_step=on_step,
    )
    dataset_map = prepare_modern_smoke_datasets(
        smoke_name,
        task_order=task_order,
        project_root=project_root,
    )
    dataset_ref = dataset_map[case.task_type]
    resolved_device = _resolve_device(device)
    resolved_imgsz = int(imgsz or case.default_imgsz)

    if pretrained_ref:
        if on_step is not None:
            on_step(f"{case.display_name}：先验证官方预训练权重")
        pre_validation = _validate_model(
            pretrained_ref,
            dataset_ref,
            imgsz=resolved_imgsz,
            batch=int(batch),
            device=resolved_device,
        )
    else:
        if on_step is not None:
            on_step(f"{case.display_name}：当前无官方预训练权重，跳过预验证")
        pre_validation = _build_skipped_prevalidation(case)

    if on_step is not None:
        train_label = "模型配置" if case.train_from_cfg else "预训练权重"
        on_step(f"{case.display_name}：基于{train_label}执行 1 epoch 训练 smoke")
    train_save_dir, trained_weights = _train_model(
        train_source_ref,
        dataset_ref,
        smoke_name=smoke_name,
        family=case.family,
        task_type=case.task_type,
        imgsz=resolved_imgsz,
        epochs=int(epochs),
        batch=int(batch),
        device=resolved_device,
        project_root=project_root,
    )

    if on_step is not None:
        on_step(f"{case.display_name}：验证训练产物")
    post_validation = _validate_model(
        trained_weights,
        dataset_ref,
        imgsz=resolved_imgsz,
        batch=int(batch),
        device=resolved_device,
    )

    return ModernYoloSmokeResult(
        family=case.family,
        version=family_to_version(case.family),
        task_type=case.task_type,
        display_name=case.display_name,
        dataset_ref=dataset_ref,
        pretrained_source_ref=pretrained_ref,
        train_source_ref=train_source_ref,
        train_save_dir=train_save_dir,
        trained_weights=trained_weights,
        pre_validation_metrics=pre_validation,
        post_validation_metrics=post_validation,
    )


def run_all_modern_yolo_task_smokes(
    cases: dict[str, ModernYoloSmokeCase],
    task_order: tuple[str, ...],
    *,
    smoke_name: str,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> list[ModernYoloSmokeResult]:
    results: list[ModernYoloSmokeResult] = []
    for task_type in task_order:
        results.append(
            run_modern_yolo_task_smoke(
                cases[task_type],
                smoke_name=smoke_name,
                task_order=task_order,
                project_root=project_root,
                device=device,
                imgsz=imgsz,
                epochs=epochs,
                batch=batch,
                on_step=on_step,
            )
        )
    return results


__all__ = [
    "ModernYoloSmokeCase",
    "ModernYoloSmokeResult",
    "ensure_modern_smoke_weights",
    "prepare_modern_smoke_datasets",
    "resolve_model_cfg_path",
    "resolve_modern_smoke_sources",
    "run_all_modern_yolo_task_smokes",
    "run_modern_yolo_task_smoke",
]
