#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset conversion helpers for YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path
import json
import shutil

from yolov8.adapters.yolo_ecosystem_bridge_variants import (
    _YOLOX_VARIANT_SPECS,
    _resolve_yolox_variant,
)
from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_dataset_yaml(data: str) -> tuple[dict, Path]:
    import yaml

    data_path = Path(str(data)).resolve()
    payload = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise RuntimeError(f"数据配置不是有效的 YAML 映射：{data_path}")
    return payload, data_path.parent


def _dataset_root(base_dir: Path, payload: dict) -> Path:
    raw_root = str(payload.get("path", "") or "").strip()
    if not raw_root:
        return base_dir.resolve()
    root = Path(raw_root)
    if not root.is_absolute():
        root = (base_dir / root).resolve()
    return root.resolve()


def _resolve_dataset_entry(dataset_root: Path, base_dir: Path, payload: dict, key: str) -> Path:
    raw = str(payload.get(key, "") or "").strip()
    if not raw:
        raise RuntimeError(f"数据配置缺少 {key} 字段")
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve()
    rooted = (dataset_root / candidate).resolve()
    if rooted.exists():
        return rooted
    return (base_dir / candidate).resolve()


def _collect_dataset_images(entry: Path) -> list[str]:
    if entry.is_file() and entry.suffix.lower() == ".txt":
        image_paths: list[str] = []
        for line in entry.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            image_path = Path(stripped)
            if not image_path.is_absolute():
                image_path = (entry.parent / image_path).resolve()
            image_paths.append(str(image_path))
        return image_paths

    if entry.is_file():
        return [str(entry.resolve())]

    if entry.is_dir():
        images = sorted(
            str(path.resolve())
            for path in entry.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        if images:
            return images

    raise RuntimeError(f"无法从数据集入口收集图片：{entry}")


def _extract_dataset_names(payload: dict) -> list[str]:
    names_value = payload.get("names")
    if isinstance(names_value, dict):
        ordered = sorted(names_value.items(), key=lambda item: int(item[0]))
        return [str(name) for _, name in ordered]
    if isinstance(names_value, (list, tuple)):
        return [str(name) for name in names_value]

    nc_value = payload.get("nc")
    try:
        count = int(nc_value)
    except (TypeError, ValueError):
        count = 1
    return [f"class_{index}" for index in range(count)]


def _write_list_file(path: Path, items: list[str]) -> None:
    path.write_text("\n".join(items) + "\n", encoding="utf-8")


def _locate_yolo_label(image_path: Path) -> Path | None:
    direct_candidate = image_path.with_suffix(".txt")
    if direct_candidate.exists():
        return direct_candidate

    parts = list(image_path.parts)
    for index, part in enumerate(parts):
        if part.lower() == "images":
            label_parts = parts.copy()
            label_parts[index] = "labels"
            candidate = Path(*label_parts).with_suffix(".txt")
            if candidate.exists():
                return candidate
    return None


def _read_image_size(image_path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
    return int(width), int(height)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def _build_coco_dataset(
    images: list[str],
    class_names: list[str],
    split_dir: Path,
) -> tuple[list[dict], list[dict]]:
    images_payload: list[dict] = []
    annotations_payload: list[dict] = []
    annotation_id = 1
    for image_id, image_text in enumerate(images, 1):
        image_path = Path(image_text).resolve()
        target_name = f"{image_id:06d}_{image_path.name}"
        target_path = split_dir / target_name
        if not target_path.exists():
            shutil.copy2(image_path, target_path)
        width, height = _read_image_size(image_path)
        images_payload.append(
            {
                "id": image_id,
                "file_name": target_name,
                "width": width,
                "height": height,
            }
        )
        label_path = _locate_yolo_label(image_path)
        if not label_path or not label_path.exists():
            continue
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(float(parts[0]))
                cx = float(parts[1]) * width
                cy = float(parts[2]) * height
                bw = float(parts[3]) * width
                bh = float(parts[4]) * height
            except (TypeError, ValueError):
                continue
            x = _clamp(cx - bw / 2.0, 0.0, float(width))
            y = _clamp(cy - bh / 2.0, 0.0, float(height))
            bw = _clamp(bw, 0.0, float(width) - x)
            bh = _clamp(bh, 0.0, float(height) - y)
            if bw <= 0 or bh <= 0:
                continue
            annotations_payload.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "bbox": [round(x, 4), round(y, 4), round(bw, 4), round(bh, 4)],
                    "area": round(bw * bh, 4),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            annotation_id += 1
    return images_payload, annotations_payload


def _write_coco_annotation_file(path: Path, images: list[str], class_names: list[str], split_dir: Path) -> None:
    images_payload, annotations_payload = _build_coco_dataset(images, class_names, split_dir)
    payload = {
        "images": images_payload,
        "annotations": annotations_payload,
        "categories": [
            {"id": index + 1, "name": name, "supercategory": "object"}
            for index, name in enumerate(class_names)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _prepare_yolox_dataset(
    *,
    data: str,
    project_dir: str,
    run_name: str,
) -> tuple[str, str]:
    payload, base_dir = _load_dataset_yaml(data)
    root = _dataset_root(base_dir, payload)
    train_entry = _resolve_dataset_entry(root, base_dir, payload, "train")
    val_entry = _resolve_dataset_entry(root, base_dir, payload, "val")
    train_images = _collect_dataset_images(train_entry)
    val_images = _collect_dataset_images(val_entry)
    class_names = _extract_dataset_names(payload)

    stage_root = Path(project_dir) / run_name / "_yolox_dataset"
    train_root = stage_root / "train2017"
    val_root = stage_root / "val2017"
    ann_root = stage_root / "annotations"
    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)
    ann_root.mkdir(parents=True, exist_ok=True)

    train_ann = ann_root / "instances_train2017.json"
    val_ann = ann_root / "instances_val2017.json"
    _write_coco_annotation_file(train_ann, train_images, class_names, train_root)
    _write_coco_annotation_file(val_ann, val_images, class_names, val_root)
    return str(stage_root), str(len(class_names))


def _write_yolox_exp_file(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    data: str,
    imgsz: int,
    epochs: int,
    workers: int | None,
    project_dir: str,
    run_name: str,
) -> str:
    variant = _resolve_yolox_variant(weights)
    if not variant:
        raise RuntimeError("当前 YOLOX 权重名称无法映射到已支持的 yolox_nano/tiny/s/m/l/x 变体。")
    spec = _YOLOX_VARIANT_SPECS[variant]
    dataset_dir, num_classes = _prepare_yolox_dataset(
        data=data,
        project_dir=project_dir,
        run_name=run_name,
    )
    exp_file = Path(project_dir) / run_name / f"{variant}_custom_exp.py"
    worker_count = max(0, int(workers if workers is not None else 0))
    exp_file.parent.mkdir(parents=True, exist_ok=True)
    exp_file.write_text(
        "\n".join(
            [
                "import os",
                "",
                "from yolox.exp import Exp as MyExp",
                "",
                "",
                "class Exp(MyExp):",
                "    def __init__(self):",
                "        super().__init__()",
                f"        self.depth = {spec['depth']}",
                f"        self.width = {spec['width']}",
                f"        self.exp_name = {run_name!r}",
                f"        self.output_dir = {str(Path(project_dir).resolve())!r}",
                f"        self.data_dir = {str(Path(dataset_dir).resolve())!r}",
                "        self.train_ann = 'instances_train2017.json'",
                "        self.val_ann = 'instances_val2017.json'",
                f"        self.num_classes = {num_classes}",
                f"        self.max_epoch = {int(epochs)}",
                f"        self.data_num_workers = {worker_count}",
                "        self.eval_interval = 1",
                f"        self.input_size = ({int(imgsz)}, {int(imgsz)})",
                f"        self.test_size = ({int(imgsz)}, {int(imgsz)})",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return str(exp_file)


__all__ = [
    "_IMAGE_SUFFIXES",
    "_build_coco_dataset",
    "_clamp",
    "_collect_dataset_images",
    "_dataset_root",
    "_extract_dataset_names",
    "_load_dataset_yaml",
    "_locate_yolo_label",
    "_prepare_yolox_dataset",
    "_read_image_size",
    "_resolve_dataset_entry",
    "_write_coco_annotation_file",
    "_write_list_file",
    "_write_yolox_exp_file",
]
