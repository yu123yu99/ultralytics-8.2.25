from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import yaml

try:
    from .dataset_schema import IntersectionDatasetConfig, SourceConfig
except ImportError:  # pragma: no cover - supports direct script execution
    from dataset_schema import IntersectionDatasetConfig, SourceConfig


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _config_base_dir(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if resolved.parent.name == "traffic_intersection" and resolved.parent.parent.name == "tools":
        return resolved.parents[2]
    return resolved.parent


def _resolve_config_path(raw_path: object, *, base_dir: Path) -> Path:
    expanded = os.path.expandvars(str(raw_path)).strip()
    path = Path(expanded)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _load_config(config_path: Path) -> IntersectionDatasetConfig:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_dir = _config_base_dir(config_path)
    sources = {
        name: SourceConfig(
            name=name,
            enabled=bool(payload.get("enabled", True)),
            root=_resolve_config_path(payload["root"], base_dir=base_dir),
            options={k: v for k, v in payload.items() if k not in {"enabled", "root"}},
        )
        for name, payload in raw["sources"].items()
    }
    return IntersectionDatasetConfig(
        dataset_name=str(raw["dataset_name"]),
        output_root=_resolve_config_path(raw["output_root"], base_dir=base_dir),
        target_classes=list(raw["target_classes"]),
        sources=sources,
    )


def _validate_enabled_sources(config: IntersectionDatasetConfig) -> None:
    enabled_sources = [source for source in config.sources.values() if source.enabled]
    if not enabled_sources:
        raise ValueError("至少需要启用一个交通路口数据源。")

    missing_sources = [f"{source.name}: {source.root}" for source in enabled_sources if not source.root.is_dir()]
    if missing_sources:
        detail = "；".join(missing_sources)
        raise FileNotFoundError(f"已启用的数据源路径不存在：{detail}")


def _safe_remove_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def _write_yolo_label(dst: Path, rows: Iterable[Tuple[int, float, float, float, float]]) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        dst.write_text("", encoding="utf-8")
        return 0
    lines = [
        f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
        for cls_id, xc, yc, w, h in rows
    ]
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def _remap_existing_yolo_label(
    src_label: Path,
    mapping: Dict[int, int],
    dst_label: Path,
) -> Counter:
    counter: Counter = Counter()
    rows: List[Tuple[int, float, float, float, float]] = []
    for line in src_label.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        source_id = int(float(parts[0]))
        if source_id not in mapping:
            continue
        target_id = mapping[source_id]
        xc, yc, w, h = map(float, parts[1:])
        rows.append((target_id, xc, yc, w, h))
        counter[target_id] += 1
    _write_yolo_label(dst_label, rows)
    return counter


def _stable_split(name: str, train_ratio: float) -> str:
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return "train" if bucket < train_ratio else "val"


def _normalized_image_lookup(root: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    for image_path in root.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
            lookup[image_path.stem] = image_path
    return lookup


class BuildContext:
    def __init__(self, config: IntersectionDatasetConfig) -> None:
        self.config = config
        self.stats = {
            "images": Counter(),
            "labels": Counter(),
            "classes": Counter(),
            "sources": defaultdict(lambda: {"images": Counter(), "labels": Counter(), "classes": Counter()}),
        }
        self.output_images = {
            "train": config.output_root / "images" / "train",
            "val": config.output_root / "images" / "val",
        }
        self.output_labels = {
            "train": config.output_root / "labels" / "train",
            "val": config.output_root / "labels" / "val",
        }

    def reset_output(self) -> None:
        _safe_remove_dir(self.config.output_root / "images")
        _safe_remove_dir(self.config.output_root / "labels")

    def add_sample(
        self,
        source_name: str,
        split: str,
        source_image: Path,
        label_rows: Iterable[Tuple[int, float, float, float, float]],
        dest_stem: str,
    ) -> None:
        image_dst = self.output_images[split] / f"{dest_stem}{source_image.suffix.lower()}"
        label_dst = self.output_labels[split] / f"{dest_stem}.txt"
        _link_or_copy(source_image, image_dst)
        written = _write_yolo_label(label_dst, label_rows)
        self.stats["images"][split] += 1
        self.stats["labels"][split] += written
        self.stats["sources"][source_name]["images"][split] += 1
        self.stats["sources"][source_name]["labels"][split] += written
        if written:
            for line in label_dst.read_text(encoding="utf-8").splitlines():
                class_id = int(line.split()[0])
                self.stats["classes"][class_id] += 1
                self.stats["sources"][source_name]["classes"][class_id] += 1


def _build_bdd(ctx: BuildContext, source: SourceConfig) -> None:
    mapping = {
        0: ctx.config.class_to_id["person"],
        1: ctx.config.class_to_id["rider"],
        2: ctx.config.class_to_id["car"],
        3: ctx.config.class_to_id["truck"],
        4: ctx.config.class_to_id["bus"],
        5: ctx.config.class_to_id["train"],
        6: ctx.config.class_to_id["motorcycle"],
        7: ctx.config.class_to_id["bicycle"],
        8: ctx.config.class_to_id["traffic_light"],
        9: ctx.config.class_to_id["traffic_sign"],
    }
    for split_name, bdd_split in {"train": "train", "val": "val"}.items():
        image_root = source.root / "images" / bdd_split
        label_root = source.root / "labels" / bdd_split
        for image_path in image_root.glob("*"):
            if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            label_path = label_root / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            dest_stem = f"bdd__{bdd_split}__{image_path.stem}"
            label_dst = ctx.output_labels[split_name] / f"{dest_stem}.txt"
            image_dst = ctx.output_images[split_name] / f"{dest_stem}{image_path.suffix.lower()}"
            _link_or_copy(image_path, image_dst)
            counter = _remap_existing_yolo_label(label_path, mapping, label_dst)
            ctx.stats["images"][split_name] += 1
            ctx.stats["labels"][split_name] += sum(counter.values())
            ctx.stats["sources"][source.name]["images"][split_name] += 1
            ctx.stats["sources"][source.name]["labels"][split_name] += sum(counter.values())
            for class_id, count in counter.items():
                ctx.stats["classes"][class_id] += count
                ctx.stats["sources"][source.name]["classes"][class_id] += count


def _build_uadetrac(ctx: BuildContext, source: SourceConfig) -> None:
    mapping = {
        0: ctx.config.class_to_id["bus"],
        1: ctx.config.class_to_id["car"],
        2: ctx.config.class_to_id["truck"],
        3: ctx.config.class_to_id["car"],  # van -> car
    }
    for split_name, ds_split in {"train": "train", "val": "valid"}.items():
        image_root = source.root / ds_split / "images"
        label_root = source.root / ds_split / "labels"
        for image_path in image_root.glob("*"):
            if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            label_path = label_root / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            dest_stem = f"uadetrac__{ds_split}__{image_path.stem}"
            label_dst = ctx.output_labels[split_name] / f"{dest_stem}.txt"
            image_dst = ctx.output_images[split_name] / f"{dest_stem}{image_path.suffix.lower()}"
            _link_or_copy(image_path, image_dst)
            counter = _remap_existing_yolo_label(label_path, mapping, label_dst)
            ctx.stats["images"][split_name] += 1
            ctx.stats["labels"][split_name] += sum(counter.values())
            ctx.stats["sources"][source.name]["images"][split_name] += 1
            ctx.stats["sources"][source.name]["labels"][split_name] += sum(counter.values())
            for class_id, count in counter.items():
                ctx.stats["classes"][class_id] += count
                ctx.stats["sources"][source.name]["classes"][class_id] += count


def _build_dawn(ctx: BuildContext, source: SourceConfig) -> None:
    mapping = {
        1: ctx.config.class_to_id["person"],
        2: ctx.config.class_to_id["bicycle"],
        3: ctx.config.class_to_id["car"],
        4: ctx.config.class_to_id["bus"],
        6: ctx.config.class_to_id["truck"],
        7: ctx.config.class_to_id["motorcycle"],
    }
    train_ratio = float(source.options.get("train_ratio", 0.85))
    image_lookup = _normalized_image_lookup(source.root / "images")
    for label_path in sorted((source.root / "labels").glob("*.txt")):
        image_path = image_lookup.get(label_path.stem)
        if image_path is None:
            continue
        split_name = _stable_split(label_path.stem, train_ratio)
        dest_stem = f"dawn__{split_name}__{label_path.stem}"
        label_dst = ctx.output_labels[split_name] / f"{dest_stem}.txt"
        image_dst = ctx.output_images[split_name] / f"{dest_stem}{image_path.suffix.lower()}"
        _link_or_copy(image_path, image_dst)
        counter = _remap_existing_yolo_label(label_path, mapping, label_dst)
        ctx.stats["images"][split_name] += 1
        ctx.stats["labels"][split_name] += sum(counter.values())
        ctx.stats["sources"][source.name]["images"][split_name] += 1
        ctx.stats["sources"][source.name]["labels"][split_name] += sum(counter.values())
        for class_id, count in counter.items():
            ctx.stats["classes"][class_id] += count
            ctx.stats["sources"][source.name]["classes"][class_id] += count


def _convert_coco_detection_json(
    annotation_path: Path,
    class_mapping: Dict[str, int],
) -> Dict[str, List[Tuple[int, float, float, float, float]]]:
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in raw["images"]}
    categories = {item["id"]: item["name"] for item in raw["categories"]}
    labels: Dict[str, List[Tuple[int, float, float, float, float]]] = defaultdict(list)
    for ann in raw["annotations"]:
        category_name = categories.get(ann["category_id"])
        if category_name not in class_mapping:
            continue
        image_meta = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        xc = (x + w / 2) / image_meta["width"]
        yc = (y + h / 2) / image_meta["height"]
        wn = w / image_meta["width"]
        hn = h / image_meta["height"]
        labels[image_meta["file_name"]].append((class_mapping[category_name], xc, yc, wn, hn))
    return labels


def _build_acdc(ctx: BuildContext, source: SourceConfig) -> None:
    mapping = {
        "person": ctx.config.class_to_id["person"],
        "rider": ctx.config.class_to_id["rider"],
        "car": ctx.config.class_to_id["car"],
        "truck": ctx.config.class_to_id["truck"],
        "bus": ctx.config.class_to_id["bus"],
        "train": ctx.config.class_to_id["train"],
        "motorcycle": ctx.config.class_to_id["motorcycle"],
        "bicycle": ctx.config.class_to_id["bicycle"],
    }
    weather_names = list(source.options.get("weathers", ["fog", "night", "rain", "snow"]))
    split_map = {"train": "train", "val": "val"}
    for weather in weather_names:
        for split_name, split_token in split_map.items():
            ann_path = source.root / "labels" / weather / f"instancesonly_{weather}_{split_token}_gt_detection.json"
            if not ann_path.exists():
                continue
            converted = _convert_coco_detection_json(ann_path, mapping)
            for rel_path, rows in converted.items():
                image_path = source.root / "images" / rel_path
                if not image_path.exists():
                    continue
                safe_stem = rel_path.replace("\\", "__").replace("/", "__").rsplit(".", 1)[0]
                dest_stem = f"acdc__{weather}__{split_token}__{safe_stem}"
                ctx.add_sample(source.name, split_name, image_path, rows, dest_stem)


def _write_dataset_yaml(ctx: BuildContext) -> Path:
    yaml_path = ctx.config.output_root / "data.yaml"
    payload = {
        "path": str(ctx.config.output_root),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(ctx.config.target_classes)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def _write_summary(ctx: BuildContext) -> Path:
    summary_path = ctx.config.output_root / "build_summary.json"
    payload = {
        "dataset_name": ctx.config.dataset_name,
        "output_root": str(ctx.config.output_root),
        "target_classes": ctx.config.target_classes,
        "images": dict(ctx.stats["images"]),
        "labels": dict(ctx.stats["labels"]),
        "classes": {ctx.config.target_classes[idx]: count for idx, count in sorted(ctx.stats["classes"].items())},
        "sources": {
            name: {
                "images": dict(source_stats["images"]),
                "labels": dict(source_stats["labels"]),
                "classes": {
                    ctx.config.target_classes[idx]: count
                    for idx, count in sorted(source_stats["classes"].items())
                },
            }
            for name, source_stats in ctx.stats["sources"].items()
        },
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def build_dataset(config_path: Path) -> Dict[str, str]:
    config = _load_config(config_path)
    _validate_enabled_sources(config)
    ctx = BuildContext(config)
    ctx.reset_output()

    builders = {
        "bdd100k": _build_bdd,
        "ua_detrac": _build_uadetrac,
        "dawn": _build_dawn,
        "acdc": _build_acdc,
    }
    for source_name, source in config.sources.items():
        if not source.enabled:
            continue
        builder = builders.get(source_name)
        if builder is None:
            raise KeyError(f"不支持的数据源: {source_name}")
        builder(ctx, source)

    dataset_yaml = _write_dataset_yaml(ctx)
    summary_json = _write_summary(ctx)
    return {
        "dataset_yaml": str(dataset_yaml),
        "summary_json": str(summary_json),
        "output_root": str(config.output_root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建交通路口多源 YOLO 检测训练集")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("intersection_dataset_config.yaml"),
        help="数据集构建配置文件",
    )
    args = parser.parse_args()
    result = build_dataset(args.config.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
