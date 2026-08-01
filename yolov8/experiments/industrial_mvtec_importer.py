"""MVTec AD to YOLO dataset importer for industrial smoke experiments."""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Any

import yaml
from PIL import Image

from yolov8.experiments.industrial_manifest import (
    IndustrialManifest,
    ManifestBatch,
    ManifestSample,
)
from yolov8.utils.common.atomic_directory import AtomicDirectoryPublisher
from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
)


YOLO_SPLITS = ("train", "val", "test")
YOLO_COORDINATE_PRECISION = 6


@dataclass(slots=True)
class MvtecImportSettings:
    dataset_name: str
    output_dir: Path
    source_root: Path | None
    repo_id: str
    classes: list[str]
    condition_tags: list[str]
    split_counts: dict[str, int]
    random_seed: int
    download_workers: int
    manifest_filename: str = "manifest.yaml"
    source_cache_dir: Path | None = None
    class_map: dict[str, str] = field(default_factory=dict)
    source_split: str = ""


@dataclass(slots=True)
class MvtecImportResult:
    dataset_dir: str
    data_yaml: str
    manifest_path: str
    total_images: int
    split_counts: dict[str, int]
    class_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class _SelectedSample:
    source: dict[str, Any]
    class_name: str
    class_index: int
    target_split: str
    target_name: str


def _label_from_field(sample: dict[str, Any], field_name: str) -> str:
    value = sample.get(field_name)
    if isinstance(value, dict):
        return str(value.get("label", "") or "")
    return str(value or "")


def _mask_path(sample: dict[str, Any]) -> str:
    mask = sample.get("defect_mask")
    if isinstance(mask, dict):
        return str(mask.get("mask_path", "") or "")
    return ""


def _safe_token(value: str) -> str:
    token = "".join(char if char.isalnum() else "_" for char in str(value).strip().lower())
    return "_".join(part for part in token.split("_") if part) or "item"


def _target_name(class_name: str, category: str, index: int, source_path: str) -> str:
    suffix = Path(source_path).stem.split("-")[-1]
    extension = Path(source_path).suffix or ".png"
    return f"{_safe_token(class_name)}_{_safe_token(category)}_{index:03d}_{_safe_token(suffix)}{extension.lower()}"


def _bbox_from_mask(mask_path: Path, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    with Image.open(mask_path) as mask_image:
        mask = mask_image.convert("L")
        width, height = mask.size
        if image_size != (width, height):
            width, height = image_size
        pixels = mask.load()
        xs: list[int] = []
        ys: list[int] = []
        for y in range(mask.height):
            for x in range(mask.width):
                if pixels[x, y] > 0:
                    xs.append(x)
                    ys.append(y)
    if not xs or not ys:
        raise ValueError(f"mask does not contain a defect region: {mask_path}")
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    box_width = x_max - x_min + 1
    box_height = y_max - y_min + 1
    center_x = x_min + box_width / 2
    center_y = y_min + box_height / 2
    return (
        center_x / width,
        center_y / height,
        box_width / width,
        box_height / height,
    )


def _format_yolo_bbox(
    class_index: int,
    bbox: tuple[float, float, float, float],
) -> str:
    """Quantize a YOLO box without rounding an edge outside the image."""

    scale = 10**YOLO_COORDINATE_PRECISION
    center_x, center_y, width, height = (
        min(scale, max(0, round(value * scale)))
        for value in bbox
    )
    width = min(width, 2 * center_x, 2 * (scale - center_x))
    height = min(height, 2 * center_y, 2 * (scale - center_y))
    values = (center_x, center_y, width, height)
    coordinates = " ".join(
        f"{value / scale:.{YOLO_COORDINATE_PRECISION}f}"
        for value in values
    )
    return f"{class_index} {coordinates}"


def _write_data_yaml(path: Path, classes: list[str]) -> None:
    payload = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {index: name for index, name in enumerate(classes)},
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")


class MvtecImporter:
    """Convert selected MVTec AD defect-mask samples into a YOLO detection dataset."""

    def __init__(
        self,
        settings: MvtecImportSettings,
        *,
        directory_publisher: AtomicDirectoryPublisher | None = None,
    ):
        self.settings = settings
        self._directory_publisher = (
            directory_publisher
            if directory_publisher is not None
            else AtomicDirectoryPublisher(load_filesystem_retry_settings())
        )

    def run(self) -> MvtecImportResult:
        self._validate_settings()
        samples = self._load_samples()
        selected = self._select_samples(samples)
        source_files = self._prefetch_source_files(selected)
        dataset_dir = self.settings.output_dir.expanduser().resolve()
        split_counts = {split: 0 for split in YOLO_SPLITS}
        class_counts = {class_name: 0 for class_name in self.settings.classes}
        manifest_samples: list[ManifestSample] = []

        with self._directory_publisher.stage(dataset_dir) as staging_dir:
            self._ensure_dataset_dirs(staging_dir)
            for item in selected:
                image_source = source_files[
                    str(item.source.get("filepath", "") or "")
                ]
                mask_source = source_files[_mask_path(item.source)]
                image_target = (
                    staging_dir
                    / "images"
                    / item.target_split
                    / item.target_name
                )
                label_target = (
                    staging_dir
                    / "labels"
                    / item.target_split
                    / f"{Path(item.target_name).stem}.txt"
                )
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_source, image_target)
                with Image.open(image_source) as image:
                    bbox = _bbox_from_mask(mask_source, image.size)
                label_target.write_text(
                    f"{_format_yolo_bbox(item.class_index, bbox)}\n",
                    encoding="utf-8",
                )
                split_counts[item.target_split] += 1
                class_counts[item.class_name] += 1
                manifest_samples.append(
                    ManifestSample(
                        image=(
                            f"images/{item.target_split}/{item.target_name}"
                        ),
                        conditions=list(self.settings.condition_tags),
                        batch_id=f"mvtec_{item.target_split}",
                        sample_type=_label_from_field(
                            item.source,
                            "category",
                        ),
                        notes=(
                            f"source={self.settings.repo_id}; "
                            f"source_image={item.source.get('filepath')}; "
                            f"source_mask={_mask_path(item.source)}; "
                            "original_defect="
                            f"{_label_from_field(item.source, 'defect')}"
                        ),
                    )
                )

            _write_data_yaml(staging_dir / "data.yaml", self.settings.classes)
            IndustrialManifest(
                dataset_name=self.settings.dataset_name,
                dataset_version="",
                random_seed=self.settings.random_seed,
                classes=list(self.settings.classes),
                condition_tags=list(self.settings.condition_tags),
                batches=[
                    ManifestBatch(
                        batch_id=f"mvtec_{split}",
                        capture_date="public_release",
                        camera_model=(
                            "MVTec AD public benchmark imaging setup"
                        ),
                        resolution="source-dependent",
                        light_type=(
                            "controlled industrial inspection lighting"
                        ),
                        light_angle="dataset-defined",
                        sample_type="mixed MVTec AD objects",
                        defect_classes=list(self.settings.classes),
                        conditions=list(self.settings.condition_tags),
                        image_dir=f"images/{split}",
                        label_dir=f"labels/{split}",
                        notes=(
                            "MVTec AD anomalous images converted from pixel "
                            "masks to YOLO bounding boxes."
                        ),
                    )
                    for split in YOLO_SPLITS
                ],
                samples=manifest_samples,
            ).save(staging_dir / self.settings.manifest_filename)

        data_yaml = dataset_dir / "data.yaml"
        manifest_path = dataset_dir / self.settings.manifest_filename
        return MvtecImportResult(
            dataset_dir=str(dataset_dir.resolve()),
            data_yaml=str(data_yaml.resolve()),
            manifest_path=str(manifest_path.resolve()),
            total_images=len(selected),
            split_counts=split_counts,
            class_counts=class_counts,
        )

    def _validate_settings(self) -> None:
        if not self.settings.dataset_name.strip():
            raise ValueError("dataset_name is required")
        if not self.settings.repo_id.strip() and self.settings.source_root is None:
            raise ValueError("repo_id is required when source_root is not provided")
        if not self.settings.classes:
            raise ValueError("classes must not be empty")
        for split in YOLO_SPLITS:
            if int(self.settings.split_counts.get(split, 0) or 0) < 0:
                raise ValueError(f"split count must not be negative: {split}")
        if int(self.settings.download_workers) < 1:
            raise ValueError("download_workers must be at least 1")

    def _ensure_dataset_dirs(self, dataset_dir: Path) -> None:
        for split in YOLO_SPLITS:
            (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _load_samples(self) -> list[dict[str, Any]]:
        samples_file = self._source_file("samples.json")
        payload = yaml.safe_load(samples_file.read_text(encoding="utf-8")) or {}
        samples = payload.get("samples", []) if isinstance(payload, dict) else []
        return [sample for sample in samples if isinstance(sample, dict)]

    def _prefetch_source_files(
        self,
        selected: list[_SelectedSample],
    ) -> dict[str, Path]:
        relative_paths = sorted(
            {
                relative_path
                for item in selected
                for relative_path in (
                    str(item.source.get("filepath", "") or ""),
                    _mask_path(item.source),
                )
            }
        )
        workers = min(int(self.settings.download_workers), len(relative_paths))
        if workers <= 1:
            return {
                relative_path: self._source_file(relative_path)
                for relative_path in relative_paths
            }
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="mvtec-download",
        ) as executor:
            resolved = executor.map(self._source_file, relative_paths)
            return dict(zip(relative_paths, resolved))

    def _select_samples(self, samples: list[dict[str, Any]]) -> list[_SelectedSample]:
        selected: list[_SelectedSample] = []
        class_to_index = {class_name: index for index, class_name in enumerate(self.settings.classes)}
        grouped: dict[str, list[dict[str, Any]]] = {class_name: [] for class_name in self.settings.classes}
        for sample in samples:
            if self.settings.source_split and str(sample.get("split", "") or "") != self.settings.source_split:
                continue
            defect = _label_from_field(sample, "defect")
            class_name = self.settings.class_map.get(defect, defect)
            if class_name not in grouped:
                continue
            if not _mask_path(sample):
                continue
            grouped[class_name].append(sample)

        required_per_class = sum(int(self.settings.split_counts.get(split, 0) or 0) for split in YOLO_SPLITS)
        split_schedule = self._split_schedule()
        for class_name in self.settings.classes:
            candidates = self._stratified_candidates(
                grouped[class_name],
                class_name,
            )
            if len(candidates) < required_per_class:
                raise ValueError(
                    f"not enough MVTec samples for class '{class_name}': "
                    f"required {required_per_class}, found {len(candidates)}"
                )
            for class_sample_index, (local_sample, split) in enumerate(
                zip(candidates[:required_per_class], split_schedule)
            ):
                target_name = _target_name(
                    class_name,
                    _label_from_field(local_sample, "category"),
                    class_sample_index,
                    str(local_sample.get("filepath", "") or ""),
                )
                selected.append(
                    _SelectedSample(
                        source=local_sample,
                        class_name=class_name,
                        class_index=class_to_index[class_name],
                        target_split=split,
                        target_name=target_name,
                    )
                )
        return selected

    def _split_schedule(self) -> list[str]:
        remaining = {
            split: int(self.settings.split_counts.get(split, 0) or 0)
            for split in YOLO_SPLITS
        }
        schedule: list[str] = []
        while any(remaining.values()):
            for split in YOLO_SPLITS:
                if remaining[split] > 0:
                    schedule.append(split)
                    remaining[split] -= 1
        return schedule

    def _stratified_candidates(
        self,
        candidates: list[dict[str, Any]],
        class_name: str,
    ) -> list[dict[str, Any]]:
        seed_material = (
            f"{self.settings.random_seed}:{class_name}".encode("utf-8")
        )
        stable_seed = int.from_bytes(
            sha256(seed_material).digest()[:8],
            byteorder="big",
        )
        randomizer = Random(stable_seed)
        strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for candidate in candidates:
            key = (
                _label_from_field(candidate, "defect"),
                _label_from_field(candidate, "category"),
            )
            strata.setdefault(key, []).append(candidate)

        stratum_keys = sorted(strata)
        randomizer.shuffle(stratum_keys)
        for key in stratum_keys:
            strata[key].sort(
                key=lambda item: str(item.get("filepath", "") or "")
            )
            randomizer.shuffle(strata[key])

        ordered: list[dict[str, Any]] = []
        while stratum_keys:
            remaining_keys: list[tuple[str, str]] = []
            for key in stratum_keys:
                values = strata[key]
                if values:
                    ordered.append(values.pop())
                if values:
                    remaining_keys.append(key)
            stratum_keys = remaining_keys
        return ordered

    def _source_file(self, relative_path: str) -> Path:
        if not relative_path.strip():
            raise ValueError("source file path must not be empty")
        normalized = relative_path.replace("\\", "/")
        if self.settings.source_root is not None:
            root = self.settings.source_root.resolve()
            path = (root / normalized).resolve()
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"MVTec source file is outside source_root: {relative_path}") from exc
            if not path.is_file():
                raise FileNotFoundError(f"MVTec source file not found: {path}")
            return path
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is required to download MVTec AD files") from exc
        return Path(
            hf_hub_download(
                repo_id=self.settings.repo_id,
                repo_type="dataset",
                filename=normalized,
                cache_dir=str(self.settings.source_cache_dir) if self.settings.source_cache_dir else None,
            )
        )


__all__ = ["MvtecImporter", "MvtecImportResult", "MvtecImportSettings"]
