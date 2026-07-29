"""Dataset resolution helpers for detection hard-example export."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})


@dataclass(frozen=True, slots=True)
class ValidationImageSample:
    image_path: Path
    label_path: Path
    output_relative_path: Path


def _manifest_images(manifest_path: Path) -> list[Path]:
    images: list[Path] = []
    for raw_line in manifest_path.read_text(encoding="utf-8-sig").splitlines():
        value = raw_line.strip()
        if not value:
            continue
        image_path = Path(value).expanduser()
        if not image_path.is_absolute():
            image_path = manifest_path.parent / image_path
        images.append(image_path.resolve())
    return images


def collect_validation_images(entries: Iterable[str | Path]) -> list[Path]:
    images: list[Path] = []
    for raw_entry in entries:
        entry = Path(raw_entry).expanduser().resolve()
        if entry.is_dir():
            images.extend(
                path.resolve()
                for path in entry.rglob("*")
                if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
            )
        elif entry.is_file() and entry.suffix.lower() in _IMAGE_SUFFIXES:
            images.append(entry)
        elif entry.is_file() and entry.suffix.lower() == ".txt":
            images.extend(_manifest_images(entry))
        else:
            raise FileNotFoundError(f"验证集路径不存在或类型不受支持：{entry}")

    unique: dict[str, Path] = {}
    for image_path in images:
        if image_path.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        if not image_path.is_file():
            raise FileNotFoundError(f"验证图片不存在：{image_path}")
        unique.setdefault(str(image_path).casefold(), image_path)
    return sorted(unique.values(), key=lambda path: str(path).casefold())


def image_to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_segment = next(
        (index for index in range(len(parts) - 1, -1, -1) if parts[index].casefold() == "images"),
        None,
    )
    if image_segment is not None:
        parts[image_segment] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def _unique_output_paths(images: list[Path]) -> list[Path]:
    names: dict[str, int] = {}
    for image_path in images:
        key = image_path.name.casefold()
        names[key] = names.get(key, 0) + 1

    output_paths: list[Path] = []
    used: set[str] = set()
    for index, image_path in enumerate(images):
        candidate = Path(image_path.name)
        if names[image_path.name.casefold()] > 1:
            candidate = Path(image_path.parent.name or "source") / image_path.name
        candidate_key = str(candidate).casefold()
        if candidate_key in used:
            candidate = Path(f"sample_{index + 1:06d}") / image_path.name
            candidate_key = str(candidate).casefold()
        used.add(candidate_key)
        output_paths.append(candidate)
    return output_paths


def resolve_validation_image_samples(
    data_config: str | Path,
    *,
    dataset_checker: Callable[..., dict] | None = None,
) -> list[ValidationImageSample]:
    config_path = Path(data_config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"数据集配置不存在：{config_path}")

    if dataset_checker is None:
        from ultralytics.data.utils import check_det_dataset

        dataset_checker = check_det_dataset
    dataset = dataset_checker(str(config_path), autodownload=False)
    val_value = dataset.get("val")
    if not val_value:
        raise ValueError("data.yaml 缺少 val 字段")
    val_entries = val_value if isinstance(val_value, (list, tuple)) else [val_value]
    images = collect_validation_images(val_entries)
    if not images:
        raise ValueError("验证集没有可导出的图片")

    output_paths = _unique_output_paths(images)
    return [
        ValidationImageSample(
            image_path=image_path,
            label_path=image_to_label_path(image_path),
            output_relative_path=output_path,
        )
        for image_path, output_path in zip(images, output_paths, strict=True)
    ]


__all__ = [
    "ValidationImageSample",
    "collect_validation_images",
    "image_to_label_path",
    "resolve_validation_image_samples",
]
