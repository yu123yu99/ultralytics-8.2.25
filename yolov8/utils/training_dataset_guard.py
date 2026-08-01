"""Configuration-driven safety gate for application training entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping

import yaml


YOLO_SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {
    ".bmp",
    ".dib",
    ".dng",
    ".jpeg",
    ".jpg",
    ".mpo",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


class TrainingDatasetGuardError(RuntimeError):
    """Raised when a configured training dataset violates a safety policy."""


@dataclass(frozen=True)
class TrainingDatasetGuardSettings:
    enabled: bool
    smoke_markers: tuple[str, ...]
    industrial_markers: tuple[str, ...]
    max_smoke_epochs: int
    require_manifest: bool
    manifest_filename: str
    minimum_total_images: int
    minimum_split_images: Mapping[str, int]
    minimum_images_per_class: int
    maximum_label_errors: int

    @classmethod
    def from_config(cls, config: Any) -> "TrainingDatasetGuardSettings":
        prefix = "training.dataset_guard"
        split_limits = _config_get(config, f"{prefix}.minimum_split_images", {})
        if not isinstance(split_limits, Mapping):
            split_limits = {}
        return cls(
            enabled=bool(_config_get(config, f"{prefix}.enabled", False)),
            smoke_markers=_normalized_markers(
                _config_get(config, f"{prefix}.smoke_markers", [])
            ),
            industrial_markers=_normalized_markers(
                _config_get(config, f"{prefix}.industrial_markers", [])
            ),
            max_smoke_epochs=_non_negative_int(
                _config_get(config, f"{prefix}.max_smoke_epochs", 0)
            ),
            require_manifest=bool(
                _config_get(config, f"{prefix}.require_manifest", False)
            ),
            manifest_filename=str(
                _config_get(config, f"{prefix}.manifest_filename", "") or ""
            ).strip(),
            minimum_total_images=_non_negative_int(
                _config_get(config, f"{prefix}.minimum_total_images", 0)
            ),
            minimum_split_images={
                split: _non_negative_int(split_limits.get(split, 0))
                for split in YOLO_SPLITS
            },
            minimum_images_per_class=_non_negative_int(
                _config_get(config, f"{prefix}.minimum_images_per_class", 0)
            ),
            maximum_label_errors=_non_negative_int(
                _config_get(config, f"{prefix}.maximum_label_errors", 0)
            ),
        )


@dataclass(frozen=True)
class TrainingDatasetGuardResult:
    allowed: bool
    applicable: bool
    dataset_config: str
    total_images: int = 0
    split_counts: Mapping[str, int] = field(default_factory=dict)
    class_image_counts: Mapping[int, int] = field(default_factory=dict)
    label_errors: int = 0
    issues: tuple[str, ...] = ()

    @property
    def summary(self) -> str:
        if not self.applicable:
            return "数据集不在工业训练门禁范围内"
        if self.allowed:
            if not self.split_counts:
                return "工业/烟雾训练轮次门禁通过"
            return (
                f"训练数据门禁通过：总图像 {self.total_images}，"
                f"划分 {dict(self.split_counts)}，每类图像 {dict(self.class_image_counts)}"
            )
        return "训练数据门禁未通过：" + "；".join(self.issues)


def evaluate_training_dataset(
    data_config: str | Path,
    epochs: Any,
    config: Any,
) -> TrainingDatasetGuardResult:
    """Evaluate the configured smoke and formal-industrial training policy."""

    settings = TrainingDatasetGuardSettings.from_config(config)
    config_text = str(data_config or "").strip()
    if not settings.enabled:
        return TrainingDatasetGuardResult(True, False, config_text)

    identity = config_text.casefold().replace("\\", "/")
    is_smoke = _contains_marker(identity, settings.smoke_markers)
    is_industrial = _contains_marker(identity, settings.industrial_markers)
    requested_epochs = (
        epochs
        if epochs is not None
        else _config_get(config, "training.epochs", None)
    )
    epoch_count = _non_negative_int(requested_epochs)

    if not is_smoke and not is_industrial:
        yaml_path = Path(config_text).expanduser()
        if not yaml_path.is_absolute():
            yaml_path = Path.cwd() / yaml_path
        yaml_path = yaml_path.resolve()
        manifest_identity = _manifest_dataset_identity(
            yaml_path,
            settings.manifest_filename,
        )
        combined_identity = f"{identity} {manifest_identity}"
        is_smoke = _contains_marker(
            combined_identity,
            settings.smoke_markers,
        )
        is_industrial = _contains_marker(
            combined_identity,
            settings.industrial_markers,
        )

    if is_smoke:
        if epoch_count > settings.max_smoke_epochs:
            return TrainingDatasetGuardResult(
                False,
                True,
                config_text,
                issues=(
                    f"烟雾数据集最多允许训练 {settings.max_smoke_epochs} 轮，"
                    f"当前请求 {epoch_count} 轮",
                ),
            )
        return TrainingDatasetGuardResult(True, True, config_text)

    if not is_industrial or epoch_count <= settings.max_smoke_epochs:
        return TrainingDatasetGuardResult(True, is_industrial, config_text)

    yaml_path = Path(config_text).expanduser()
    if not yaml_path.is_absolute():
        yaml_path = Path.cwd() / yaml_path
    yaml_path = yaml_path.resolve()
    if not yaml_path.is_file():
        return TrainingDatasetGuardResult(
            False,
            True,
            str(yaml_path),
            issues=(f"数据配置不存在：{yaml_path}",),
        )

    try:
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return TrainingDatasetGuardResult(
            False,
            True,
            str(yaml_path),
            issues=(f"无法读取数据配置：{exc}",),
        )
    if not isinstance(payload, Mapping):
        return TrainingDatasetGuardResult(
            False,
            True,
            str(yaml_path),
            issues=("数据配置根节点必须是映射",),
        )

    dataset_root = _dataset_root(yaml_path, payload)
    issues: list[str] = []
    if settings.require_manifest:
        if not settings.manifest_filename:
            issues.append("已要求清单文件，但未配置 manifest_filename")
        elif not (dataset_root / settings.manifest_filename).is_file():
            issues.append(f"缺少数据清单：{settings.manifest_filename}")

    split_images: dict[str, list[Path]] = {}
    split_counts: dict[str, int] = {}
    for split in YOLO_SPLITS:
        images = _split_images(dataset_root, payload.get(split))
        split_images[split] = images
        split_counts[split] = len(images)
        minimum = settings.minimum_split_images.get(split, 0)
        if len(images) < minimum:
            issues.append(f"{split} 图像数 {len(images)}，低于门槛 {minimum}")

    total_images = sum(split_counts.values())
    if total_images < settings.minimum_total_images:
        issues.append(
            f"总图像数 {total_images}，低于门槛 {settings.minimum_total_images}"
        )

    class_count = _class_count(payload)
    class_image_counts = {class_id: 0 for class_id in range(class_count)}
    label_errors = 0
    for split, images in split_images.items():
        label_root = _label_root(dataset_root, payload.get(split), split)
        for image_path in images:
            try:
                relative = image_path.relative_to(
                    _single_split_root(dataset_root, payload.get(split))
                )
            except (ValueError, TypeError):
                relative = Path(image_path.name)
            label_path = label_root / relative.with_suffix(".txt")
            image_classes, current_errors = _read_image_classes(
                label_path,
                class_count,
            )
            label_errors += current_errors
            for class_id in image_classes:
                class_image_counts[class_id] += 1

    if label_errors > settings.maximum_label_errors:
        issues.append(
            f"标签错误数 {label_errors}，超过允许值 {settings.maximum_label_errors}"
        )
    for class_id, count in class_image_counts.items():
        if count < settings.minimum_images_per_class:
            issues.append(
                f"类别 {class_id} 图像数 {count}，低于门槛 "
                f"{settings.minimum_images_per_class}"
            )

    return TrainingDatasetGuardResult(
        allowed=not issues,
        applicable=True,
        dataset_config=str(yaml_path),
        total_images=total_images,
        split_counts=split_counts,
        class_image_counts=class_image_counts,
        label_errors=label_errors,
        issues=tuple(issues),
    )


def enforce_training_dataset_guard(
    data_config: str | Path,
    epochs: Any,
    config: Any,
) -> TrainingDatasetGuardResult:
    """Raise a stable application error when the configured policy rejects training."""

    result = evaluate_training_dataset(data_config, epochs, config)
    if not result.allowed:
        raise TrainingDatasetGuardError(result.summary)
    return result


def _config_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, Mapping):
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                break
            current = current[part]
        else:
            return current
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            value = getter(key, default)
        except TypeError:
            value = getter(key)
        if value is not None:
            return value
    return default


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"训练数据门禁要求非负整数，收到: {value!r}")
    if isinstance(value, Integral):
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or not text.lstrip("+").isdigit():
            raise ValueError(f"训练数据门禁要求非负整数，收到: {value!r}")
        parsed = int(text)
    else:
        raise ValueError(f"训练数据门禁要求非负整数，收到: {value!r}")
    if parsed < 0:
        raise ValueError(f"训练数据门禁要求非负整数，收到: {value!r}")
    return parsed


def _normalized_markers(values: Any) -> tuple[str, ...]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return ()
    return tuple(
        marker
        for value in values
        if (marker := str(value or "").strip().casefold())
    )


def _contains_marker(identity: str, markers: tuple[str, ...]) -> bool:
    return any(marker in identity for marker in markers)


def _manifest_dataset_identity(
    yaml_path: Path,
    manifest_filename: str,
) -> str:
    """Read stable manifest identity fields without scanning dataset files."""

    if not yaml_path.is_file() or not manifest_filename:
        return ""
    try:
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return ""
    if not isinstance(payload, Mapping):
        return ""
    dataset_root = _dataset_root(yaml_path, payload)
    manifest_path = dataset_root / manifest_filename
    if not manifest_path.is_file():
        return ""
    try:
        manifest = yaml.safe_load(
            manifest_path.read_text(encoding="utf-8")
        ) or {}
    except (OSError, yaml.YAMLError):
        return ""
    if not isinstance(manifest, Mapping):
        return ""
    identity_values = [manifest.get("dataset_name", "")]
    condition_tags = manifest.get("condition_tags", ())
    if isinstance(condition_tags, (list, tuple, set)):
        identity_values.extend(condition_tags)
    return " ".join(
        str(value or "").strip().casefold()
        for value in identity_values
        if str(value or "").strip()
    )


def _dataset_root(yaml_path: Path, payload: Mapping[str, Any]) -> Path:
    configured = str(payload.get("path", "") or "").strip()
    if not configured:
        return yaml_path.parent
    root = Path(configured).expanduser()
    if not root.is_absolute():
        root = yaml_path.parent / root
    return root.resolve()


def _split_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item or "").strip()]
    return []


def _resolve_split_path(dataset_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = dataset_root / path
    return path.resolve()


def _split_images(dataset_root: Path, value: Any) -> list[Path]:
    images: list[Path] = []
    for entry in _split_values(value):
        path = _resolve_split_path(dataset_root, entry)
        if path.is_dir():
            images.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.casefold() in IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES:
            images.append(path)
    return sorted(set(images))


def _single_split_root(dataset_root: Path, value: Any) -> Path:
    values = _split_values(value)
    if len(values) != 1:
        return dataset_root
    return _resolve_split_path(dataset_root, values[0])


def _label_root(dataset_root: Path, value: Any, split: str) -> Path:
    values = _split_values(value)
    if len(values) == 1:
        image_root = _resolve_split_path(dataset_root, values[0])
        parts = list(image_root.parts)
        lowered = [part.casefold() for part in parts]
        if "images" in lowered:
            parts[lowered.index("images")] = "labels"
            return Path(*parts)
    return dataset_root / "labels" / split


def _class_count(payload: Mapping[str, Any]) -> int:
    names = payload.get("names")
    if isinstance(names, Mapping):
        return len(names)
    if isinstance(names, (list, tuple)):
        return len(names)
    return _non_negative_int(payload.get("nc", 0))


def _read_image_classes(label_path: Path, class_count: int) -> tuple[set[int], int]:
    if not label_path.is_file():
        return set(), 1
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return set(), 1
    if not any(line.strip() for line in lines):
        return set(), 1

    classes: set[int] = set()
    errors = 0
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors += 1
            continue
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except (TypeError, ValueError):
            errors += 1
            continue
        if class_id < 0 or class_id >= class_count:
            errors += 1
            continue
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            errors += 1
            continue
        center_x, center_y, width, height = coordinates
        if (
            center_x - width / 2 < 0.0
            or center_x + width / 2 > 1.0
            or center_y - height / 2 < 0.0
            or center_y + height / 2 > 1.0
        ):
            errors += 1
            continue
        classes.add(class_id)
    return classes, errors


__all__ = [
    "TrainingDatasetGuardError",
    "TrainingDatasetGuardResult",
    "TrainingDatasetGuardSettings",
    "enforce_training_dataset_guard",
    "evaluate_training_dataset",
]
