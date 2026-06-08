"""Industrial defect dataset manifest helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ManifestBatch:
    batch_id: str = ""
    capture_date: str = ""
    camera_model: str = ""
    resolution: str = ""
    light_type: str = ""
    light_angle: str = ""
    sample_type: str = ""
    defect_classes: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    image_dir: str = ""
    label_dir: str = ""
    notes: str = ""


@dataclass(slots=True)
class ManifestSample:
    image: str
    conditions: list[str] = field(default_factory=list)
    batch_id: str = ""
    sample_type: str = ""
    notes: str = ""


@dataclass(slots=True)
class IndustrialManifest:
    dataset_name: str
    classes: list[str]
    condition_tags: list[str]
    batches: list[ManifestBatch] = field(default_factory=list)
    samples: list[ManifestSample] = field(default_factory=list)
    dataset_version: str = ""
    random_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "random_seed": self.random_seed,
            "classes": list(self.classes),
            "condition_tags": list(self.condition_tags),
            "batches": [asdict(batch) for batch in self.batches],
            "samples": [asdict(sample) for sample in self.samples],
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return target

    def validate(self) -> list[str]:
        issues: list[str] = []
        valid_classes = set(self.classes)
        valid_conditions = set(self.condition_tags)
        if not self.dataset_name.strip():
            issues.append("dataset_name is required")
        if not self.classes:
            issues.append("classes must not be empty")
        for index, batch in enumerate(self.batches, start=1):
            prefix = f"batches[{index}]"
            if not batch.batch_id.strip():
                issues.append(f"{prefix}.batch_id is required")
            for class_name in batch.defect_classes:
                if class_name not in valid_classes:
                    issues.append(f"{prefix}.defect_classes contains unknown class: {class_name}")
            for condition in batch.conditions:
                if condition not in valid_conditions:
                    issues.append(f"{prefix}.conditions contains unknown condition: {condition}")
        for index, sample in enumerate(self.samples, start=1):
            prefix = f"samples[{index}]"
            if not sample.image.strip():
                issues.append(f"{prefix}.image is required")
            for condition in sample.conditions:
                if condition not in valid_conditions:
                    issues.append(f"{prefix}.conditions contains unknown condition: {condition}")
        return issues

    def conditions_for_stem(self) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for sample in self.samples:
            stem = Path(sample.image).stem
            if stem:
                mapping[stem] = list(sample.conditions)
        return mapping


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [str(value[key]) for key in sorted(value)]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _batch_from_dict(payload: dict[str, Any]) -> ManifestBatch:
    return ManifestBatch(
        batch_id=str(payload.get("batch_id", "") or ""),
        capture_date=str(payload.get("capture_date", "") or ""),
        camera_model=str(payload.get("camera_model", "") or ""),
        resolution=str(payload.get("resolution", "") or ""),
        light_type=str(payload.get("light_type", "") or ""),
        light_angle=str(payload.get("light_angle", "") or ""),
        sample_type=str(payload.get("sample_type", "") or ""),
        defect_classes=_as_str_list(payload.get("defect_classes")),
        conditions=_as_str_list(payload.get("conditions")),
        image_dir=str(payload.get("image_dir", "") or ""),
        label_dir=str(payload.get("label_dir", "") or ""),
        notes=str(payload.get("notes", "") or ""),
    )


def _sample_from_dict(payload: dict[str, Any]) -> ManifestSample:
    return ManifestSample(
        image=str(payload.get("image", "") or ""),
        conditions=_as_str_list(payload.get("conditions")),
        batch_id=str(payload.get("batch_id", "") or ""),
        sample_type=str(payload.get("sample_type", "") or ""),
        notes=str(payload.get("notes", "") or ""),
    )


def load_manifest(path: str | Path) -> IndustrialManifest:
    source = Path(path)
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        payload = {}
    return IndustrialManifest(
        dataset_name=str(payload.get("dataset_name", "") or ""),
        dataset_version=str(payload.get("dataset_version", "") or ""),
        random_seed=payload.get("random_seed"),
        classes=_as_str_list(payload.get("classes")),
        condition_tags=_as_str_list(payload.get("condition_tags")),
        batches=[
            _batch_from_dict(item)
            for item in payload.get("batches", []) or []
            if isinstance(item, dict)
        ],
        samples=[
            _sample_from_dict(item)
            for item in payload.get("samples", []) or []
            if isinstance(item, dict)
        ],
    )


def create_manifest_template(
    path: str | Path,
    *,
    dataset_name: str,
    classes: list[str],
    condition_tags: list[str],
    random_seed: int | None = None,
) -> IndustrialManifest:
    manifest = IndustrialManifest(
        dataset_name=dataset_name,
        dataset_version="",
        random_seed=random_seed,
        classes=list(classes),
        condition_tags=list(condition_tags),
        batches=[
            ManifestBatch(
                batch_id="batch_001",
                defect_classes=list(classes),
                conditions=[condition_tags[0]] if condition_tags else [],
                image_dir="images/train",
                label_dir="labels/train",
            )
        ],
        samples=[],
    )
    manifest.save(path)
    return manifest


__all__ = [
    "IndustrialManifest",
    "ManifestBatch",
    "ManifestSample",
    "create_manifest_template",
    "load_manifest",
]
