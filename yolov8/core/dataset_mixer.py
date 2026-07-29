#!/usr/bin/env python3
"""Transactional mixing of local YOLO datasets."""

from __future__ import annotations

import errno
import logging
import math
import os
import random
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from yolov8.core.dataset_mixer_config import DatasetMixerSettings

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True)
class DatasetSource:
    """One YOLO data configuration and its sampling weight."""

    yaml_path: str
    weight: float
    split: str = "both"


@dataclass
class MixResult:
    """Result summary returned to CLI and GUI callers."""

    output_yaml: str
    output_dir: str
    total_images: int
    per_source_count: Dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    success: bool = True
    error_msg: str = ""


@dataclass(frozen=True)
class _ImageCandidate:
    image_path: Path
    label_path: Path


@dataclass(frozen=True)
class _CopyTask:
    image_source: Path
    image_destination: Path
    label_source: Path
    label_destination: Path


class DatasetMixer:
    """Mix compatible local YOLO datasets according to weighted capacities."""

    def __init__(self, config: Any = None) -> None:
        self.settings = DatasetMixerSettings.from_config(config)
        self._progress_cb: Optional[Callable[[int, int, str], None]] = None

    def on_progress(self, callback: Callable[[int, int, str], None]) -> None:
        if not callable(callback):
            raise TypeError("progress callback must be callable")
        self._progress_cb = callback

    def _emit(self, current: int, total: int, message: str) -> None:
        if self._progress_cb is None:
            return
        try:
            self._progress_cb(current, total, message)
        except Exception as exc:
            logger.warning("[DatasetMixer] progress callback failed: %s", exc)

    def mix(
        self,
        sources: List[DatasetSource],
        output_dir: str,
        total_train_count: int = 0,
        total_val_count: int = 0,
        seed: int = 42,
        copy_labels: bool = True,
    ) -> MixResult:
        """Build and atomically publish a weighted mixed dataset."""
        started_at = time.perf_counter()
        output_text = str(output_dir)
        try:
            validated_sources = self._validate_request(
                sources,
                output_text,
                total_train_count,
                total_val_count,
                seed,
            )
            parsed = [self._parse_yaml(source.yaml_path) for source in validated_sources]
            if any(info is None for info in parsed):
                invalid_index = next(index for index, info in enumerate(parsed) if info is None)
                raise ValueError(
                    f"unable to parse data configuration: "
                    f"{validated_sources[invalid_index].yaml_path}"
                )
            parsed_datasets = [info for info in parsed if info is not None]
            for source, info in zip(validated_sources, parsed_datasets, strict=True):
                info["src"] = source

            names = self._validate_class_contract(parsed_datasets)
            output_path = Path(output_text).expanduser().resolve()
            self._validate_output_path(output_path, parsed_datasets)
            output_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            return self._failure(output_text, started_at, exc)

        staging_path = Path(
            tempfile.mkdtemp(
                prefix=f".{output_path.name}.mix-",
                dir=str(output_path.parent),
            )
        )
        rng = random.Random(seed)
        per_source_count: Dict[str, int] = {}
        try:
            self._prepare_layout(staging_path)
            train_tasks = self._collect_split(
                parsed=parsed_datasets,
                split_name="train",
                desired_total=total_train_count,
                out=staging_path,
                rng=rng,
                per_source_count=per_source_count,
            )
            val_tasks = self._collect_split(
                parsed=parsed_datasets,
                split_name="val",
                desired_total=total_val_count,
                out=staging_path,
                rng=rng,
                per_source_count=per_source_count,
            )
            if not train_tasks:
                raise ValueError("no training images were selected")

            all_tasks = train_tasks + val_tasks
            self._copy_tasks(all_tasks, copy_labels, set(names))
            self._write_output_yaml(
                staging_path=staging_path,
                published_path=output_path,
                names=names,
                sources=validated_sources,
            )
            self._publish(staging_path, output_path)
        except Exception as exc:
            shutil.rmtree(staging_path, ignore_errors=True)
            return self._failure(output_text, started_at, exc)

        elapsed = time.perf_counter() - started_at
        output_yaml = output_path / "mixed_dataset.yaml"
        logger.info(
            "[DatasetMixer] completed: images=%d, elapsed=%.3fs, output=%s",
            len(all_tasks),
            elapsed,
            output_path,
        )
        return MixResult(
            output_yaml=str(output_yaml),
            output_dir=str(output_path),
            total_images=len(all_tasks),
            per_source_count=per_source_count,
            elapsed_sec=elapsed,
            success=True,
        )

    @staticmethod
    def _failure(output_dir: str, started_at: float, exc: Exception) -> MixResult:
        logger.error("[DatasetMixer] mixing failed: %s", exc)
        return MixResult(
            output_yaml="",
            output_dir=output_dir,
            total_images=0,
            elapsed_sec=time.perf_counter() - started_at,
            success=False,
            error_msg=str(exc),
        )

    @staticmethod
    def _validate_request(
        sources: List[DatasetSource],
        output_dir: str,
        total_train_count: int,
        total_val_count: int,
        seed: int,
    ) -> List[DatasetSource]:
        if not sources:
            raise ValueError("at least one dataset source is required")
        if not output_dir.strip():
            raise ValueError("output_dir is required")
        for name, value in (
            ("total_train_count", total_train_count),
            ("total_val_count", total_val_count),
            ("seed", seed),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer")
        if total_train_count < 0 or total_val_count < 0:
            raise ValueError("requested image counts must be non-negative")

        validated = []
        for index, source in enumerate(sources):
            if not isinstance(source, DatasetSource):
                raise TypeError(f"sources[{index}] must be a DatasetSource")
            if not str(source.yaml_path).strip():
                raise ValueError(f"sources[{index}].yaml_path is required")
            if (
                isinstance(source.weight, bool)
                or not isinstance(source.weight, Real)
                or not math.isfinite(float(source.weight))
                or float(source.weight) <= 0.0
            ):
                raise ValueError(f"sources[{index}].weight must be finite and positive")
            if str(source.split).strip().lower() not in {"train", "val", "both"}:
                raise ValueError(
                    f"sources[{index}].split must be 'train', 'val', or 'both'"
                )
            validated.append(source)
        return validated

    def _parse_yaml(self, yaml_path: str) -> Optional[dict]:
        """Parse and normalize one local YOLO data configuration."""
        try:
            config_path = Path(yaml_path).expanduser().resolve()
            payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("YAML root must be a mapping")

            raw_base = payload.get("path")
            if raw_base in (None, ""):
                base = config_path.parent
            else:
                candidate = Path(str(raw_base)).expanduser()
                base = candidate if candidate.is_absolute() else config_path.parent / candidate
            base = base.resolve()

            names = self._normalize_names(payload.get("names"))
            declared_nc = payload.get("nc")
            if declared_nc is not None and int(declared_nc) != len(names):
                raise ValueError(
                    f"nc={declared_nc} does not match names count {len(names)}"
                )

            payload["_config_path"] = config_path
            payload["_base"] = base
            payload["_train_entries"] = self._resolve_split_entries(
                payload.get("train"), base
            )
            payload["_val_entries"] = self._resolve_split_entries(payload.get("val"), base)
            payload["names"] = names
            return payload
        except Exception as exc:
            logger.error("[DatasetMixer] failed to parse %s: %s", yaml_path, exc)
            return None

    @staticmethod
    def _normalize_names(raw_names) -> Dict[int, str]:
        if isinstance(raw_names, list):
            names = {index: str(name) for index, name in enumerate(raw_names)}
        elif isinstance(raw_names, dict):
            names = {int(index): str(name) for index, name in raw_names.items()}
        else:
            raise ValueError("names must be a list or mapping")
        if not names or min(names) < 0:
            raise ValueError("names must define at least one non-negative class id")
        normalized = dict(sorted(names.items()))
        if list(normalized) != list(range(len(normalized))):
            raise ValueError("class ids in names must be contiguous and start at zero")
        if len(set(normalized.values())) != len(normalized):
            raise ValueError("class names must be unique")
        return normalized

    @staticmethod
    def _resolve_split_entries(raw_value, base: Path) -> List[Path]:
        if raw_value in (None, ""):
            return []
        values = raw_value if isinstance(raw_value, list) else [raw_value]
        entries = []
        for value in values:
            if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
                raise ValueError("dataset split entries must be non-empty local paths")
            text = str(value).strip()
            if "://" in text:
                raise ValueError("remote dataset split entries are not supported")
            path = Path(text).expanduser()
            entries.append((path if path.is_absolute() else base / path).resolve())
        return entries

    @staticmethod
    def _validate_class_contract(parsed: List[dict]) -> Dict[int, str]:
        expected = parsed[0]["names"]
        for info in parsed[1:]:
            if info["names"] != expected:
                raise ValueError(
                    "dataset class mappings differ; align class ids and names before mixing"
                )
        return dict(expected)

    @staticmethod
    def _validate_output_path(output_path: Path, parsed: List[dict]) -> None:
        if output_path.exists():
            if output_path.is_symlink():
                raise ValueError("output directory cannot be a symbolic link")
            if not output_path.is_dir():
                raise ValueError("output path exists and is not a directory")
            if any(output_path.iterdir()):
                raise ValueError("output directory must be empty")

        for info in parsed:
            for entry in info["_train_entries"] + info["_val_entries"]:
                protected = entry if entry.is_dir() else entry.parent
                if output_path == protected or protected in output_path.parents:
                    raise ValueError("output directory cannot be inside a source split")

    @staticmethod
    def _prepare_layout(root: Path) -> None:
        for relative in (
            Path("images/train"),
            Path("images/val"),
            Path("labels/train"),
            Path("labels/val"),
        ):
            (root / relative).mkdir(parents=True, exist_ok=True)

    def _collect_split(
        self,
        parsed: List[dict],
        split_name: str,
        desired_total: int,
        out: Path,
        rng: random.Random,
        per_source_count: Dict[str, int],
    ) -> List[_CopyTask]:
        source_candidates: List[List[_ImageCandidate]] = []
        weights: List[float] = []
        for info in parsed:
            source_split = str(info["src"].split).strip().lower()
            entries = (
                info[f"_{split_name}_entries"]
                if source_split in {"both", split_name}
                else []
            )
            candidates = self._collect_candidates(entries)
            rng.shuffle(candidates)
            source_candidates.append(candidates)
            weights.append(float(info["src"].weight))

        capacities = [len(candidates) for candidates in source_candidates]
        counts = self._allocate_counts(capacities, weights, desired_total)
        tasks: List[_CopyTask] = []
        image_output = out / "images" / split_name
        label_output = out / "labels" / split_name

        for source_index, (info, candidates, count) in enumerate(
            zip(parsed, source_candidates, counts, strict=True)
        ):
            if count <= 0:
                continue
            source_name = Path(info["src"].yaml_path).stem
            per_source_count[f"src{source_index}_{source_name}_{split_name}"] = count
            for item_index, candidate in enumerate(candidates[:count]):
                destination_stem = f"{item_index:08d}_{candidate.image_path.stem}"
                source_folder = f"src{source_index}"
                tasks.append(
                    _CopyTask(
                        image_source=candidate.image_path,
                        image_destination=(
                            image_output
                            / source_folder
                            / f"{destination_stem}{candidate.image_path.suffix.lower()}"
                        ),
                        label_source=candidate.label_path,
                        label_destination=(
                            label_output / source_folder / f"{destination_stem}.txt"
                        ),
                    )
                )
        return tasks

    def _collect_candidates(self, entries: List[Path]) -> List[_ImageCandidate]:
        candidates: List[_ImageCandidate] = []
        seen = set()
        for entry in entries:
            image_paths: List[Path]
            if entry.is_dir():
                image_paths = sorted(
                    path
                    for path in entry.rglob("*")
                    if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
                )
            elif entry.is_file() and entry.suffix.lower() == ".txt":
                image_paths = self._read_image_list(entry)
            elif entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS:
                image_paths = [entry]
            else:
                logger.warning("[DatasetMixer] split entry is unavailable: %s", entry)
                continue

            for image_path in image_paths:
                key = str(image_path.resolve()).casefold()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    _ImageCandidate(
                        image_path=image_path,
                        label_path=self._label_path_for_image(image_path),
                    )
                )
        return candidates

    @staticmethod
    def _read_image_list(list_path: Path) -> List[Path]:
        images = []
        for line in list_path.read_text(encoding="utf-8-sig").splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            path = Path(value).expanduser()
            resolved = (path if path.is_absolute() else list_path.parent / path).resolve()
            if resolved.is_file() and resolved.suffix.lower() in _IMAGE_EXTENSIONS:
                images.append(resolved)
            else:
                logger.warning("[DatasetMixer] listed image is unavailable: %s", resolved)
        return images

    @staticmethod
    def _label_path_for_image(image_path: Path) -> Path:
        parts = list(image_path.parts)
        image_indexes = [
            index for index, part in enumerate(parts) if part.casefold() == "images"
        ]
        if image_indexes:
            parts[image_indexes[-1]] = "labels"
            return Path(*parts).with_suffix(".txt")
        return image_path.with_suffix(".txt")

    @staticmethod
    def _allocate_counts(
        capacities: List[int],
        weights: List[float],
        desired_total: int,
    ) -> List[int]:
        if len(capacities) != len(weights):
            raise ValueError("capacities and weights must have equal length")
        available = [index for index, capacity in enumerate(capacities) if capacity > 0]
        counts = [0] * len(capacities)
        if not available:
            return counts

        available_weight = sum(weights[index] for index in available)
        if desired_total > 0:
            target = min(desired_total, sum(capacities))
        else:
            proportional_limit = min(
                capacities[index] * available_weight / weights[index]
                for index in available
            )
            target = max(1, min(sum(capacities), int(math.floor(proportional_limit))))

        remaining = target
        active = set(available)
        while remaining > 0 and active:
            total_weight = sum(weights[index] for index in active)
            quotas = {
                index: remaining * weights[index] / total_weight for index in active
            }
            progressed = False
            for index in sorted(active):
                allocation = min(
                    capacities[index] - counts[index],
                    int(math.floor(quotas[index])),
                )
                if allocation > 0:
                    counts[index] += allocation
                    remaining -= allocation
                    progressed = True
            active = {
                index for index in active if counts[index] < capacities[index]
            }
            if remaining <= 0 or not active:
                break
            if not progressed or all(quotas[index] < 1.0 for index in active):
                ranked = sorted(
                    active,
                    key=lambda index: (
                        quotas.get(index, 0.0) - math.floor(quotas.get(index, 0.0)),
                        weights[index],
                        -index,
                    ),
                    reverse=True,
                )
                for index in ranked[:remaining]:
                    counts[index] += 1
                    remaining -= 1
                active = {
                    index for index in active if counts[index] < capacities[index]
                }
        return counts

    def _copy_tasks(
        self,
        tasks: List[_CopyTask],
        copy_labels: bool,
        valid_class_ids: set[int],
    ) -> None:
        total = len(tasks)
        progress_step = max(1, total // 50)
        for index, task in enumerate(tasks, start=1):
            task.image_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(task.image_source, task.image_destination)
            if copy_labels and task.label_source.is_file():
                self._validate_label_file(task.label_source, valid_class_ids)
                task.label_destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(task.label_source, task.label_destination)
            if index % progress_step == 0 or index == total:
                self._emit(index, total, f"[{index}/{total}] copying dataset files")

    @staticmethod
    def _validate_label_file(path: Path, valid_class_ids: set[int]) -> None:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(),
            start=1,
        ):
            stripped = line.strip()
            if not stripped:
                continue
            fields = stripped.split()
            if len(fields) < 5:
                raise ValueError(f"invalid label row at {path}:{line_number}")
            try:
                values = [float(field) for field in fields]
            except ValueError as exc:
                raise ValueError(
                    f"non-numeric label value at {path}:{line_number}"
                ) from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"non-finite label value at {path}:{line_number}")
            if not values[0].is_integer() or int(values[0]) not in valid_class_ids:
                raise ValueError(f"unknown class id at {path}:{line_number}")

    @staticmethod
    def _write_output_yaml(
        staging_path: Path,
        published_path: Path,
        names: Dict[int, str],
        sources: List[DatasetSource],
    ) -> None:
        max_id = max(names)
        names_list = [names.get(index, f"class_{index}") for index in range(max_id + 1)]
        content = {
            "path": str(published_path),
            "train": "images/train",
            "val": "images/val",
            "nc": len(names_list),
            "names": names_list,
            "_mix_sources": " | ".join(
                f"{Path(source.yaml_path).stem} x{source.weight:.0%}"
                for source in sources
            ),
        }
        yaml_path = staging_path / "mixed_dataset.yaml"
        yaml_path.write_text(
            yaml.safe_dump(
                content,
                allow_unicode=True,
                default_flow_style=False,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _is_retryable_publish_error(exc: OSError) -> bool:
        return (
            getattr(exc, "winerror", None) in {5, 32}
            or exc.errno in {errno.EACCES, errno.EBUSY}
        )

    def _publish(self, staging_path: Path, output_path: Path) -> None:
        if output_path.exists():
            output_path.rmdir()
        attempt = 1
        while True:
            try:
                os.replace(staging_path, output_path)
                return
            except OSError as exc:
                if (
                    not self._is_retryable_publish_error(exc)
                    or attempt >= self.settings.publish_retry_attempts
                ):
                    raise
                logger.warning(
                    "[DatasetMixer] publish attempt %d/%d was blocked: %s",
                    attempt,
                    self.settings.publish_retry_attempts,
                    exc,
                )
                if self.settings.publish_retry_delay_seconds > 0:
                    time.sleep(self.settings.publish_retry_delay_seconds)
                attempt += 1


__all__ = ["DatasetMixer", "DatasetSource", "MixResult"]
