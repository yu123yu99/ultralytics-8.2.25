"""Bounded duplicate detection and recoverable removal for image datasets."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from yolov8.data.dataset_dedup_config import DatasetDedupSettings
from yolov8.data.dataset_dedup_store import (
    DatasetDedupStore,
    DedupQuarantineArtifact,
)
from yolov8.utils.common.hashing import hash_file
from yolov8.utils.data.image_extensions import (
    get_configured_image_extensions,
    iter_image_files,
)


logger = logging.getLogger(__name__)


def _phash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        gray,
        (hash_size * 4, hash_size * 4),
        interpolation=cv2.INTER_AREA,
    )
    dct = cv2.dct(resized.astype(np.float32))
    values = dct[:hash_size, :hash_size].flatten()
    median = float(np.median(values[1:])) if len(values) > 1 else float(values[0])
    bits = values > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming_distance(h1: int, h2: int, bits: int = 64) -> int:
    del bits
    return (h1 ^ h2).bit_count()


def _cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    left = np.asarray(v1, dtype=np.float32)
    right = np.asarray(v2, dtype=np.float32)
    n1 = float(np.linalg.norm(left))
    n2 = float(np.linalg.norm(right))
    if n1 < 1e-8 or n2 < 1e-8:
        return 1.0 if np.array_equal(left, right) else 0.0
    return float(np.dot(left, right) / (n1 * n2))


def _thumbnail_feature(img_bgr: np.ndarray, size: int = 32) -> np.ndarray:
    resized = cv2.resize(
        img_bgr,
        (size, size),
        interpolation=cv2.INTER_AREA,
    )
    return resized.flatten()


@dataclass(frozen=True)
class _ImageRecord:
    path: Path
    phash: int
    feature: np.ndarray
    pixels: int
    size: int


@dataclass
class _BKNode:
    value: int
    index: int
    children: dict[int, "_BKNode"]


class _HammingBKTree:
    def __init__(self) -> None:
        self.root: _BKNode | None = None

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = _BKNode(value, index, {})
            return
        node = self.root
        while True:
            distance = _hamming_distance(value, node.value)
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _BKNode(value, index, {})
                return
            node = child

    def query(self, value: int, max_distance: int) -> list[int]:
        if self.root is None:
            return []
        matches: list[int] = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = _hamming_distance(value, node.value)
            if distance <= max_distance:
                matches.append(node.index)
            lower = distance - max_distance
            upper = distance + max_distance
            pending.extend(
                child
                for edge, child in node.children.items()
                if lower <= edge <= upper
            )
        return matches


class Deduplicator:
    """Find near-duplicate images and move selected copies to quarantine."""

    def __init__(
        self,
        images_dir: str,
        cfg: Any = None,
        *,
        store: DatasetDedupStore | None = None,
    ) -> None:
        from yolov8.utils.common.env_config import get_config_manager

        self.images_dir = Path(images_dir).expanduser()
        self.cfg = cfg if cfg is not None else get_config_manager()
        self.settings = DatasetDedupSettings.from_config(self.cfg)
        self.store = store or DatasetDedupStore()
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    @staticmethod
    def _read_image(path: Path) -> np.ndarray | None:
        path_text = str(path)
        if path_text.isascii():
            image = cv2.imread(path_text)
            if image is not None:
                return image
        try:
            payload = np.fromfile(path_text, dtype=np.uint8)
        except OSError:
            return None
        if payload.size == 0:
            return None
        return cv2.imdecode(payload, cv2.IMREAD_COLOR)

    def _emit_progress(
        self,
        callback: Callable[[int, int, str], None] | None,
        current: int,
        total: int,
        stage: str,
    ) -> None:
        if callback is None:
            return
        try:
            callback(current, total, stage)
        except Exception as exc:
            self.logger.warning("Duplicate scan progress callback failed: %s", exc)

    @staticmethod
    def _failure(message: str, **details: Any) -> dict[str, Any]:
        return {
            "success": False,
            "status": "failed",
            "error": message,
            "duplicate_groups": [],
            "total_duplicates": 0,
            "suggested_remove": [],
            **details,
        }

    def _thresholds(
        self,
        phash_threshold: Optional[int],
        cosine_threshold: Optional[float],
    ) -> tuple[int, float]:
        phash_value: Any = (
            self.settings.phash_threshold
            if phash_threshold is None
            else phash_threshold
        )
        if isinstance(phash_value, (bool, np.bool_)):
            raise ValueError("pHash threshold must be an integer")
        try:
            phash_number = float(phash_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("pHash threshold must be an integer") from exc
        if not np.isfinite(phash_number) or not phash_number.is_integer():
            raise ValueError("pHash threshold must be an integer")
        phash = int(phash_number)
        cosine_value: Any = (
            self.settings.cosine_threshold
            if cosine_threshold is None
            else cosine_threshold
        )
        if isinstance(cosine_value, (bool, np.bool_)):
            raise ValueError("Cosine threshold must be numeric")
        try:
            cosine = float(cosine_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Cosine threshold must be numeric") from exc
        if not 0 <= phash <= self.settings.hash_size * self.settings.hash_size:
            raise ValueError("pHash threshold is outside the configured hash width")
        if not np.isfinite(cosine) or not 0.0 <= cosine <= 1.0:
            raise ValueError("Cosine threshold must be between 0 and 1")
        return phash, cosine

    def find_duplicates(
        self,
        phash_threshold: Optional[int] = None,
        cosine_threshold: Optional[float] = None,
        *,
        progress: Callable[[int, int, str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        try:
            phash_limit, cosine_limit = self._thresholds(
                phash_threshold,
                cosine_threshold,
            )
            image_root = self.images_dir.resolve(strict=True)
            if not image_root.is_dir():
                raise ValueError(f"Image root is not a directory: {image_root}")
            image_paths = iter_image_files(
                image_root,
                recursive=self.settings.recursive,
                config=self.cfg,
                should_cancel=should_cancel,
            )
            if len(image_paths) > self.settings.max_images:
                raise ValueError("Image count exceeds the configured duplicate-scan limit")
            if not image_paths:
                return {
                    "success": True,
                    "status": "empty",
                    "duplicate_groups": [],
                    "total_duplicates": 0,
                    "suggested_remove": [],
                    "total_images": 0,
                    "valid_images": 0,
                    "unreadable_images": [],
                    "candidate_pairs": 0,
                    "compared_pairs": 0,
                    "elapsed_seconds": time.monotonic() - started_at,
                }

            records: list[_ImageRecord] = []
            unreadable: list[str] = []
            total = len(image_paths)
            for index, path in enumerate(image_paths, start=1):
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Duplicate scan was cancelled")
                resolved_path = path.resolve(strict=True)
                if not self._is_within(resolved_path, image_root):
                    raise ValueError(f"Image scan path escapes its root: {path}")
                image = self._read_image(resolved_path)
                if image is None:
                    unreadable.append(str(resolved_path))
                else:
                    height, width = image.shape[:2]
                    records.append(
                        _ImageRecord(
                            path=resolved_path,
                            phash=_phash(image, self.settings.hash_size),
                            feature=_thumbnail_feature(
                                image,
                                self.settings.thumbnail_size,
                            ),
                            pixels=int(height * width),
                            size=resolved_path.stat().st_size,
                        )
                    )
                if index == total or index % self.settings.progress_interval == 0:
                    self._emit_progress(progress, index, total, "decode")

            if unreadable and self.settings.fail_on_unreadable:
                return self._failure(
                    "Unreadable images were found during duplicate scanning",
                    total_images=total,
                    valid_images=len(records),
                    unreadable_images=unreadable,
                    candidate_pairs=0,
                    compared_pairs=0,
                    elapsed_seconds=time.monotonic() - started_at,
                )

            count = len(records)
            parents = list(range(count))

            def find(index: int) -> int:
                while parents[index] != index:
                    parents[index] = parents[parents[index]]
                    index = parents[index]
                return index

            def union(left: int, right: int) -> None:
                left_root = find(left)
                right_root = find(right)
                if left_root != right_root:
                    parents[right_root] = left_root

            tree = _HammingBKTree()
            candidate_pairs = 0
            compared_pairs = 0
            for index, record in enumerate(records):
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Duplicate scan was cancelled")
                candidates = sorted(tree.query(record.phash, phash_limit))
                candidate_pairs += len(candidates)
                if candidate_pairs > self.settings.max_candidate_pairs:
                    raise ValueError(
                        "Duplicate candidate count exceeds the configured limit"
                    )
                for candidate in candidates:
                    if (
                        should_cancel is not None
                        and compared_pairs % self.settings.progress_interval == 0
                        and should_cancel()
                    ):
                        raise RuntimeError("Duplicate scan was cancelled")
                    compared_pairs += 1
                    similarity = _cosine_sim(
                        records[candidate].feature,
                        record.feature,
                    )
                    if similarity >= cosine_limit:
                        union(candidate, index)
                tree.add(record.phash, index)
                current = index + 1
                if current == count or current % self.settings.progress_interval == 0:
                    self._emit_progress(progress, current, count, "compare")

            grouped: dict[int, list[_ImageRecord]] = {}
            for index, record in enumerate(records):
                grouped.setdefault(find(index), []).append(record)
            duplicate_records = [
                group for group in grouped.values() if len(group) > 1
            ]
            ordered_groups: list[list[str]] = []
            for group in duplicate_records:
                ordered = sorted(
                    group,
                    key=lambda item: (
                        -item.pixels,
                        -item.size,
                        str(item.path).casefold(),
                    ),
                )
                ordered_groups.append([str(item.path) for item in ordered])
            ordered_groups.sort(key=lambda group: group[0].casefold())
            suggested_remove = [
                path for group in ordered_groups for path in group[1:]
            ]
            status = "partial" if unreadable else "ok"
            return {
                "success": True,
                "status": status,
                "duplicate_groups": ordered_groups,
                "total_duplicates": len(suggested_remove),
                "suggested_remove": suggested_remove,
                "total_images": total,
                "valid_images": count,
                "unreadable_images": unreadable,
                "candidate_pairs": candidate_pairs,
                "compared_pairs": compared_pairs,
                "phash_threshold": phash_limit,
                "cosine_threshold": cosine_limit,
                "elapsed_seconds": time.monotonic() - started_at,
            }
        except Exception as exc:
            return self._failure(
                str(exc),
                elapsed_seconds=time.monotonic() - started_at,
            )

    def _label_candidates(
        self,
        image: Path,
        image_root: Path,
        labels_dir: Optional[str],
    ) -> list[tuple[Path, Path]]:
        relative = image.relative_to(image_root)
        if labels_dir:
            label_root = Path(labels_dir).expanduser().resolve(strict=True)
            if not label_root.is_dir():
                raise ValueError(f"Label root is not a directory: {label_root}")
            return [
                (
                    label_root / relative.with_suffix(self.settings.label_extension),
                    label_root,
                )
            ]

        candidates: list[tuple[Path, Path]] = []
        if image_root.name.casefold() == "images":
            label_root = image_root.parent / "labels"
            candidates.append(
                (
                    label_root / relative.with_suffix(self.settings.label_extension),
                    label_root,
                )
            )
        if image_root.parent.name.casefold() == "images":
            label_root = image_root.parent.parent / "labels" / image_root.name
            candidates.append(
                (
                    label_root / relative.with_suffix(self.settings.label_extension),
                    label_root,
                )
            )
        parts = list(relative.parts)
        for index, part in enumerate(parts[:-1]):
            if part.casefold() != "images":
                continue
            label_parts = parts[:index] + ["labels"] + parts[index + 1 :]
            candidate = image_root.joinpath(*label_parts).with_suffix(
                self.settings.label_extension
            )
            label_root = image_root.joinpath(*label_parts[: index + 1])
            candidates.append((candidate, label_root))
        candidates.append(
            (
                image.with_suffix(self.settings.label_extension),
                image.parent,
            )
        )
        unique: dict[str, tuple[Path, Path]] = {}
        for candidate, root in candidates:
            unique.setdefault(str(candidate).casefold(), (candidate, root))
        return list(unique.values())

    def _snapshot_removals(
        self,
        selected: list[str],
        labels_dir: Optional[str],
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[Path, list[DedupQuarantineArtifact]]:
        image_root = self.images_dir.resolve(strict=True)
        extensions = set(get_configured_image_extensions(self.cfg))
        unique_paths: dict[str, Path] = {}
        for raw_path in selected:
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Duplicate quarantine was cancelled")
            path = Path(raw_path).expanduser().resolve(strict=True)
            if not path.is_file() or not self._is_within(path, image_root):
                raise ValueError(f"Selected duplicate is outside the image root: {path}")
            if path.suffix.casefold() not in extensions:
                raise ValueError(f"Selected duplicate is not a configured image: {path}")
            unique_paths.setdefault(str(path).casefold(), path)
        if not unique_paths:
            raise ValueError("No duplicate images were selected")

        artifacts: list[DedupQuarantineArtifact] = []
        claimed_labels: dict[str, Path] = {}
        for image in sorted(unique_paths.values(), key=lambda path: str(path).casefold()):
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Duplicate quarantine was cancelled")
            image_stat = image.stat()
            label_matches: list[tuple[Path, Path]] = []
            for candidate, root in self._label_candidates(
                image,
                image_root,
                labels_dir,
            ):
                if not candidate.is_file():
                    continue
                resolved_root = root.resolve(strict=True)
                resolved_label = candidate.resolve(strict=True)
                if not self._is_within(resolved_label, resolved_root):
                    raise ValueError(f"Duplicate label escapes its root: {candidate}")
                label_matches.append((resolved_label, resolved_root))
            unique_labels = {
                str(path).casefold(): (path, root)
                for path, root in label_matches
            }
            if len(unique_labels) > 1:
                raise ValueError(f"Multiple labels match duplicate image: {image}")

            label_source: Path | None = None
            label_root: Path | None = None
            label_relative: Path | None = None
            label_size: int | None = None
            label_mtime_ns: int | None = None
            label_sha256: str | None = None
            if unique_labels:
                label_source, label_root = next(iter(unique_labels.values()))
                label_key = str(label_source).casefold()
                claimed_by = claimed_labels.get(label_key)
                if claimed_by is not None:
                    raise ValueError(
                        "Multiple selected images map to the same label: "
                        f"{claimed_by} and {image}"
                    )
                claimed_labels[label_key] = image
                label_stat = label_source.stat()
                if self._is_within(label_source, image_root):
                    label_relative = label_source.relative_to(image_root)
                else:
                    label_relative = image.relative_to(image_root).with_suffix(
                        self.settings.label_extension
                    )
                label_size = label_stat.st_size
                label_mtime_ns = label_stat.st_mtime_ns
                label_sha256 = hash_file(label_source)
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Duplicate quarantine was cancelled")
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Duplicate quarantine was cancelled")
            image_sha256 = hash_file(image)
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Duplicate quarantine was cancelled")
            artifacts.append(
                DedupQuarantineArtifact(
                    image_source=image,
                    image_relative=image.relative_to(image_root),
                    image_size=image_stat.st_size,
                    image_mtime_ns=image_stat.st_mtime_ns,
                    image_sha256=image_sha256,
                    label_source=label_source,
                    label_root=label_root,
                    label_relative=label_relative,
                    label_size=label_size,
                    label_mtime_ns=label_mtime_ns,
                    label_sha256=label_sha256,
                )
            )
        return image_root, artifacts

    def quarantine_duplicates(
        self,
        suggested_remove: list[str],
        labels_dir: Optional[str] = None,
        *,
        dry_run: bool = False,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        try:
            image_root, artifacts = self._snapshot_removals(
                suggested_remove,
                labels_dir,
                should_cancel,
            )
            removed_labels = sum(
                artifact.label_source is not None for artifact in artifacts
            )
            if dry_run:
                return {
                    "success": True,
                    "status": "dry_run",
                    "quarantined_images": len(artifacts),
                    "quarantined_labels": removed_labels,
                    "removed_images": len(artifacts),
                    "removed_labels": removed_labels,
                    "quarantine_dir": None,
                    "elapsed_seconds": time.monotonic() - started_at,
                }
            quarantine_base = image_root.parent / (
                f".{image_root.name}{self.settings.quarantine_suffix}"
            )
            if quarantine_base.is_symlink():
                raise ValueError(f"Quarantine directory cannot be a symlink: {quarantine_base}")
            manifest = {
                "schema_version": 2,
                "operation": "dataset_duplicate_quarantine",
                "image_root": str(image_root),
                "label_root": str(Path(labels_dir).resolve()) if labels_dir else None,
            }
            quarantine_dir = self.store.quarantine(
                quarantine_base,
                artifacts,
                manifest,
                manifest_filename=self.settings.quarantine_manifest_filename,
                replace_attempts=self.settings.transaction_retry_attempts,
                replace_delay_seconds=(
                    self.settings.transaction_retry_delay_seconds
                ),
                should_cancel=should_cancel,
            )
            return {
                "success": True,
                "status": "quarantined",
                "quarantined_images": len(artifacts),
                "quarantined_labels": removed_labels,
                "removed_images": len(artifacts),
                "removed_labels": removed_labels,
                "quarantine_dir": str(quarantine_dir),
                "manifest_file": str(
                    quarantine_dir / self.settings.quarantine_manifest_filename
                ),
                "elapsed_seconds": time.monotonic() - started_at,
            }
        except Exception as exc:
            return {
                "success": False,
                "status": "failed",
                "error": str(exc),
                "quarantined_images": 0,
                "quarantined_labels": 0,
                "removed_images": 0,
                "removed_labels": 0,
                "quarantine_dir": None,
                "elapsed_seconds": time.monotonic() - started_at,
            }

    def restore_quarantine(
        self,
        quarantine_dir: str | Path,
        labels_dir: Optional[str] = None,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        try:
            image_root = self.images_dir.resolve(strict=True)
            allowed_label_roots = [image_root]
            if labels_dir:
                label_root = Path(labels_dir).expanduser().resolve()
                allowed_label_roots.append(label_root)
            else:
                if image_root.name.casefold() == "images":
                    allowed_label_roots.append(image_root.parent / "labels")
                if image_root.parent.name.casefold() == "images":
                    allowed_label_roots.append(
                        image_root.parent.parent / "labels" / image_root.name
                    )
            quarantine_base = image_root.parent / (
                f".{image_root.name}{self.settings.quarantine_suffix}"
            )
            counts = self.store.restore(
                Path(quarantine_dir),
                image_root,
                quarantine_base,
                tuple(allowed_label_roots),
                manifest_filename=self.settings.quarantine_manifest_filename,
                replace_attempts=self.settings.transaction_retry_attempts,
                replace_delay_seconds=(
                    self.settings.transaction_retry_delay_seconds
                ),
                should_cancel=should_cancel,
            )
            return {
                "success": True,
                "status": "restored",
                **counts,
                "quarantine_dir": str(Path(quarantine_dir).resolve()),
                "elapsed_seconds": time.monotonic() - started_at,
            }
        except Exception as exc:
            return {
                "success": False,
                "status": "failed",
                "error": str(exc),
                "restored_images": 0,
                "restored_labels": 0,
                "quarantine_dir": str(Path(quarantine_dir).expanduser().resolve()),
                "elapsed_seconds": time.monotonic() - started_at,
            }
    def remove_duplicates(
        self,
        suggested_remove: list[str],
        labels_dir: Optional[str] = None,
        dry_run: bool = True,
    ) -> int:
        result = self.quarantine_duplicates(
            suggested_remove,
            labels_dir,
            dry_run=dry_run,
        )
        if not result.get("success"):
            raise ValueError(str(result.get("error") or "Duplicate removal failed"))
        return int(result["quarantined_images"])


__all__ = [
    "Deduplicator",
    "_cosine_sim",
    "_hamming_distance",
    "_phash",
    "_thumbnail_feature",
]
