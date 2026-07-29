"""Transactional hard-example image and metadata mining."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Optional
from uuid import uuid4

import cv2
import numpy as np

from yolov8.utils.data.data_miner import DataMiner
from yolov8.utils.data.hard_example_mining_config import (
    HardExampleMiningSettings,
)


@dataclass(frozen=True, slots=True)
class ArchivedHardExample:
    sample_id: str
    image_path: Path
    metadata_path: Path
    detection_count: int


class HardExampleMiner:
    """Archive one atomic image/metadata pair per frame containing hard detections."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        *,
        config: Any = None,
        project_root: str | Path | None = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.settings = HardExampleMiningSettings.from_config(config)
        configured_root = (
            Path(project_root).expanduser()
            if project_root is not None
            else Path(self.settings.project_root).expanduser()
        )
        self.project_root = configured_root.resolve()
        configured_archive = (
            Path(root_dir).expanduser()
            if root_dir is not None
            else Path(self.settings.root_dir)
        )
        candidate_archive = (
            configured_archive
            if configured_archive.is_absolute()
            else self.project_root / configured_archive
        )
        if candidate_archive.is_symlink():
            raise ValueError("Hard-example root cannot be a symbolic link")
        self.root_dir = candidate_archive.resolve()
        self._ensure_within_project(self.root_dir)
        self.img_dir = self.root_dir / "images"
        self.meta_dir = self.root_dir / "metadata"
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.mining_range = (
            self.settings.confidence_min,
            self.settings.confidence_max,
        )
        self.max_samples_per_run = self.settings.max_samples_per_run
        self.max_storage_gb = self.settings.max_storage_mb / 1024.0
        self._lock = RLock()
        self._is_fused = False
        self._fuse_reason: Optional[str] = None
        self._frames_processed = 0
        self._detections_rejected = 0
        self._samples_archived = 0
        self._quota_blocks = 0
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for directory in (self.root_dir, self.img_dir, self.meta_dir):
            if directory.is_symlink():
                raise ValueError(
                    f"Hard-example directory cannot be a symbolic link: {directory}"
                )
            self._ensure_within_project(directory)
            if directory.exists() and not directory.is_dir():
                raise NotADirectoryError(
                    f"Hard-example path is not a directory: {directory}"
                )
            directory.mkdir(parents=True, exist_ok=True)

    def process_frame(
        self,
        frame: np.ndarray,
        detections: Sequence[Mapping[str, Any]],
    ) -> Optional[ArchivedHardExample]:
        """Validate a frame and archive all hard detections as one sample."""

        if isinstance(detections, (str, bytes)) or not isinstance(
            detections,
            Sequence,
        ):
            raise TypeError("detections must be a sequence")
        with self._lock:
            self._frames_processed += 1
            selected = self._select_hard_detections(detections)
            if not selected:
                return None
            if self._samples_archived >= self.max_samples_per_run:
                self._quota_blocks += 1
                self._trip_fuse("maximum samples per run reached")
                return None
            if not self._check_storage_quota():
                self._quota_blocks += 1
                return None
            normalized = DataMiner._normalize_frame(frame)
            archived = self._archive_sample(normalized, selected)
            self._samples_archived += 1
            return archived

    def _select_hard_detections(
        self,
        detections: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for index, detection in enumerate(detections):
            if not isinstance(detection, Mapping):
                self._reject_detection(index, "record must be a mapping")
                continue
            confidence, confidence_error = self._extract_confidence(detection)
            if confidence_error is not None:
                self._reject_detection(index, confidence_error)
                continue
            if confidence is None or not 0.0 <= confidence <= 1.0:
                self._reject_detection(index, "confidence must be finite in [0, 1]")
                continue
            if not self.mining_range[0] <= confidence <= self.mining_range[1]:
                continue
            class_value = detection.get("class_id", detection.get("cls"))
            class_number = self._finite_number(class_value)
            if (
                class_number is None
                or not class_number.is_integer()
                or class_number < 0
            ):
                self._reject_detection(index, "class id must be a non-negative integer")
                continue
            box_value = detection.get("box", detection.get("bbox"))
            try:
                box = np.asarray(box_value, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError) as exc:
                self._reject_detection(index, f"box must be numeric: {exc}")
                continue
            if box.size != 4 or not np.isfinite(box).all():
                self._reject_detection(index, "box must contain four finite values")
                continue
            selected.append(
                {
                    "class_id": int(class_number),
                    "confidence": confidence,
                    "box": [float(value) for value in box],
                }
            )
        return selected

    @classmethod
    def _extract_confidence(
        cls,
        detection: Mapping[str, Any],
    ) -> tuple[Optional[float], Optional[str]]:
        values = [
            cls._finite_number(detection[key])
            for key in ("conf", "confidence")
            if key in detection
        ]
        if not values or any(value is None for value in values):
            return None, None
        if len(values) == 2 and values[0] != values[1]:
            return None, "conf and confidence fields conflict"
        return values[0], None

    def _check_storage_quota(self) -> bool:
        """Fail closed when directory capacity or free-disk limits are exceeded."""

        try:
            usage = shutil.disk_usage(self.root_dir)
            if usage.total <= 0:
                raise OSError("disk usage reported a non-positive total")
            free_ratio = usage.free / usage.total
            if free_ratio < self.settings.min_free_disk_ratio:
                self._trip_fuse(
                    f"free disk ratio {free_ratio:.4f} is below configured minimum"
                )
                return False
            archived_bytes = self._directory_size()
            storage_limit = int(self.settings.max_storage_mb * 1024 * 1024)
            if archived_bytes >= storage_limit:
                self._trip_fuse("hard-example storage quota reached")
                return False
        except (OSError, ValueError) as exc:
            self._trip_fuse(f"storage quota check failed: {exc}")
            return False
        self._is_fused = False
        self._fuse_reason = None
        return True

    def _directory_size(self) -> int:
        total = 0
        for path in self.root_dir.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            path.resolve().relative_to(self.root_dir)
            total += path.stat().st_size
        return total

    def _archive_sample(
        self,
        frame: np.ndarray,
        detections: Sequence[Mapping[str, Any]],
    ) -> ArchivedHardExample:
        extension = self.settings.image_extension
        parameters = (
            [cv2.IMWRITE_JPEG_QUALITY, self.settings.jpeg_quality]
            if extension in {".jpg", ".jpeg"}
            else []
        )
        try:
            encoded, image_buffer = cv2.imencode(extension, frame, parameters)
        except cv2.error as exc:
            raise OSError("Unable to encode hard-example frame") from exc
        if not encoded or image_buffer is None or image_buffer.size == 0:
            raise OSError("Unable to encode hard-example frame")
        sample_id = f"hem_{uuid4().hex}"
        image_path = self.img_dir / f"{sample_id}{extension}"
        metadata_path = self.meta_dir / f"{sample_id}.json"
        metadata = {
            "schema_version": 1,
            "sample_id": sample_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "image": image_path.relative_to(self.root_dir).as_posix(),
            "detections": list(detections),
        }
        metadata_bytes = (
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")
        self._write_pair_atomically(
            image_path,
            image_buffer.tobytes(),
            metadata_path,
            metadata_bytes,
        )
        self.logger.info(
            "Archived hard example %s with %d detections",
            sample_id,
            len(detections),
        )
        return ArchivedHardExample(
            sample_id=sample_id,
            image_path=image_path,
            metadata_path=metadata_path,
            detection_count=len(detections),
        )

    def _write_pair_atomically(
        self,
        image_path: Path,
        image_bytes: bytes,
        metadata_path: Path,
        metadata_bytes: bytes,
    ) -> None:
        self._ensure_dirs()
        image_temp = image_path.with_name(f".{image_path.name}.{uuid4().hex}.tmp")
        metadata_temp = metadata_path.with_name(
            f".{metadata_path.name}.{uuid4().hex}.tmp"
        )
        created: list[Path] = []
        try:
            self._write_staged_file(image_temp, image_bytes)
            self._write_staged_file(metadata_temp, metadata_bytes)
            os.replace(image_temp, image_path)
            created.append(image_path)
            os.replace(metadata_temp, metadata_path)
            created.append(metadata_path)
            if (
                not image_path.is_file()
                or image_path.stat().st_size == 0
                or not metadata_path.is_file()
                or metadata_path.stat().st_size == 0
            ):
                raise OSError("Hard-example pair failed post-write verification")
        except Exception as exc:
            rollback_errors: list[str] = []
            for path in reversed(created):
                try:
                    path.unlink()
                except OSError as rollback_exc:
                    rollback_errors.append(f"{path}: {rollback_exc}")
            if rollback_errors:
                raise RuntimeError(
                    "Hard-example archive failed and rollback was incomplete: "
                    + "; ".join(rollback_errors)
                ) from exc
            raise
        finally:
            for temporary in (image_temp, metadata_temp):
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    self.logger.warning(
                        "Unable to remove hard-example staging file %s: %s",
                        temporary,
                        cleanup_exc,
                    )

    @staticmethod
    def _write_staged_file(path: Path, payload: bytes) -> None:
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

    def reset_run(self) -> None:
        """Reset per-run limits while preserving lifetime statistics."""

        with self._lock:
            self._samples_archived = 0
            self._is_fused = False
            self._fuse_reason = None

    def get_statistics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "frames_processed": self._frames_processed,
                "detections_rejected": self._detections_rejected,
                "samples_archived": self._samples_archived,
                "quota_blocks": self._quota_blocks,
                "is_fused": self._is_fused,
                "fuse_reason": self._fuse_reason,
            }

    def _trip_fuse(self, reason: str) -> None:
        if not self._is_fused or self._fuse_reason != reason:
            self.logger.warning("Hard-example mining paused: %s", reason)
        self._is_fused = True
        self._fuse_reason = reason

    def _reject_detection(self, index: int, reason: str) -> None:
        self._detections_rejected += 1
        self.logger.warning("Skipping hard-example detection %d: %s", index, reason)

    def _ensure_within_project(self, path: Path) -> None:
        try:
            path.resolve().relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(
                f"Hard-example path must stay within the project boundary: {path}"
            ) from exc

    @staticmethod
    def _finite_number(value: Any) -> Optional[float]:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None


_default_miner: Optional[HardExampleMiner] = None
_default_miner_lock = Lock()
hem_miner: HardExampleMiner


def get_hard_example_miner() -> HardExampleMiner:
    """Return the process-wide miner without creating it during module import."""

    global _default_miner
    with _default_miner_lock:
        if _default_miner is None:
            _default_miner = HardExampleMiner()
        return _default_miner


def __getattr__(name: str) -> Any:
    if name == "hem_miner":
        return get_hard_example_miner()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), "hem_miner"])


__all__ = [
    "ArchivedHardExample",
    "HardExampleMiner",
    "get_hard_example_miner",
    "hem_miner",
]
