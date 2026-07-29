"""Transaction execution for a planned dataset augmentation run."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings
from yolov8.data.dataset_augmentation_geometry import format_yolo_boxes
from yolov8.utils.common.hashing import hash_text


class DatasetAugmentationExecutor:
    """Generate, validate, and install one augmentation plan."""

    def __init__(
        self,
        service: Any,
        settings: DatasetAugmentationSettings,
        samples: list[Any],
        images_root: Path,
        labels_root: Path,
        output_images: Path,
        output_labels: Path,
        count: int,
        keep_original: bool,
        overwrite: bool,
        progress: Callable[[int, int], None] | None,
        should_cancel: Callable[[], bool] | None,
        started_at: float,
    ) -> None:
        self.service = service
        self.settings = settings
        self.samples = samples
        self.images_root = images_root
        self.labels_root = labels_root
        self.output_images = output_images
        self.output_labels = output_labels
        self.count = count
        self.keep_original = keep_original
        self.overwrite = overwrite
        self.progress = progress
        self.should_cancel = should_cancel
        self.started_at = started_at

    def execute(self) -> dict[str, Any]:
        payload = self._fingerprint_payload()
        fingerprint = hash_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        )
        reused = self._reuse_existing(fingerprint)
        if reused is not None:
            return reused
        return self._generate(payload, fingerprint)

    def _fingerprint_payload(self) -> dict[str, Any]:
        settings_payload = asdict(self.settings)
        settings_payload["blur_kernels"] = list(self.settings.blur_kernels)
        settings_payload["supported_task_types"] = list(
            self.settings.supported_task_types
        )
        sources = []
        for sample in self.samples:
            sources.append(sample.image.record())
            if sample.label is not None:
                sources.append(sample.label.record())
        return {
            "schema_version": 1,
            "operation": "dataset_augmentation",
            "images_root": str(self.images_root),
            "labels_root": str(self.labels_root),
            "task_type": self.service.task_type,
            "augmentations_per_image": self.count,
            "copy_original": self.keep_original,
            "operations": self.service.operations,
            "legacy_config": self.service.augmentation_config,
            "settings": settings_payload,
            "sources": sources,
        }

    def _reuse_existing(self, fingerprint: str) -> dict[str, Any] | None:
        if not (self.output_images.exists() or self.output_labels.exists()):
            return None
        valid, reason, report = self.service.store.validate_existing(
            self.output_images,
            self.output_labels,
            self.settings.manifest_filename,
            self.settings.report_filename,
            fingerprint,
        )
        if valid and self.settings.reuse_if_unchanged:
            return {
                **(report or {}),
                "success": True,
                "status": "unchanged",
                "manifest_file": str(
                    self.output_labels / self.settings.manifest_filename
                ),
                "report_file": str(
                    self.output_labels / self.settings.report_filename
                ),
            }
        if not self.overwrite and (
            self._has_files(self.output_images) or self._has_files(self.output_labels)
        ):
            raise FileExistsError(reason)
        return None

    @staticmethod
    def _has_files(path: Path) -> bool:
        return path.is_dir() and any(path.iterdir())

    def _generate(
        self,
        payload: dict[str, Any],
        fingerprint: str,
    ) -> dict[str, Any]:
        generated = copied = failed = completed_work = 0
        total_augmentations = len(self.samples) * self.count
        total_work = total_augmentations + (
            len(self.samples) if self.keep_original else 0
        )
        with self.service.store.transaction(
            self.output_images,
            self.output_labels,
            manifest_filename=self.settings.manifest_filename,
            report_filename=self.settings.report_filename,
            overwrite=self.overwrite,
            replace_attempts=self.settings.transaction_retry_attempts,
            replace_delay_seconds=self.settings.transaction_retry_delay_seconds,
        ) as transaction:
            for sample in self.samples:
                transaction.add_source(sample.image)
                if sample.label is not None:
                    transaction.add_source(sample.label)
                if self.keep_original:
                    self._check_cancel()
                    transaction.copy_file("images", sample.relative_image, sample.image)
                    if sample.label is not None:
                        transaction.copy_file(
                            "labels", sample.relative_label, sample.label
                        )
                    elif self.settings.write_empty_labels:
                        transaction.write_text("labels", sample.relative_label, "")
                    copied += 1
                    completed_work += 1
                    self._notify_progress(completed_work, total_work)
            for sample in self.samples:
                for augmentation_index in range(self.count):
                    self._check_cancel()
                    try:
                        image, boxes = self.service._apply_operations(
                            sample,
                            self.samples,
                            self.service._stable_seed(
                                sample.relative_image, augmentation_index
                            ),
                        )
                    except OSError:
                        if self.settings.fail_on_unreadable:
                            raise
                        failed += 1
                        completed_work += 1
                        self._notify_progress(completed_work, total_work)
                        continue
                    stem = f"{sample.relative_image.stem}_aug{augmentation_index}"
                    relative_image = sample.relative_image.with_name(
                        stem + sample.relative_image.suffix
                    )
                    relative_label = sample.relative_label.with_name(
                        stem + self.settings.label_extension
                    )
                    transaction.write_bytes(
                        "images",
                        relative_image,
                        self.service._encode_image(
                            image, sample.relative_image.suffix
                        ),
                    )
                    if sample.label is not None or self.settings.write_empty_labels:
                        transaction.write_text(
                            "labels", relative_label, format_yolo_boxes(boxes)
                        )
                    generated += 1
                    completed_work += 1
                    self._notify_progress(completed_work, total_work)
                    if (
                        completed_work == total_work
                        or completed_work % self.settings.progress_interval == 0
                    ):
                        self.service.logger.info(
                            "Dataset augmentation progress: %s/%s",
                            completed_work,
                            total_work,
                        )
            manifest, report = self._metadata(
                payload,
                fingerprint,
                generated,
                copied,
                failed,
            )
            transaction.commit(
                manifest,
                report,
                should_cancel=self.should_cancel,
            )
        self.service._total_augmentations += total_augmentations
        self.service._successful_augmentations += generated
        self.service._failed_augmentations += failed
        self.service._total_images_augmented += len(self.samples)
        return {
            **report,
            "success": True,
            "status": "ok",
            "manifest_file": str(
                self.output_labels / self.settings.manifest_filename
            ),
            "report_file": str(self.output_labels / self.settings.report_filename),
            "elapsed_seconds": time.monotonic() - self.started_at,
        }

    def _check_cancel(self) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise RuntimeError("Dataset augmentation was cancelled")

    def _notify_progress(self, current: int, total: int) -> None:
        if self.progress is not None:
            self.progress(current, total)

    def _metadata(
        self,
        payload: dict[str, Any],
        fingerprint: str,
        generated: int,
        copied: int,
        failed: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        created_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            **payload,
            "created_at": created_at,
            "fingerprint": fingerprint,
        }
        report = {
            "schema_version": 1,
            "operation": "dataset_augmentation",
            "status": "ok",
            "created_at": created_at,
            "fingerprint": fingerprint,
            "total_images": len(self.samples),
            "augmented_images": generated,
            "copied_images": copied,
            "failed_augmentations": failed,
            "output_images_dir": str(self.output_images),
            "output_labels_dir": str(self.output_labels),
            "output_dir": str(self.output_images.parent),
        }
        return manifest, report


__all__ = ["DatasetAugmentationExecutor"]
