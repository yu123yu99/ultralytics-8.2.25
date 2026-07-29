"""Transactional, reproducible augmentation service for YOLO datasets."""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np

from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings
from yolov8.data.dataset_augmentation_executor import DatasetAugmentationExecutor
from yolov8.data.dataset_augmentation_geometry import (
    YoloBox,
    flip_yolo_labels,
    format_yolo_boxes,
    make_yolo_mosaic,
    parse_yolo_boxes,
    rotate_yolo_image_and_labels,
)
from yolov8.data.dataset_augmentation_store import DatasetAugmentationStore
from yolov8.data.dataset_augmentation_transforms import (
    DatasetAugmentationTransformer,
)
from yolov8.data.dataset_generation_store import GenerationSourceSnapshot
from yolov8.utils.common.hashing import create_hasher, hash_text
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AugmentationSample:
    image: GenerationSourceSnapshot
    label: GenerationSourceSnapshot | None
    relative_image: Path
    relative_label: Path
    boxes: tuple[YoloBox, ...]


def _flip_yolo_labels_horizontally(labels_raw: str) -> str:
    """Compatibility wrapper for the historical horizontal label helper."""
    return flip_yolo_labels(labels_raw, "h").rstrip("\n")


class DatasetAugmenter:
    """Build a complete augmented detection dataset and install it atomically."""

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        output_images_dir: Optional[str] = None,
        output_labels_dir: Optional[str] = None,
        augmentation_config: Optional[dict[str, Any]] = None,
        logger: Optional[logging.Logger] = None,
        *,
        output_dir: Optional[str] = None,
        operations: Optional[Mapping[str, Any]] = None,
        task_type: Optional[str] = None,
        cfg: Any = None,
        store: DatasetAugmentationStore | None = None,
    ) -> None:
        self.cfg = cfg
        self.settings = DatasetAugmentationSettings.from_config(cfg)
        self.images_dir = Path(images_dir).expanduser()
        self.labels_dir = Path(labels_dir).expanduser()
        self._configure_outputs(
            output_dir,
            output_images_dir,
            output_labels_dir,
        )
        self.augmentation_config = json.loads(
            json.dumps(augmentation_config or {}, ensure_ascii=False, default=str)
        )
        self.logger = logger or logging.getLogger(__name__)
        self.transformer = DatasetAugmentationTransformer(
            self.settings,
            operations,
            self.augmentation_config if augmentation_config is not None else None,
            self.logger,
            self._read_image,
        )
        self.operations = self.transformer.operations
        self.augmentation_pipeline = self.transformer.pipeline
        self.task_type = str(
            task_type or self.settings.default_task_type
        ).strip().casefold()
        self.store = store or DatasetAugmentationStore()
        self.reset_statistics(log=False)

    def _configure_outputs(
        self,
        output_dir: Optional[str],
        output_images_dir: Optional[str],
        output_labels_dir: Optional[str],
    ) -> None:
        if output_dir and (output_images_dir or output_labels_dir):
            raise ValueError("Use either output_dir or explicit image and label outputs")
        if bool(output_images_dir) != bool(output_labels_dir):
            raise ValueError("Explicit augmentation image and label outputs must be paired")
        if output_dir:
            base = Path(output_dir).expanduser()
            self.output_images_dir = base / self.settings.images_dirname
            self.output_labels_dir = base / self.settings.labels_dirname
            self.output_dir = base
        elif output_images_dir and output_labels_dir:
            self.output_images_dir = Path(output_images_dir).expanduser()
            self.output_labels_dir = Path(output_labels_dir).expanduser()
            self.output_dir = self.output_images_dir.parent
        else:
            base = self.images_dir.parent / self.settings.output_dirname
            self.output_images_dir = base / self.settings.images_dirname
            self.output_labels_dir = base / self.settings.labels_dirname
            self.output_dir = base

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _runtime_settings(self) -> DatasetAugmentationSettings:
        settings = getattr(self, "settings", None)
        if isinstance(settings, DatasetAugmentationSettings):
            return settings
        settings = DatasetAugmentationSettings.from_config(getattr(self, "cfg", None))
        self.settings = settings
        return settings

    def _validate_roots(self) -> tuple[Path, Path, Path, Path]:
        images_root = self.images_dir.resolve(strict=True)
        labels_root = self.labels_dir.resolve(strict=True)
        if not images_root.is_dir() or not labels_root.is_dir():
            raise ValueError("Augmentation image and label inputs must be directories")
        if (
            images_root == labels_root
            or self._is_within(images_root, labels_root)
            or self._is_within(labels_root, images_root)
        ):
            raise ValueError("Augmentation image and label input directories cannot overlap")
        output_images = self.output_images_dir.resolve()
        output_labels = self.output_labels_dir.resolve()
        if output_images.parent != output_labels.parent:
            raise ValueError("Augmentation image and label outputs must share a parent")
        for output in (output_images, output_labels):
            for source in (images_root, labels_root):
                if (
                    output == source
                    or self._is_within(output, source)
                    or self._is_within(source, output)
                ):
                    raise ValueError("Augmentation inputs and outputs cannot overlap")
        return images_root, labels_root, output_images, output_labels

    @staticmethod
    def _read_snapshot_bytes(snapshot: GenerationSourceSnapshot) -> bytes:
        payload = snapshot.path.read_bytes()
        hasher = create_hasher()
        hasher.update(payload)
        if len(payload) != snapshot.size or hasher.hexdigest() != snapshot.sha256:
            raise OSError(f"Augmentation source changed before read: {snapshot.path}")
        return payload

    def _collect_samples(
        self,
        images_root: Path,
        labels_root: Path,
        settings: DatasetAugmentationSettings,
    ) -> list[_AugmentationSample]:
        images = iter_image_files(
            images_root,
            recursive=settings.recursive,
            config=getattr(self, "cfg", None),
        )
        if not images:
            raise ValueError("Augmentation input contains no configured images")
        if len(images) > settings.max_images:
            raise ValueError("Augmentation image count exceeds the configured limit")
        samples: list[_AugmentationSample] = []
        label_keys: dict[str, Path] = {}
        for image_path in images:
            image = GenerationSourceSnapshot.capture(image_path)
            if not self._is_within(image.path, images_root):
                raise ValueError(f"Augmentation image escapes its root: {image.path}")
            relative_image = image.path.relative_to(images_root)
            relative_label = relative_image.with_suffix(settings.label_extension)
            key = relative_label.as_posix().casefold()
            previous = label_keys.get(key)
            if previous is not None:
                raise ValueError(
                    "Augmentation inputs contain colliding relative stems: "
                    f"{previous} and {image.path}"
                )
            label_keys[key] = image.path
            configured_label = labels_root / relative_label
            if configured_label.exists():
                label = GenerationSourceSnapshot.capture(configured_label)
                if not self._is_within(label.path, labels_root):
                    raise ValueError(
                        f"Augmentation label escapes its root: {configured_label}"
                    )
                labels_raw = self._read_snapshot_bytes(label).decode("utf-8")
                boxes = parse_yolo_boxes(
                    labels_raw,
                    fail_on_invalid=settings.fail_on_invalid_labels,
                )
            else:
                if settings.fail_on_missing_labels:
                    raise FileNotFoundError(
                        f"Augmentation label is missing: {configured_label}"
                    )
                label = None
                boxes = ()
            samples.append(
                _AugmentationSample(image, label, relative_image, relative_label, boxes)
            )
        return samples

    def _stable_seed(self, relative: Path, augmentation_index: int) -> int:
        digest = hash_text(
            f"{self._runtime_settings().random_seed}:"
            f"{relative.as_posix().casefold()}:{augmentation_index}"
        )
        return int(digest[:16], 16)

    def _read_image(self, sample: _AugmentationSample) -> np.ndarray:
        payload = self._read_snapshot_bytes(sample.image)
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.ndim != 3 or image.size == 0:
            raise OSError(
                f"OpenCV could not read augmentation image: {sample.image.path}"
            )
        return image

    def _apply_legacy_pipeline(
        self,
        image: np.ndarray,
        boxes: tuple[YoloBox, ...],
        seed: int,
    ) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
        return self.transformer.apply_legacy(image, boxes, seed)

    def _apply_operations(
        self,
        sample: _AugmentationSample,
        samples: list[_AugmentationSample],
        seed: int,
    ) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
        return self.transformer.apply(sample, samples, seed)

    def _encode_image(self, image: np.ndarray, suffix: str) -> bytes:
        settings = self._runtime_settings()
        extension = suffix.casefold()
        params: list[int] = []
        if extension in {".jpg", ".jpeg"}:
            params = [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality]
        elif extension == ".png":
            params = [cv2.IMWRITE_PNG_COMPRESSION, settings.png_compression]
        try:
            encoded, payload = cv2.imencode(extension, image, params)
        except cv2.error as exc:
            raise OSError(
                f"OpenCV cannot encode augmentation image type {suffix}: {exc}"
            ) from exc
        if not encoded or payload is None or payload.size == 0:
            raise OSError(f"OpenCV failed to encode augmentation image type {suffix}")
        return payload.tobytes()

    def augment_dataset(
        self,
        num_augmentations_per_image: Optional[int] = None,
        copy_original: Optional[bool] = None,
        *,
        overwrite: Optional[bool] = None,
        progress: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if num_augmentations_per_image is not None and num_augmentations_per_image < 0:
            raise ValueError("num_augmentations_per_image must be non-negative")
        started_at = time.monotonic()
        settings = self._runtime_settings()
        count = (
            settings.default_augmentations_per_image
            if num_augmentations_per_image is None
            else int(num_augmentations_per_image)
        )
        keep_original = settings.copy_original if copy_original is None else bool(copy_original)
        if count > settings.max_augmentations_per_image:
            raise ValueError("num_augmentations_per_image exceeds the configured limit")
        if self.task_type not in settings.supported_task_types:
            raise ValueError(
                f"Unsupported transactional augmentation task type: {self.task_type}"
            )
        total_images = 0
        try:
            images_root, labels_root, output_images, output_labels = self._validate_roots()
            samples = self._collect_samples(images_root, labels_root, settings)
            total_images = len(samples)
            if count == 0 and not keep_original:
                return self._empty_result(
                    total_images,
                    output_images,
                    output_labels,
                    started_at,
                )
            replace_existing = settings.overwrite if overwrite is None else bool(overwrite)
            return DatasetAugmentationExecutor(
                self,
                settings,
                samples,
                images_root,
                labels_root,
                output_images,
                output_labels,
                count,
                keep_original,
                replace_existing,
                progress,
                should_cancel,
                started_at,
            ).execute()
        except Exception as exc:
            self.logger.error("Dataset augmentation failed: %s", exc)
            return self._failure(exc, total_images, started_at)

    @staticmethod
    def _empty_result(
        total_images: int,
        output_images: Path,
        output_labels: Path,
        started_at: float,
    ) -> dict[str, Any]:
        return {
            "success": True,
            "status": "empty",
            "total_images": total_images,
            "augmented_images": 0,
            "copied_images": 0,
            "failed_augmentations": 0,
            "output_images_dir": str(output_images),
            "output_labels_dir": str(output_labels),
            "output_dir": str(output_images.parent),
            "elapsed_seconds": time.monotonic() - started_at,
        }

    def _failure(
        self,
        exc: Exception,
        total_images: int,
        started_at: float,
    ) -> dict[str, Any]:
        output_images = self.output_images_dir.resolve()
        output_labels = self.output_labels_dir.resolve()
        return {
            "success": False,
            "status": "failed",
            "error": str(exc),
            "total_images": total_images,
            "augmented_images": 0,
            "copied_images": 0,
            "failed_augmentations": 0,
            "output_images_dir": str(output_images),
            "output_labels_dir": str(output_labels),
            "output_dir": str(output_images.parent),
            "elapsed_seconds": time.monotonic() - started_at,
        }

    def _augment_image(self, image_path: Path) -> Optional[np.ndarray]:
        augmented, _ = self._augment_image_and_labels(image_path)
        return augmented

    def _augment_image_and_labels(
        self, image_path: Path
    ) -> tuple[Optional[np.ndarray], str]:
        try:
            image_root = self.images_dir.resolve(strict=True)
            label_root = self.labels_dir.resolve(strict=True)
            image_snapshot = GenerationSourceSnapshot.capture(Path(image_path))
            relative = image_snapshot.path.relative_to(image_root)
            label_path = label_root / relative.with_suffix(
                self._runtime_settings().label_extension
            )
            labels_raw = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
            boxes = parse_yolo_boxes(
                labels_raw,
                fail_on_invalid=self._runtime_settings().fail_on_invalid_labels,
            )
            sample = _AugmentationSample(
                image_snapshot,
                None,
                relative,
                relative.with_suffix(self._runtime_settings().label_extension),
                boxes,
            )
            augmented, transformed = self._apply_legacy_pipeline(
                self._read_image(sample),
                boxes,
                self._stable_seed(relative, 0),
            )
            return augmented, format_yolo_boxes(transformed).rstrip("\n")
        except Exception as exc:
            self.logger.error("Failed to augment image %s: %s", image_path, exc)
            return None, ""

    def get_statistics(self) -> dict[str, Any]:
        return {
            "total_augmentations": self._total_augmentations,
            "successful_augmentations": self._successful_augmentations,
            "failed_augmentations": self._failed_augmentations,
            "success_rate": (
                self._successful_augmentations / self._total_augmentations
                if self._total_augmentations > 0
                else 0.0
            ),
            "total_images_augmented": self._total_images_augmented,
        }

    def reset_statistics(self, *, log: bool = True) -> None:
        self._total_augmentations = 0
        self._successful_augmentations = 0
        self._failed_augmentations = 0
        self._total_images_augmented = 0
        if log:
            self.logger.info("Dataset augmenter statistics were reset")

    def __enter__(self) -> "DatasetAugmenter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.logger.info("Dataset augmenter exited")
        return False


def create_dataset_augmenter(
    images_dir: str,
    labels_dir: str,
    output_images_dir: Optional[str] = None,
    output_labels_dir: Optional[str] = None,
    augmentation_config: Optional[dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
) -> DatasetAugmenter:
    return DatasetAugmenter(
        images_dir,
        labels_dir,
        output_images_dir,
        output_labels_dir,
        augmentation_config,
        logger,
    )


__all__ = [
    "DatasetAugmenter",
    "create_dataset_augmenter",
    "flip_yolo_labels",
    "make_yolo_mosaic",
    "random",
    "rotate_yolo_image_and_labels",
]
