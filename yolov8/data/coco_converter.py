"""Compatibility COCO-to-YOLO converter with transactional batch output."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from yolov8.data.conversion_artifact_store import (
    ConversionArtifactStore,
    atomic_write_text,
)
from yolov8.data.legacy_conversion_config import LegacyConversionSettings


logger = logging.getLogger(__name__)


class COCOToYOLOConverter:
    """Convert COCO bounding-box annotations to YOLO text labels."""

    def __init__(
        self,
        coco_json_path: str,
        *,
        cfg: Any = None,
        overwrite: bool | None = None,
        create_empty_labels: bool | None = None,
        store: ConversionArtifactStore | None = None,
    ) -> None:
        self.coco_path = str(coco_json_path)
        self.logger = logger
        self.settings = LegacyConversionSettings.from_config(cfg)
        self.overwrite = (
            self.settings.overwrite if overwrite is None else bool(overwrite)
        )
        self.create_empty_labels = (
            self.settings.create_empty_labels
            if create_empty_labels is None
            else bool(create_empty_labels)
        )
        self.store = store or ConversionArtifactStore(
            self.settings.filesystem_retry_policy
        )
        self._total_conversions = 0
        self._total_conversion_time = 0.0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_images_converted = 0
        self._load_failures: list[dict[str, str]] = []
        self._load_coco_data()

    def _record_failure(self, source: Any, stage: str, reason: Any) -> None:
        settings = getattr(self, "settings", None)
        limit = (
            settings.max_error_records
            if settings is not None
            else LegacyConversionSettings.from_config().max_error_records
        )
        if len(self._load_failures) < limit:
            self._load_failures.append(
                {"source": str(source), "stage": stage, "reason": str(reason)}
            )

    def _filesystem_retry_policy(self):
        settings = getattr(self, "settings", None)
        if settings is None:
            settings = LegacyConversionSettings.from_config()
        return settings.filesystem_retry_policy

    def _load_coco_data(self) -> None:
        source = Path(self.coco_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"COCO JSON file does not exist: {source}")
        if source.stat().st_size > self.settings.max_json_bytes:
            raise ValueError("COCO JSON file exceeds the configured size limit")
        try:
            self.coco_data = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to parse COCO JSON: {exc}") from exc
        if not isinstance(self.coco_data, dict):
            raise ValueError("COCO JSON root must be an object")

        self.categories: list[dict[str, Any]] = []
        self.cat_id_to_name: dict[int, str] = {}
        self.cat_id_to_idx: dict[int, int] = {}
        seen_category_ids: set[int] = set()
        name_to_index: dict[str, int] = {}
        for index, category in enumerate(
            self._coerce_list(self.coco_data.get("categories"))
        ):
            if not isinstance(category, dict):
                self._record_failure(index, "category", "record is not an object")
                continue
            try:
                category_id = self._coerce_coco_id(category.get("id"), "category id")
                name = str(category.get("name", "")).strip()
                if not name:
                    raise ValueError("category name is empty")
                if category_id in seen_category_ids:
                    raise ValueError(f"duplicate category id: {category_id}")
            except ValueError as exc:
                self._record_failure(index, "category", exc)
                self.logger.warning("Skipping invalid COCO category: %s", exc)
                continue
            class_id = name_to_index.setdefault(name, len(name_to_index))
            seen_category_ids.add(category_id)
            normalized = {"id": category_id, "name": name}
            self.categories.append(normalized)
            self.cat_id_to_name[category_id] = name
            self.cat_id_to_idx[category_id] = class_id

        self.images: dict[int, dict[str, Any]] = {}
        used_paths: set[str] = set()
        for index, image in enumerate(self._coerce_list(self.coco_data.get("images"))):
            if not isinstance(image, dict):
                self._record_failure(index, "image", "record is not an object")
                continue
            try:
                image_id = self._coerce_coco_id(image.get("id"), "image id")
                relative = self._safe_coco_relative_path(image.get("file_name"))
                if relative is None:
                    raise ValueError("image file_name is empty")
                width = self._coerce_positive_dimension(
                    image.get("width"), "image width"
                )
                height = self._coerce_positive_dimension(
                    image.get("height"), "image height"
                )
                path_key = relative.as_posix().casefold()
                if image_id in self.images:
                    raise ValueError(f"duplicate image id: {image_id}")
                if path_key in used_paths:
                    raise ValueError(f"colliding image path: {relative}")
            except ValueError as exc:
                self._record_failure(index, "image", exc)
                self.logger.warning("Skipping invalid COCO image: %s", exc)
                continue
            normalized_image = dict(image)
            normalized_image.update(
                {
                    "id": image_id,
                    "file_name": str(relative),
                    "width": width,
                    "height": height,
                }
            )
            self.images[image_id] = normalized_image
            used_paths.add(path_key)

        self.annotations: dict[int, list[dict[str, Any]]] = {}
        for index, annotation in enumerate(
            self._coerce_list(self.coco_data.get("annotations"))
        ):
            if not isinstance(annotation, dict):
                self._record_failure(index, "annotation", "record is not an object")
                continue
            try:
                image_id = self._coerce_coco_id(
                    annotation.get("image_id"), "annotation image_id"
                )
                if image_id not in self.images:
                    raise ValueError(f"unknown image_id: {image_id}")
            except ValueError as exc:
                self._record_failure(index, "annotation", exc)
                self.logger.warning("Skipping invalid COCO annotation: %s", exc)
                continue
            normalized_annotation = dict(annotation)
            normalized_annotation["image_id"] = image_id
            try:
                normalized_annotation["category_id"] = self._coerce_coco_id(
                    annotation.get("category_id"), "annotation category_id"
                )
            except ValueError:
                pass
            self.annotations.setdefault(image_id, []).append(normalized_annotation)

    @staticmethod
    def _coerce_list(value: Any) -> list[Any]:
        return value if isinstance(value, list) else []

    @staticmethod
    def _coerce_coco_id(value: Any, field_name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{field_name} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be an integer") from exc

    @staticmethod
    def _coerce_positive_dimension(value: Any, field_name: str) -> int:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be numeric") from exc
        parsed = int(number) if math.isfinite(number) else 0
        if parsed <= 0:
            raise ValueError(f"{field_name} must be positive")
        return parsed

    @staticmethod
    def _safe_coco_relative_path(file_name: Any) -> Optional[Path]:
        try:
            raw = str(file_name).strip().replace("\\", "/")
        except Exception:
            return None
        if not raw:
            return None
        candidate = Path(raw)
        if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
            return Path(candidate.name) if candidate.name else None
        return candidate

    def _coordinate_precision(self) -> int:
        settings = getattr(self, "settings", None)
        if settings is not None:
            return settings.coordinate_precision
        return LegacyConversionSettings.from_config().coordinate_precision

    def _include_crowd(self) -> bool:
        settings = getattr(self, "settings", None)
        if settings is not None:
            return bool(settings.include_crowd)
        return LegacyConversionSettings.from_config().include_crowd

    def _write_empty_labels(self) -> bool:
        if hasattr(self, "create_empty_labels"):
            return bool(self.create_empty_labels)
        return LegacyConversionSettings.from_config().create_empty_labels

    def get_classes(self) -> list[str]:
        """Return class names in the same order as generated YOLO IDs."""

        by_index: dict[int, str] = {}
        for category_id, class_id in self.cat_id_to_idx.items():
            by_index.setdefault(class_id, self.cat_id_to_name[category_id])
        return [by_index[index] for index in sorted(by_index)]

    def convert_bbox(
        self,
        bbox: list[float],
        img_width: int,
        img_height: int,
    ) -> tuple[float, float, float, float]:
        """Clip a COCO box in source coordinates and normalize it for YOLO."""

        try:
            values = list(bbox)
        except TypeError as exc:
            raise ValueError("COCO bbox must be an iterable of four values") from exc
        if len(values) != 4:
            raise ValueError("COCO bbox must contain exactly four values")
        try:
            x_min, y_min, width, height = (float(value) for value in values)
            image_width = float(img_width)
            image_height = float(img_height)
        except (TypeError, ValueError) as exc:
            raise ValueError("COCO bbox and image dimensions must be numeric") from exc
        numbers = (x_min, y_min, width, height, image_width, image_height)
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("COCO bbox and image dimensions must be finite")
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image dimensions must be positive")
        if width <= 0 or height <= 0:
            raise ValueError("COCO bbox width and height must be positive")

        x_max = x_min + width
        y_max = y_min + height
        if x_min >= image_width or y_min >= image_height or x_max <= 0 or y_max <= 0:
            raise ValueError("COCO bbox does not intersect the image")
        clipped_x_min = max(0.0, min(image_width, x_min))
        clipped_y_min = max(0.0, min(image_height, y_min))
        clipped_x_max = max(0.0, min(image_width, x_max))
        clipped_y_max = max(0.0, min(image_height, y_max))
        if clipped_x_max <= clipped_x_min or clipped_y_max <= clipped_y_min:
            raise ValueError("COCO bbox becomes empty after clipping")
        return (
            (clipped_x_min + clipped_x_max) / 2.0 / image_width,
            (clipped_y_min + clipped_y_max) / 2.0 / image_height,
            (clipped_x_max - clipped_x_min) / image_width,
            (clipped_y_max - clipped_y_min) / image_height,
        )

    def _label_content(
        self, img_id: int
    ) -> tuple[str | None, int, int, list[str]]:
        if img_id not in self.images:
            self.logger.warning("Image ID %s was not found", img_id)
            return None, 0, 0, []
        has_annotation_record = img_id in self.annotations
        if not has_annotation_record and not self._write_empty_labels():
            self.logger.warning("Image ID %s has no annotations", img_id)
            return None, 0, 0, []

        image_info = self.images[img_id]
        try:
            image_width = self._coerce_positive_dimension(
                image_info.get("width"), "image width"
            )
            image_height = self._coerce_positive_dimension(
                image_info.get("height"), "image height"
            )
        except ValueError as exc:
            self.logger.warning("Skipping invalid COCO image %s: %s", img_id, exc)
            return None, 0, 1, [str(exc)]

        lines: list[str] = []
        skipped = 0
        issues: list[str] = []
        precision = self._coordinate_precision()
        for annotation in self.annotations.get(img_id, []):
            if not isinstance(annotation, dict):
                skipped += 1
                issues.append("annotation record is not an object")
                continue
            if annotation.get("iscrowd") and not self._include_crowd():
                skipped += 1
                continue
            if "bbox" not in annotation:
                skipped += 1
                issues.append("annotation bbox is missing")
                continue
            try:
                category_id = self._coerce_coco_id(
                    annotation.get("category_id"), "annotation category_id"
                )
            except ValueError:
                category_id = annotation.get("category_id")
            class_id = self.cat_id_to_idx.get(category_id)
            if class_id is None:
                self.logger.warning("Unknown COCO category ID %s", category_id)
                skipped += 1
                issues.append(f"unknown category ID: {category_id}")
                continue
            try:
                center_x, center_y, width, height = self.convert_bbox(
                    annotation["bbox"], image_width, image_height
                )
            except ValueError as exc:
                self.logger.warning("Skipping invalid COCO bbox for %s: %s", img_id, exc)
                skipped += 1
                issues.append(str(exc))
                continue
            lines.append(
                f"{class_id} {center_x:.{precision}f} {center_y:.{precision}f} "
                f"{width:.{precision}f} {height:.{precision}f}"
            )
        return "\n".join(lines), len(lines), skipped, issues

    def convert_image(self, img_id: int, output_txt_path: str) -> bool:
        """Convert one image annotation and atomically write its label."""

        content, _, _, _ = self._label_content(img_id)
        if content is None:
            return False
        atomic_write_text(
            Path(output_txt_path),
            content,
            filesystem_retry_settings=self._filesystem_retry_policy(),
        )
        return True

    @staticmethod
    def _safe_source_image(image_root: Path, relative: Path) -> Path:
        root = image_root.expanduser().resolve(strict=True)
        source = (root / relative).resolve(strict=True)
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Image path escapes source directory: {relative}") from exc
        if not source.is_file():
            raise FileNotFoundError(f"Image source is not a file: {source}")
        return source

    def _classes_content(self) -> str:
        return "".join(f"{name}\n" for name in self.get_classes())

    def _finish_statistics(self, started_at: float, result: dict[str, Any]) -> None:
        elapsed = time.monotonic() - started_at
        self._total_conversion_time += elapsed
        converted = int(result.get("converted_files", 0) or 0)
        self._total_images_converted += converted
        if result.get("status") == "ok":
            self._successful_conversions += 1
        else:
            self._failed_conversions += 1

    def convert_all(
        self,
        output_dir: str,
        image_dir: str | None = None,
        *,
        overwrite: bool | None = None,
    ) -> dict[str, Any]:
        """Convert all records and atomically commit labels, images, and evidence."""

        started_at = time.monotonic()
        self._total_conversions += 1
        output_root = Path(output_dir).expanduser().resolve()
        failures = list(self._load_failures)
        if not self.images:
            result = {
                "success": False,
                "status": "failed",
                "error": "COCO input contains no valid image records",
                "converted_files": 0,
                "failed_count": len(failures),
                "failures": failures,
                "output_dir": str(output_root),
            }
            self._finish_statistics(started_at, result)
            return result
        if not self.get_classes():
            result = {
                "success": False,
                "status": "failed",
                "error": "COCO input contains no valid categories",
                "converted_files": 0,
                "failed_count": len(failures),
                "failures": failures,
                "output_dir": str(output_root),
            }
            self._finish_statistics(started_at, result)
            return result
        if len(self.images) > self.settings.max_source_files:
            result = {
                "success": False,
                "status": "failed",
                "error": "COCO image count exceeds the configured limit",
                "converted_files": 0,
                "failed_count": len(failures),
                "failures": failures,
                "output_dir": str(output_root),
            }
            self._finish_statistics(started_at, result)
            return result

        image_root: Path | None = None
        if image_dir:
            try:
                image_root = Path(image_dir).expanduser().resolve(strict=True)
                if not image_root.is_dir():
                    raise NotADirectoryError(f"Image source is not a directory: {image_root}")
            except (OSError, ValueError) as exc:
                result = {
                    "success": False,
                    "status": "failed",
                    "error": str(exc),
                    "converted_files": 0,
                    "failed_count": len(failures) + 1,
                    "failures": [*failures, {"source": str(image_dir), "stage": "images", "reason": str(exc)}],
                    "output_dir": str(output_root),
                }
                self._finish_statistics(started_at, result)
                return result

        text_artifacts: dict[Path, str] = {}
        copied_artifacts: dict[Path, Path] = {}
        annotations_written = 0
        annotations_skipped = 0
        empty_labels = 0
        for image_id, image_info in self.images.items():
            relative = self._safe_coco_relative_path(image_info.get("file_name"))
            if relative is None:
                failures.append(
                    {"source": str(image_id), "stage": "image", "reason": "empty file_name"}
                )
                continue
            content, written, skipped, issues = self._label_content(image_id)
            annotations_written += written
            annotations_skipped += skipped
            for issue in issues:
                if len(failures) >= self.settings.max_error_records:
                    break
                failures.append(
                    {
                        "source": str(image_id),
                        "stage": "annotation",
                        "reason": issue,
                    }
                )
            if content is None:
                continue
            label_relative = Path("labels") / relative.with_suffix(".txt")
            text_artifacts[label_relative] = content
            if not content:
                empty_labels += 1
            if image_root is not None:
                try:
                    source_image = self._safe_source_image(image_root, relative)
                    copied_artifacts[Path("images") / relative] = source_image
                except (OSError, ValueError) as exc:
                    if len(failures) < self.settings.max_error_records:
                        failures.append(
                            {
                                "source": str(relative),
                                "stage": "image_copy",
                                "reason": str(exc),
                            }
                        )

        converted_files = sum(
            1 for path in text_artifacts if path.parts and path.parts[0] == "labels"
        )
        if converted_files == 0:
            result = {
                "success": False,
                "status": "failed",
                "error": "COCO conversion produced no label files",
                "converted_files": 0,
                "failed_count": len(failures),
                "failures": failures,
                "output_dir": str(output_root),
            }
            self._finish_statistics(started_at, result)
            return result

        status = "partial" if failures else "ok"
        report = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "format": "coco",
            "status": status,
            "source": str(Path(self.coco_path).expanduser().resolve()),
            "output_dir": str(output_root),
            "total_sources": len(self.images),
            "converted_files": converted_files,
            "copied_images": len(copied_artifacts),
            "empty_labels": empty_labels,
            "annotations_written": annotations_written,
            "annotations_skipped": annotations_skipped,
            "failed_count": len(failures),
            "failures": failures,
            "classes": self.get_classes(),
        }
        text_artifacts[Path(self.settings.classes_filename)] = self._classes_content()
        text_artifacts[Path(self.settings.report_filename)] = (
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        try:
            self.store.commit(
                output_root,
                text_artifacts,
                copied_artifacts,
                overwrite=self.overwrite if overwrite is None else bool(overwrite),
            )
        except (OSError, ValueError) as exc:
            result = {
                **report,
                "success": False,
                "status": "failed",
                "error": str(exc),
            }
            self._finish_statistics(started_at, result)
            return result
        result = {**report, "success": True}
        self._finish_statistics(started_at, result)
        self.logger.info("COCO conversion completed: %s", output_root)
        return result

    @staticmethod
    def _existing_split(root: Path, value: str, field_name: str) -> str:
        normalized = str(value or "").strip()
        if not normalized:
            raise ValueError(f"Dataset YAML {field_name} path is empty")
        configured = Path(normalized).expanduser()
        resolved = configured.resolve() if configured.is_absolute() else (root / configured).resolve()
        if not resolved.exists():
            raise ValueError(
                f"Dataset YAML {field_name} path does not exist: {resolved}"
            )
        return normalized

    @staticmethod
    def _infer_dataset_splits(root: Path) -> tuple[str, str, str]:
        layouts = (
            ("images/train", "images/val", "images/test"),
            ("train/images", "val/images", "test/images"),
        )
        for train, val, test in layouts:
            if (root / train).exists() and (root / val).exists():
                return train, val, test if (root / test).exists() else ""
        raise ValueError(
            "Unable to infer dataset splits; existing train and val paths are required"
        )

    def create_data_yaml(
        self,
        output_path: str,
        data_root: str,
        *,
        train: str | None = None,
        val: str | None = None,
        test: str | None = None,
    ) -> str:
        """Create a dataset YAML only when its configured split paths exist."""

        root = Path(data_root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Dataset root is not a directory: {root}")
        if not self.get_classes():
            raise ValueError("Dataset YAML requires at least one valid class")
        if train is None and val is None:
            train, val, inferred_test = self._infer_dataset_splits(root)
            test = inferred_test if test is None else test
        elif train is None or val is None:
            raise ValueError("Both train and val must be provided together")

        train_value = self._existing_split(root, train, "train")
        val_value = self._existing_split(root, val, "val")
        payload: dict[str, Any] = {
            "path": str(root),
            "train": train_value,
            "val": val_value,
            "names": {index: name for index, name in enumerate(self.get_classes())},
        }
        if test:
            payload["test"] = self._existing_split(root, test, "test")
        destination = atomic_write_text(
            Path(output_path),
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            filesystem_retry_settings=self._filesystem_retry_policy(),
        )
        self.logger.info("Dataset YAML created: %s", destination)
        return str(destination)

    def get_statistics(self) -> dict[str, Any]:
        total = self._total_conversions
        return {
            "total_conversions": total,
            "successful_conversions": self._successful_conversions,
            "failed_conversions": self._failed_conversions,
            "success_rate": self._successful_conversions / total if total else 0.0,
            "total_images_converted": self._total_images_converted,
            "average_images_per_conversion": self._total_images_converted / total if total else 0.0,
            "total_conversion_time": self._total_conversion_time,
            "average_conversion_time": self._total_conversion_time / total if total else 0.0,
        }

    def __enter__(self) -> "COCOToYOLOConverter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.logger.info("COCO converter closed")
        return False

    def reset_statistics(self) -> None:
        self._total_conversions = 0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_images_converted = 0
        self._total_conversion_time = 0.0


def _runtime_config() -> Any:
    from yolov8.utils.common.env_config import get_config_manager

    return get_config_manager()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert COCO annotations to YOLO")
    parser.add_argument("--input", help="COCO JSON input file")
    parser.add_argument("--output", help="Conversion output directory")
    parser.add_argument("--images", help="Source image directory")
    parser.add_argument("--config", action="store_true", help="Use data_convert.coco configuration")
    parser.add_argument(
        "--copy-images",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Copy source images into the conversion output",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow replacing existing conversion artifacts",
    )
    parser.add_argument(
        "--create-data-yaml",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Create a validated YOLO dataset YAML",
    )
    parser.add_argument("--data-root", help="Dataset root used by data.yaml")
    parser.add_argument("--train", help="Train path relative to the dataset root")
    parser.add_argument("--val", help="Validation path relative to the dataset root")
    parser.add_argument("--test", help="Optional test path relative to the dataset root")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        runtime_config = _runtime_config()
        settings = LegacyConversionSettings.from_config(runtime_config)
        input_json = settings.coco_input_json if args.config else str(args.input or "").strip()
        output_dir = settings.coco_output_dir if args.config else str(args.output or "").strip()
        if not input_json or not output_dir:
            parser.print_usage()
            logger.error("Both COCO input and output paths are required")
            return 2

        if args.copy_images is None:
            copy_images = settings.coco_copy_images if args.config else bool(args.images)
        else:
            copy_images = args.copy_images
        image_dir = settings.coco_images_dir if args.config else str(args.images or "").strip()
        if copy_images and not image_dir:
            logger.error("Image copying is enabled but no image directory is configured")
            return 2

        converter = COCOToYOLOConverter(
            input_json,
            cfg=runtime_config,
            overwrite=args.overwrite,
        )
        result = converter.convert_all(
            output_dir,
            image_dir if copy_images else None,
            overwrite=args.overwrite,
        )
        if not result.get("success"):
            logger.error("COCO conversion failed: %s", result.get("error", result))
            return 1

        create_yaml = (
            settings.coco_create_data_yaml
            if args.create_data_yaml is None
            else args.create_data_yaml
        )
        if create_yaml:
            data_root = str(
                args.data_root
                or settings.coco_data_root
                or output_dir
            ).strip()
            train = args.train if args.train is not None else settings.coco_train
            val = args.val if args.val is not None else settings.coco_val
            test = args.test if args.test is not None else settings.coco_test
            converter.create_data_yaml(
                str(Path(output_dir).expanduser().resolve().parent / settings.data_yaml_filename),
                data_root,
                train=train or None,
                val=val or None,
                test=test or None,
            )
        if result.get("status") == "partial" and settings.fail_on_partial:
            logger.error("COCO conversion completed partially; see the conversion report")
            return 1
        return 0
    except (OSError, ValueError, yaml.YAMLError) as exc:
        logger.error("COCO conversion failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["COCOToYOLOConverter", "main"]
