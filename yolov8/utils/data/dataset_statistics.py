"""Dataset statistics, visualization, and durable JSON export."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from yolov8.utils.data.dataset_statistics_config import (
    DatasetStatisticsSettings,
)
from yolov8.utils.data.image_extensions import iter_image_files


try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency import path
    MATPLOTLIB_AVAILABLE = False


LOGGER = logging.getLogger(__name__)


@dataclass
class DatasetStatistics:
    """Measured statistics and validation evidence for one YOLO dataset."""

    total_images: int
    total_annotations: int
    classes: list[str]
    class_distribution: dict[str, int]
    image_sizes: list[tuple[int, int]]
    aspect_ratios: list[float]
    annotation_density: float
    average_objects_per_image: float
    small_object_ratio: float = 0.0
    labeled_images: int = 0
    unlabeled_images: int = 0
    invalid_images: int = 0
    total_label_files: int = 0
    invalid_annotations: int = 0
    missing_labels: int = 0
    orphan_labels: int = 0
    duplicate_images: int = 0
    duplicate_labels: int = 0
    validation_issues: list[dict[str, Any]] = field(default_factory=list)
    omitted_issue_count: int = 0


@dataclass(frozen=True, slots=True)
class _Annotation:
    class_id: int
    class_name: str
    area: float


@dataclass(slots=True)
class _IssueCollector:
    limit: int
    items: list[dict[str, Any]] = field(default_factory=list)
    omitted: int = 0

    def add(
        self,
        kind: str,
        path: Path,
        detail: str,
        *,
        severity: str,
        line_number: int | None = None,
    ) -> None:
        issue: dict[str, Any] = {
            "kind": kind,
            "severity": severity,
            "path": str(path),
            "detail": detail,
        }
        if line_number is not None:
            issue["line_number"] = line_number
        if len(self.items) < self.limit:
            self.items.append(issue)
        else:
            self.omitted += 1


def _sample_key(path: Path, root: Path) -> str:
    return path.relative_to(root).with_suffix("").as_posix().casefold()


def _index_paths(
    paths: list[Path],
    root: Path,
) -> tuple[dict[str, Path], list[Path]]:
    indexed: dict[str, Path] = {}
    duplicates: list[Path] = []
    for path in paths:
        key = _sample_key(path, root)
        if key in indexed:
            duplicates.append(path)
        else:
            indexed[key] = path
    return indexed, duplicates


def _decode_image(path: Path) -> np.ndarray | None:
    try:
        payload = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if payload.size == 0:
        return None
    try:
        return cv2.imdecode(payload, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


class DatasetStatisticsAnalyzer:
    """Analyze YOLO detection datasets without silently accepting bad rows."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        config: Any = None,
        settings: DatasetStatisticsSettings | None = None,
    ) -> None:
        self.logger = LOGGER if logger is None else logger
        self._config = config
        self.settings = settings or DatasetStatisticsSettings.from_config(config)
        self._lock = threading.RLock()
        self._plot_lock = threading.Lock()
        self.reset_statistics()

    @staticmethod
    def _directory(value: str | Path, name: str) -> Path:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{name} must be a non-empty path")
        path = Path(value).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"{name} does not exist: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"{name} must be a directory: {path}")
        return path.resolve()

    @staticmethod
    def _class_names(classes: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
        if classes is None:
            return ()
        if isinstance(classes, (str, bytes, bytearray)):
            raise ValueError("classes must be a sequence of unique non-empty names")
        names = tuple(str(name).strip() for name in classes)
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("classes must contain unique non-empty names")
        return names

    def analyze_dataset(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        classes: list[str] | tuple[str, ...] | None = None,
    ) -> DatasetStatistics:
        """Analyze images and valid YOLO rows using relative-path pairing."""

        with self._lock:
            self._total_analyses += 1
        try:
            stats = self._analyze_dataset(images_dir, labels_dir, classes)
        except Exception:
            with self._lock:
                self._failed_analyses += 1
            self.logger.exception("Dataset statistics analysis failed")
            raise

        with self._lock:
            self._successful_analyses += 1
            self._total_images_analyzed += stats.total_images
            self._total_annotations_analyzed += stats.total_annotations
            self._last_analysis = {
                "total_images": stats.total_images,
                "total_annotations": stats.total_annotations,
                "invalid_images": stats.invalid_images,
                "invalid_annotations": stats.invalid_annotations,
                "issue_count": len(stats.validation_issues),
                "omitted_issue_count": stats.omitted_issue_count,
            }
        return stats

    def _analyze_dataset(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        classes: list[str] | tuple[str, ...] | None,
    ) -> DatasetStatistics:
        image_root = self._directory(images_dir, "images_dir")
        label_root = self._directory(labels_dir, "labels_dir")
        configured_classes = self._class_names(classes)
        image_paths = iter_image_files(
            image_root,
            recursive=self.settings.recursive,
            config=self._config,
        )
        label_iterator = (
            label_root.rglob("*")
            if self.settings.recursive
            else label_root.iterdir()
        )
        label_paths = sorted(
            (
                path
                for path in label_iterator
                if path.is_file() and path.suffix.casefold() == ".txt"
            ),
            key=lambda path: path.as_posix().casefold(),
        )
        image_index, duplicate_images = _index_paths(image_paths, image_root)
        label_index, duplicate_labels = _index_paths(label_paths, label_root)
        issues = _IssueCollector(self.settings.max_reported_issues)

        for path in duplicate_images:
            issues.add(
                "duplicate_image",
                path,
                "Multiple images share the same relative sample key",
                severity="error",
            )
        for path in duplicate_labels:
            issues.add(
                "duplicate_label",
                path,
                "Multiple labels share the same relative sample key",
                severity="error",
            )

        image_sizes: list[tuple[int, int]] = []
        aspect_ratios: list[float] = []
        invalid_images = 0
        with ThreadPoolExecutor(max_workers=self.settings.max_workers) as executor:
            decoded_images = executor.map(_decode_image, image_paths)
            for path, image in zip(  # pragma: no branch
                image_paths,
                decoded_images,
            ):
                if image is None or image.size == 0:
                    invalid_images += 1
                    issues.add(
                        "invalid_image",
                        path,
                        "Image cannot be decoded or contains no pixels",
                        severity="error",
                    )
                    continue
                height, width = image.shape[:2]
                if height <= 0 or width <= 0:
                    invalid_images += 1
                    issues.add(
                        "invalid_image",
                        path,
                        "Decoded image has invalid dimensions",
                        severity="error",
                    )
                    continue
                image_sizes.append((int(width), int(height)))
                aspect_ratios.append(float(width / height))

        image_keys = set(image_index)
        label_keys = set(label_index)
        missing_label_keys = sorted(image_keys - label_keys)
        orphan_label_keys = sorted(label_keys - image_keys)
        for key in missing_label_keys:
            issues.add(
                "missing_label",
                image_index[key],
                "Image has no matching label file",
                severity="warning",
            )
        for key in orphan_label_keys:
            issues.add(
                "orphan_label",
                label_index[key],
                "Label has no matching image file",
                severity="warning",
            )

        annotations_by_key: dict[str, list[_Annotation]] = {}
        class_counts: Counter[str] = Counter()
        discovered_class_ids: set[int] = set()
        invalid_annotations = 0
        areas: list[float] = []
        for key in sorted(image_keys & label_keys):
            parsed, invalid_count = self._parse_label_file(
                label_index[key],
                configured_classes,
                issues,
            )
            annotations_by_key[key] = parsed
            invalid_annotations += invalid_count
            for annotation in parsed:
                class_counts[annotation.class_name] += 1
                discovered_class_ids.add(annotation.class_id)
                areas.append(annotation.area)

        valid_annotation_keys = {
            key for key, annotations in annotations_by_key.items() if annotations
        }
        labeled_images = sum(
            _sample_key(path, image_root) in valid_annotation_keys
            for path in image_paths
        )
        total_images = len(image_paths)
        total_annotations = sum(class_counts.values())
        average_objects = total_annotations / total_images if total_images else 0.0
        annotation_density = labeled_images / total_images if total_images else 0.0
        small_object_ratio = (
            sum(
                area < self.settings.small_object_area_threshold
                for area in areas
            )
            / len(areas)
            if areas
            else 0.0
        )
        reported_classes = (
            list(configured_classes)
            if configured_classes
            else [f"class_{class_id}" for class_id in sorted(discovered_class_ids)]
        )
        return DatasetStatistics(
            total_images=total_images,
            total_annotations=total_annotations,
            classes=reported_classes,
            class_distribution=dict(sorted(class_counts.items())),
            image_sizes=image_sizes,
            aspect_ratios=aspect_ratios,
            annotation_density=annotation_density,
            average_objects_per_image=average_objects,
            small_object_ratio=small_object_ratio,
            labeled_images=labeled_images,
            unlabeled_images=total_images - labeled_images,
            invalid_images=invalid_images,
            total_label_files=len(label_paths),
            invalid_annotations=invalid_annotations,
            missing_labels=len(missing_label_keys),
            orphan_labels=len(orphan_label_keys),
            duplicate_images=len(duplicate_images),
            duplicate_labels=len(duplicate_labels),
            validation_issues=issues.items,
            omitted_issue_count=issues.omitted,
        )

    def _parse_label_file(
        self,
        label_path: Path,
        classes: tuple[str, ...],
        issues: _IssueCollector,
    ) -> tuple[list[_Annotation], int]:
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            issues.add(
                "unreadable_label",
                label_path,
                f"Unable to read label file: {exc}",
                severity="error",
            )
            return [], 1

        parsed: list[_Annotation] = []
        invalid_count = 0
        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                invalid_count += 1
                issues.add(
                    "invalid_annotation",
                    label_path,
                    "YOLO detection rows must contain exactly five fields",
                    severity="error",
                    line_number=line_number,
                )
                continue
            try:
                class_id = int(parts[0])
                center_x, center_y, width, height = (
                    float(value) for value in parts[1:]
                )
            except (TypeError, ValueError, OverflowError):
                invalid_count += 1
                issues.add(
                    "invalid_annotation",
                    label_path,
                    "YOLO detection row contains non-numeric values",
                    severity="error",
                    line_number=line_number,
                )
                continue
            coordinates = (center_x, center_y, width, height)
            class_valid = class_id >= 0 and (
                not classes or class_id < len(classes)
            )
            normalized = (
                all(math.isfinite(value) for value in coordinates)
                and 0.0 <= center_x <= 1.0
                and 0.0 <= center_y <= 1.0
                and 0.0 < width <= 1.0
                and 0.0 < height <= 1.0
            )
            inside_image = (
                normalized
                and center_x - width / 2.0 >= 0.0
                and center_x + width / 2.0 <= 1.0
                and center_y - height / 2.0 >= 0.0
                and center_y + height / 2.0 <= 1.0
            )
            if not class_valid or not inside_image:
                invalid_count += 1
                issues.add(
                    "invalid_annotation",
                    label_path,
                    (
                        "class_id is outside the configured class range"
                        if not class_valid
                        else "YOLO box must have positive size and stay inside [0, 1]"
                    ),
                    severity="error",
                    line_number=line_number,
                )
                continue
            class_name = classes[class_id] if classes else f"class_{class_id}"
            parsed.append(
                _Annotation(
                    class_id=class_id,
                    class_name=class_name,
                    area=width * height,
                )
            )
        return parsed, invalid_count

    def generate_visualization(
        self,
        stats: DatasetStatistics,
        output_dir: str | Path,
    ) -> dict[str, str]:
        """Generate available charts and isolate optional plotting failures."""

        with self._lock:
            self._visualization_attempts += 1
        if not MATPLOTLIB_AVAILABLE:
            with self._lock:
                self._failed_visualizations += 1
            self.logger.warning("matplotlib is unavailable; charts were not generated")
            return {}

        charts: dict[str, str] = {}
        figures: list[Any] = []
        try:
            if not isinstance(stats, DatasetStatistics):
                raise TypeError("stats must be a DatasetStatistics instance")
            output_path = self._output_path(output_dir, "output_dir")
            output_path.mkdir(parents=True, exist_ok=True)
            with self._plot_lock:
                if stats.class_distribution:
                    figure = plt.figure(figsize=self.settings.class_chart_size)
                    figures.append(figure)
                    plt.bar(
                        list(stats.class_distribution),
                        list(stats.class_distribution.values()),
                    )
                    plt.xlabel("Class")
                    plt.ylabel("Count")
                    plt.title("Class Distribution")
                    plt.xticks(rotation=45, ha="right")
                    plt.tight_layout()
                    charts["class_distribution"] = self._save_chart(
                        output_path / "class_distribution.png",
                        figure,
                    )

                if stats.image_sizes:
                    figure = plt.figure(figsize=self.settings.image_size_chart_size)
                    figures.append(figure)
                    plt.scatter(
                        [width for width, _height in stats.image_sizes],
                        [height for _width, height in stats.image_sizes],
                        alpha=0.5,
                    )
                    plt.xlabel("Width")
                    plt.ylabel("Height")
                    plt.title("Image Size Distribution")
                    plt.grid(True)
                    charts["image_size"] = self._save_chart(
                        output_path / "image_size_distribution.png",
                        figure,
                    )

                if stats.aspect_ratios:  # pragma: no branch
                    figure = plt.figure(
                        figsize=self.settings.aspect_ratio_chart_size
                    )
                    figures.append(figure)
                    plt.hist(
                        stats.aspect_ratios,
                        bins=self.settings.aspect_ratio_bins,
                        edgecolor="black",
                    )
                    plt.xlabel("Aspect Ratio (Width/Height)")
                    plt.ylabel("Frequency")
                    plt.title("Aspect Ratio Distribution")
                    plt.grid(True)
                    charts["aspect_ratio"] = self._save_chart(
                        output_path / "aspect_ratio_distribution.png",
                        figure,
                    )
        except Exception:
            with self._lock:
                self._failed_visualizations += 1
            self.logger.exception("Dataset statistics visualization failed")
            charts = {}
        else:
            with self._lock:
                self._successful_visualizations += 1
                self._generated_charts += len(charts)
        finally:
            for figure in figures:
                plt.close(figure)
        return charts

    def _save_chart(self, path: Path, figure: Any) -> str:
        figure.savefig(
            path,
            dpi=self.settings.chart_dpi,
            bbox_inches="tight",
        )
        plt.close(figure)
        if not path.is_file() or path.stat().st_size <= 0:
            raise OSError(f"Chart was not created: {path}")
        return str(path)

    @staticmethod
    def _output_path(value: str | Path, name: str) -> Path:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{name} must be a non-empty path")
        return Path(value).expanduser().resolve()

    def export_statistics(
        self,
        stats: DatasetStatistics,
        output_path: str | Path,
    ) -> bool:
        """Atomically export complete statistics as strict JSON."""

        temporary: Path | None = None
        successful = False
        try:
            if not isinstance(stats, DatasetStatistics):
                raise TypeError("stats must be a DatasetStatistics instance")
            target = self._output_path(output_path, "output_path")
            target.parent.mkdir(parents=True, exist_ok=True)
            data = asdict(stats)
            data["image_size_stats"] = self._image_size_statistics(
                stats.image_sizes
            )
            data["aspect_ratio_stats"] = self._numeric_statistics(
                stats.aspect_ratios
            )
            payload = json.dumps(
                data,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
            temporary.write_text(payload + "\n", encoding="utf-8")
            os.replace(temporary, target)
        except Exception:
            with self._lock:
                self._failed_exports += 1
            self.logger.exception("Dataset statistics export failed")
        else:
            successful = True
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        if not successful:
            return False
        with self._lock:
            self._successful_exports += 1
        self.logger.info("Dataset statistics exported: %s", target)
        return True

    @classmethod
    def _image_size_statistics(
        cls,
        sizes: list[tuple[int, int]],
    ) -> dict[str, list[float] | None]:
        if not sizes:
            return {"min": None, "max": None, "average": None}
        widths = [width for width, _height in sizes]
        heights = [height for _width, height in sizes]
        return {
            "min": [float(min(widths)), float(min(heights))],
            "max": [float(max(widths)), float(max(heights))],
            "average": [
                cls._average(widths),
                cls._average(heights),
            ],
        }

    @classmethod
    def _numeric_statistics(
        cls,
        values: list[float],
    ) -> dict[str, float | None]:
        if not values:
            return {"min": None, "max": None, "average": None}
        return {
            "min": float(min(values)),
            "max": float(max(values)),
            "average": cls._average(values),
        }

    @staticmethod
    def _average(values: list[int] | list[float]) -> float:
        return float(sum(values) / len(values))

    def get_statistics(self) -> dict[str, Any]:
        """Return an isolated lifecycle-statistics snapshot."""

        with self._lock:
            return {
                "total_analyses": self._total_analyses,
                "successful_analyses": self._successful_analyses,
                "failed_analyses": self._failed_analyses,
                "total_images_analyzed": self._total_images_analyzed,
                "total_annotations_analyzed": self._total_annotations_analyzed,
                "visualization_attempts": self._visualization_attempts,
                "successful_visualizations": self._successful_visualizations,
                "failed_visualizations": self._failed_visualizations,
                "generated_charts": self._generated_charts,
                "successful_exports": self._successful_exports,
                "failed_exports": self._failed_exports,
                "last_analysis": (
                    dict(self._last_analysis)
                    if self._last_analysis is not None
                    else None
                ),
            }

    def reset_statistics(self) -> None:
        """Reset lifecycle counters without changing validated settings."""

        with self._lock:
            self._total_analyses = 0
            self._successful_analyses = 0
            self._failed_analyses = 0
            self._total_images_analyzed = 0
            self._total_annotations_analyzed = 0
            self._visualization_attempts = 0
            self._successful_visualizations = 0
            self._failed_visualizations = 0
            self._generated_charts = 0
            self._successful_exports = 0
            self._failed_exports = 0
            self._last_analysis: dict[str, Any] | None = None


def create_dataset_statistics_analyzer(
    logger: logging.Logger | None = None,
    *,
    config: Any = None,
) -> DatasetStatisticsAnalyzer:
    """Create a configured dataset statistics analyzer."""

    return DatasetStatisticsAnalyzer(logger=logger, config=config)


__all__ = [
    "DatasetStatistics",
    "DatasetStatisticsAnalyzer",
    "create_dataset_statistics_analyzer",
]
