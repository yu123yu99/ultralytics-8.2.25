"""Compatibility Pascal VOC-to-YOLO converter with transactional batches."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml
from defusedxml import ElementTree as ET

from yolov8.data.conversion_artifact_store import (
    ConversionArtifactStore,
    atomic_write_text,
)
from yolov8.data.legacy_conversion_config import LegacyConversionSettings


logger = logging.getLogger(__name__)


def _normalize_class_names(classes: Any) -> list[str]:
    if not isinstance(classes, (list, tuple)):
        raise ValueError("classes must be a non-empty list")
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_name in classes:
        name = str(raw_name).strip()
        if name and name not in seen:
            normalized.append(name)
            seen.add(name)
    if not normalized:
        raise ValueError("classes must contain at least one valid class name")
    return normalized


class VOCToYOLOConverter:
    """Convert Pascal VOC XML bounding boxes to YOLO text labels."""

    def __init__(
        self,
        classes: list[str],
        *,
        cfg: Any = None,
        overwrite: bool | None = None,
        store: ConversionArtifactStore | None = None,
    ) -> None:
        self.classes = _normalize_class_names(classes)
        self.class_to_id = {name: index for index, name in enumerate(self.classes)}
        self.logger = logger
        self.settings = LegacyConversionSettings.from_config(cfg)
        self.overwrite = (
            self.settings.overwrite if overwrite is None else bool(overwrite)
        )
        self.store = store or ConversionArtifactStore(
            self.settings.filesystem_retry_policy
        )
        self._total_conversions = 0
        self._total_conversion_time = 0.0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_files_converted = 0

    def _filesystem_retry_policy(self):
        settings = getattr(self, "settings", None)
        if settings is None:
            settings = LegacyConversionSettings.from_config()
        return settings.filesystem_retry_policy

    def _parse_xml_detailed(
        self, xml_path: str
    ) -> tuple[
        tuple[int, int],
        list[tuple[int, float, float, float, float]],
        int,
        list[str],
    ]:
        root = ET.parse(xml_path).getroot()
        size = root.find("size")
        width_node = size.find("width") if size is not None else None
        height_node = size.find("height") if size is not None else None
        if width_node is None or height_node is None:
            raise ValueError(f"VOC XML missing image size: {xml_path}")
        try:
            image_width = int(float(width_node.text))
            image_height = int(float(height_node.text))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"VOC XML has invalid image size: {xml_path}") from exc
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"VOC XML image size must be positive: {xml_path}")

        annotations: list[tuple[int, float, float, float, float]] = []
        skipped = 0
        issues: list[str] = []
        for object_node in root.findall("object"):
            name_node = object_node.find("name")
            class_name = (
                name_node.text.strip()
                if name_node is not None and name_node.text
                else ""
            )
            if not class_name:
                skipped += 1
                issues.append("object class name is missing")
                self.logger.warning("Skipping VOC object with no class name: %s", xml_path)
                continue
            class_id = self.class_to_id.get(class_name)
            if class_id is None:
                skipped += 1
                issues.append(f"unknown class: {class_name}")
                self.logger.warning("Unknown VOC class %r in %s", class_name, xml_path)
                continue
            box_node = object_node.find("bndbox")
            if box_node is None:
                skipped += 1
                issues.append("object bndbox is missing")
                self.logger.warning("Skipping VOC object with no bndbox: %s", xml_path)
                continue
            try:
                values = [
                    float(box_node.find(name).text)  # type: ignore[union-attr]
                    for name in ("xmin", "ymin", "xmax", "ymax")
                ]
            except (AttributeError, TypeError, ValueError) as exc:
                skipped += 1
                issues.append(f"invalid bndbox: {exc}")
                self.logger.warning("Skipping invalid VOC bndbox in %s: %s", xml_path, exc)
                continue
            if not all(math.isfinite(value) for value in values):
                skipped += 1
                issues.append("bndbox contains non-finite values")
                self.logger.warning("Skipping non-finite VOC bndbox in %s", xml_path)
                continue
            x_min, x_max = sorted((values[0], values[2]))
            y_min, y_max = sorted((values[1], values[3]))
            x_min = max(0.0, min(float(image_width), x_min))
            x_max = max(0.0, min(float(image_width), x_max))
            y_min = max(0.0, min(float(image_height), y_min))
            y_max = max(0.0, min(float(image_height), y_max))
            if x_max <= x_min or y_max <= y_min:
                skipped += 1
                issues.append("bndbox is empty after clipping")
                self.logger.warning("Skipping empty VOC bndbox in %s", xml_path)
                continue
            annotations.append(
                (
                    class_id,
                    (x_min + x_max) / 2.0 / image_width,
                    (y_min + y_max) / 2.0 / image_height,
                    (x_max - x_min) / image_width,
                    (y_max - y_min) / image_height,
                )
            )
        return (image_width, image_height), annotations, skipped, issues

    def parse_xml(
        self, xml_path: str
    ) -> tuple[tuple[int, int], list[tuple[int, float, float, float, float]]]:
        """Parse one VOC XML file using the hardened XML parser."""

        dimensions, annotations, _, _ = self._parse_xml_detailed(xml_path)
        return dimensions, annotations

    def _label_content(
        self, annotations: list[tuple[int, float, float, float, float]]
    ) -> str:
        precision = self.settings.coordinate_precision
        return "".join(
            f"{class_id} {center_x:.{precision}f} {center_y:.{precision}f} "
            f"{width:.{precision}f} {height:.{precision}f}\n"
            for class_id, center_x, center_y, width, height in annotations
        )

    def convert(self, xml_path: str, output_txt_path: str) -> bool:
        """Convert one XML file and atomically replace its output label."""

        _, annotations, _, _ = self._parse_xml_detailed(xml_path)
        atomic_write_text(
            Path(output_txt_path),
            self._label_content(annotations),
            filesystem_retry_settings=self._filesystem_retry_policy(),
        )
        return True

    def _classes_content(self) -> str:
        return "".join(f"{name}\n" for name in self.classes)

    def _finish_statistics(self, started_at: float, result: dict[str, Any]) -> None:
        elapsed = time.monotonic() - started_at
        self._total_conversion_time += elapsed
        converted = int(result.get("converted_files", 0) or 0)
        self._total_files_converted += converted
        if result.get("status") == "ok":
            self._successful_conversions += 1
        else:
            self._failed_conversions += 1

    def convert_dir(
        self,
        xml_dir: str,
        output_dir: str,
        *,
        overwrite: bool | None = None,
    ) -> dict[str, Any]:
        """Convert a directory and atomically commit labels and evidence."""

        started_at = time.monotonic()
        self._total_conversions += 1
        source_root = Path(xml_dir).expanduser()
        output_path = Path(output_dir).expanduser().resolve()
        if not source_root.is_dir():
            self.logger.error("VOC XML directory does not exist: %s", source_root)
            result = {
                "success": False,
                "status": "failed",
                "error": f"VOC XML directory does not exist: {source_root}",
                "converted_files": 0,
                "failed_count": 1,
                "failures": [],
                "output_dir": str(output_path),
            }
            self._finish_statistics(started_at, result)
            return result
        source_root = source_root.resolve()
        iterator = (
            source_root.rglob("*.xml")
            if self.settings.recursive
            else source_root.glob("*.xml")
        )
        xml_files = sorted(
            (path for path in iterator if path.is_file()),
            key=lambda path: path.relative_to(source_root).as_posix(),
        )
        if not xml_files:
            self.logger.warning("No VOC XML files found in %s", source_root)
            result = {
                "success": False,
                "status": "failed",
                "error": f"No VOC XML files found in {source_root}",
                "converted_files": 0,
                "failed_count": 0,
                "failures": [],
                "output_dir": str(output_path),
            }
            self._finish_statistics(started_at, result)
            return result
        if len(xml_files) > self.settings.max_source_files:
            result = {
                "success": False,
                "status": "failed",
                "error": "VOC XML file count exceeds the configured limit",
                "converted_files": 0,
                "failed_count": 0,
                "failures": [],
                "output_dir": str(output_path),
            }
            self._finish_statistics(started_at, result)
            return result

        output_root = output_path.parent
        labels_prefix = Path(output_path.name)
        text_artifacts: dict[Path, str] = {}
        failures: list[dict[str, str]] = []
        annotations_written = 0
        annotations_skipped = 0
        empty_labels = 0
        for xml_path in xml_files:
            try:
                _, annotations, skipped, issues = self._parse_xml_detailed(
                    str(xml_path)
                )
                relative = xml_path.relative_to(source_root).with_suffix(".txt")
                content = self._label_content(annotations)
                text_artifacts[labels_prefix / relative] = content
                annotations_written += len(annotations)
                annotations_skipped += skipped
                for issue in issues:
                    if len(failures) >= self.settings.max_error_records:
                        break
                    failures.append(
                        {
                            "source": str(xml_path),
                            "stage": "voc_object",
                            "reason": issue,
                        }
                    )
                if not content:
                    empty_labels += 1
            except Exception as exc:
                if len(failures) < self.settings.max_error_records:
                    failures.append(
                        {
                            "source": str(xml_path),
                            "stage": "voc_parse",
                            "reason": str(exc),
                        }
                    )
                self.logger.error("Failed to convert %s: %s", xml_path, exc)

        converted_files = len(text_artifacts)
        if converted_files == 0:
            result = {
                "success": False,
                "status": "failed",
                "error": "VOC conversion produced no label files",
                "converted_files": 0,
                "failed_count": len(failures),
                "failures": failures,
                "output_dir": str(output_path),
            }
            self._finish_statistics(started_at, result)
            return result

        status = "partial" if failures else "ok"
        report = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "format": "voc",
            "status": status,
            "source": str(source_root),
            "output_dir": str(output_path),
            "total_sources": len(xml_files),
            "converted_files": converted_files,
            "empty_labels": empty_labels,
            "annotations_written": annotations_written,
            "annotations_skipped": annotations_skipped,
            "failed_count": len(failures),
            "failures": failures,
            "classes": list(self.classes),
        }
        text_artifacts[Path(self.settings.classes_filename)] = self._classes_content()
        text_artifacts[Path(self.settings.report_filename)] = (
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        try:
            self.store.commit(
                output_root,
                text_artifacts,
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
        self.logger.info("VOC conversion completed: %s", output_path)
        return result

    def create_classes_txt(self, output_path: str) -> str:
        destination = atomic_write_text(
            Path(output_path),
            self._classes_content(),
            filesystem_retry_settings=self._filesystem_retry_policy(),
        )
        self.logger.info("Class list created: %s", destination)
        return str(destination)

    def get_statistics(self) -> dict[str, Any]:
        total = self._total_conversions
        return {
            "total_conversions": total,
            "successful_conversions": self._successful_conversions,
            "failed_conversions": self._failed_conversions,
            "success_rate": self._successful_conversions / total if total else 0.0,
            "total_files_converted": self._total_files_converted,
            "average_files_per_conversion": self._total_files_converted / total if total else 0.0,
            "total_conversion_time": self._total_conversion_time,
            "average_conversion_time": self._total_conversion_time / total if total else 0.0,
        }

    def __enter__(self) -> "VOCToYOLOConverter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.logger.info("VOC converter closed")
        return False

    def reset_statistics(self) -> None:
        self._total_conversions = 0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_files_converted = 0
        self._total_conversion_time = 0.0


def load_classes_from_yaml(yaml_path: str) -> list[str]:
    with open(yaml_path, "r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError("YAML class file must contain a names field")
    names = data["names"]
    if isinstance(names, dict):
        try:
            names = [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
        except (TypeError, ValueError) as exc:
            raise ValueError("YAML class IDs must be integers") from exc
    if not isinstance(names, list):
        raise ValueError("YAML names must be a list or integer-keyed mapping")
    return _normalize_class_names(names)


def load_classes_from_txt(txt_path: str) -> list[str]:
    with open(txt_path, "r", encoding="utf-8") as stream:
        classes = [
            line.strip()
            for line in stream
            if line.strip() and not line.lstrip().startswith("#")
        ]
    return _normalize_class_names(classes)


def _runtime_config() -> Any:
    from yolov8.utils.common.env_config import get_config_manager

    return get_config_manager()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert Pascal VOC annotations to YOLO")
    parser.add_argument("--input", help="VOC XML input file or directory")
    parser.add_argument("--output", help="YOLO label output file or directory")
    parser.add_argument("--classes", help="Class list in TXT or YAML format")
    parser.add_argument("--config", action="store_true", help="Use data_convert.voc configuration")
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow replacing existing conversion artifacts",
    )
    return parser


def _load_classes(path: str, defaults: tuple[str, ...]) -> list[str]:
    if not path:
        return list(defaults)
    suffix = Path(path).suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return load_classes_from_yaml(path)
    if suffix == ".txt":
        return load_classes_from_txt(path)
    raise ValueError("Class file must use .txt, .yaml, or .yml")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        runtime_config = _runtime_config()
        settings = LegacyConversionSettings.from_config(runtime_config)
        input_value = settings.voc_input_dir if args.config else str(args.input or "").strip()
        output_value = settings.voc_output_dir if args.config else str(args.output or "").strip()
        classes_path = settings.voc_classes_file if args.config else str(args.classes or "").strip()
        if not input_value or not output_value:
            parser.print_usage()
            logger.error("Both VOC input and output paths are required")
            return 2
        classes = _load_classes(classes_path, settings.voc_default_classes)
        converter = VOCToYOLOConverter(
            classes,
            cfg=runtime_config,
            overwrite=args.overwrite,
        )
        input_path = Path(input_value).expanduser()
        if input_path.is_dir():
            result = converter.convert_dir(
                str(input_path), output_value, overwrite=args.overwrite
            )
            if not result.get("success"):
                logger.error("VOC conversion failed: %s", result.get("error", result))
                return 1
            if result.get("status") == "partial" and settings.fail_on_partial:
                logger.error("VOC conversion completed partially; see the conversion report")
                return 1
            return 0
        if input_path.is_file():
            output_path = Path(output_value).expanduser()
            output_file = (
                output_path
                if output_path.suffix.lower() == ".txt"
                else output_path / f"{input_path.stem}.txt"
            )
            converter.convert(str(input_path), str(output_file))
            converter.create_classes_txt(
                str(output_file.parent / settings.classes_filename)
            )
            return 0
        logger.error("VOC input path does not exist: %s", input_path)
        return 1
    except (OSError, ValueError, ET.ParseError, yaml.YAMLError) as exc:
        logger.error("VOC conversion failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "VOCToYOLOConverter",
    "load_classes_from_txt",
    "load_classes_from_yaml",
    "main",
]
