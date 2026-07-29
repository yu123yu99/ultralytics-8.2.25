"""Transactional Pascal VOC and COCO to YOLO annotation ingestion."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as ET

from yolov8.data.dataset_ingest_config import DatasetIngestSettings
from yolov8.data.format_ingest_store import (
    IngestArtifactStore,
    IngestCommitCancelled,
)


logger = logging.getLogger(__name__)


class IngestCancelled(RuntimeError):
    """Raised when a conversion is explicitly cancelled."""


class FormatIngester:
    """Convert external annotations with deterministic classes and evidence."""

    def __init__(
        self,
        class_map: dict[str, int] | None = None,
        *,
        cfg: Any = None,
        store: IngestArtifactStore | None = None,
    ) -> None:
        self.settings = DatasetIngestSettings.from_config(cfg)
        self.class_map = self._validated_class_map(class_map or {})
        self._next_id = self._next_available_class_id()
        self.store = store or IngestArtifactStore(
            self.settings.filesystem_retry_policy
        )

    @staticmethod
    def _normalize_class_name(name: Any) -> str | None:
        if name is None:
            return None
        normalized = str(name).strip()
        return normalized or None

    @classmethod
    def _validated_class_map(cls, class_map: dict[str, int]) -> dict[str, int]:
        if not isinstance(class_map, dict):
            raise ValueError("class_map 必须是类别名到非负整数的映射")
        normalized: dict[str, int] = {}
        used_ids: set[int] = set()
        for raw_name, raw_id in class_map.items():
            name = cls._normalize_class_name(raw_name)
            if name is None:
                raise ValueError("class_map 包含空类别名")
            if isinstance(raw_id, bool):
                raise ValueError("class_map 类别 ID 必须是非负整数")
            try:
                class_id = int(raw_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("class_map 类别 ID 必须是非负整数") from exc
            if class_id < 0 or class_id in used_ids:
                raise ValueError("class_map 类别 ID 必须非负且唯一")
            normalized[name] = class_id
            used_ids.add(class_id)
        return normalized

    def _next_available_class_id(self) -> int:
        used_ids = set(self.class_map.values())
        next_id = 0
        while next_id in used_ids:
            next_id += 1
        return next_id

    def _get_class_id(self, name: Any) -> int:
        normalized = self._normalize_class_name(name)
        if normalized is None:
            raise ValueError("class name must be a non-empty string")
        if normalized not in self.class_map:
            used_ids = set(self.class_map.values())
            while self._next_id in used_ids:
                self._next_id += 1
            self.class_map[normalized] = self._next_id
            self._next_id += 1
        return self.class_map[normalized]

    @staticmethod
    def _record_list(value: Any) -> list[Any]:
        return value if isinstance(value, list) else []

    @staticmethod
    def _coerce_id(value: Any, field_name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{field_name} 必须是整数")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} 必须是整数") from exc

    @staticmethod
    def _positive_dimension(value: Any, field_name: str) -> int:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} 必须是正数") from exc
        if not math.isfinite(parsed) or parsed <= 0:
            raise ValueError(f"{field_name} 必须是正数")
        return int(parsed)

    @staticmethod
    def _safe_label_relative_path(file_name: Any) -> Path:
        raw = str(file_name or "").strip().replace("\\", "/")
        if not raw:
            raise ValueError("file_name 不能为空")
        candidate = Path(raw)
        if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
            raise ValueError(f"file_name 包含不安全路径: {file_name}")
        return candidate.with_suffix(".txt")

    @staticmethod
    def _normalize_yolo_box(
        box: Iterable[Any],
        img_w: int,
        img_h: int,
    ) -> tuple[int, float, float, float, float] | None:
        if img_w <= 0 or img_h <= 0:
            return None
        try:
            cls_id, xmin, ymin, xmax, ymax = box
            cls_id = int(cls_id)
            xmin, ymin, xmax, ymax = (
                float(xmin),
                float(ymin),
                float(xmax),
                float(ymax),
            )
        except (TypeError, ValueError):
            return None
        if cls_id < 0 or not all(
            math.isfinite(value) for value in (xmin, ymin, xmax, ymax)
        ):
            return None
        if xmin >= img_w or ymin >= img_h or xmax <= 0.0 or ymax <= 0.0:
            return None
        xmin = max(0.0, min(float(img_w), xmin))
        xmax = max(0.0, min(float(img_w), xmax))
        ymin = max(0.0, min(float(img_h), ymin))
        ymax = max(0.0, min(float(img_h), ymax))
        if xmax <= xmin or ymax <= ymin:
            return None
        return (
            cls_id,
            (xmin + xmax) / 2.0 / img_w,
            (ymin + ymax) / 2.0 / img_h,
            (xmax - xmin) / img_w,
            (ymax - ymin) / img_h,
        )

    def _format_labels(
        self,
        boxes: Iterable[Iterable[Any]],
        img_w: int,
        img_h: int,
    ) -> tuple[str, int, int]:
        lines: list[str] = []
        rejected = 0
        precision = self.settings.coordinate_precision
        for box in boxes:
            normalized = self._normalize_yolo_box(box, img_w, img_h)
            if normalized is None:
                rejected += 1
                continue
            class_id, center_x, center_y, width, height = normalized
            lines.append(
                f"{class_id} {center_x:.{precision}f} {center_y:.{precision}f} "
                f"{width:.{precision}f} {height:.{precision}f}"
            )
        content = "\n".join(lines)
        if content:
            content += "\n"
        return content, len(lines), rejected

    def _classes_content(self) -> str:
        if not self.class_map:
            return ""
        by_id = {class_id: name for name, class_id in self.class_map.items()}
        maximum = max(by_id)
        missing = [class_id for class_id in range(maximum + 1) if class_id not in by_id]
        if missing:
            raise ValueError(
                "类别 ID 不连续，无法生成无歧义 classes.txt: "
                + ", ".join(str(value) for value in missing)
            )
        return "".join(f"{by_id[class_id]}\n" for class_id in range(maximum + 1))

    @staticmethod
    def _check_cancel(should_cancel: Callable[[], bool] | None) -> None:
        if should_cancel is not None and should_cancel():
            raise IngestCancelled("标注转换已取消")

    def _failure(
        self,
        failures: list[dict[str, str]],
        source: Any,
        stage: str,
        reason: Any,
    ) -> None:
        if len(failures) < self.settings.max_error_records:
            failures.append(
                {"source": str(source), "stage": stage, "reason": str(reason)}
            )

    def _commit_result(
        self,
        *,
        format_name: str,
        output_dir: Path,
        labels: dict[Path, str],
        total_sources: int,
        annotations_written: int,
        annotations_skipped: int,
        failures: list[dict[str, str]],
        overwrite: bool | None,
        should_cancel: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        self._check_cancel(should_cancel)
        converted_images = len(labels)
        status = "ok" if not failures else "partial"
        report = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "format": format_name,
            "status": status,
            "total_sources": total_sources,
            "converted_images": converted_images,
            "empty_labels": sum(1 for content in labels.values() if not content),
            "annotations_written": annotations_written,
            "annotations_skipped": annotations_skipped,
            "failed_count": len(failures),
            "failures": failures,
            "classes_detected": dict(self.class_map),
            "output_dir": str(output_dir.resolve()),
        }
        try:
            classes_file, report_file = self.store.commit(
                output_dir,
                labels,
                self.settings.classes_filename,
                self._classes_content(),
                self.settings.report_filename,
                report,
                overwrite=self.settings.overwrite if overwrite is None else overwrite,
                should_cancel=should_cancel,
            )
        except IngestCommitCancelled as exc:
            raise IngestCancelled("标注转换已取消") from exc
        except (OSError, ValueError) as exc:
            return {"error": str(exc), **report, "success": 0}
        return {
            **report,
            "success": converted_images,
            "classes_file": str(classes_file),
            "report_file": str(report_file),
            "out_dir": str(output_dir.resolve()),
        }

    def convert_voc_to_yolo(
        self,
        xml_dir: str,
        out_label_dir: str,
        *,
        overwrite: bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        source_dir = Path(xml_dir).expanduser()
        output_dir = Path(out_label_dir).expanduser()
        if not source_dir.is_dir():
            return {"error": f"VOC XML 目录不存在或不是目录: {source_dir}"}
        iterator = source_dir.rglob("*.xml") if self.settings.recursive else source_dir.glob("*.xml")
        xml_files = sorted(
            (path for path in iterator if path.is_file()),
            key=lambda path: path.relative_to(source_dir).as_posix(),
        )
        if not xml_files:
            return {"error": "指定目录未找到任何 XML 文件。"}
        if len(xml_files) > self.settings.max_source_files:
            return {"error": "VOC XML 文件数量超过配置上限"}

        labels: dict[Path, str] = {}
        failures: list[dict[str, str]] = []
        annotations_written = 0
        annotations_skipped = 0
        for xml_path in xml_files:
            self._check_cancel(should_cancel)
            try:
                root = ET.parse(str(xml_path)).getroot()
                size = root.find("size")
                if size is None:
                    raise ValueError("缺少 size")
                width_node = size.find("width")
                height_node = size.find("height")
                width = self._positive_dimension(
                    width_node.text if width_node is not None else None,
                    "image width",
                )
                height = self._positive_dimension(
                    height_node.text if height_node is not None else None,
                    "image height",
                )
                boxes: list[tuple[int, float, float, float, float]] = []
                for obj in root.findall("object"):
                    self._check_cancel(should_cancel)
                    name_node = obj.find("name")
                    name = self._normalize_class_name(
                        name_node.text if name_node is not None else None
                    )
                    box_node = obj.find("bndbox")
                    if name is None or box_node is None:
                        annotations_skipped += 1
                        continue
                    try:
                        coordinates = [
                            float(box_node.find(key).text)  # type: ignore[union-attr]
                            for key in ("xmin", "ymin", "xmax", "ymax")
                        ]
                    except (AttributeError, TypeError, ValueError):
                        annotations_skipped += 1
                        continue
                    if not all(math.isfinite(value) for value in coordinates):
                        annotations_skipped += 1
                        continue
                    class_id = self._get_class_id(name)
                    boxes.append((class_id, *coordinates))
                content, written, rejected = self._format_labels(boxes, width, height)
                annotations_written += written
                annotations_skipped += rejected
                if content or self.settings.create_empty_labels:
                    relative = xml_path.relative_to(source_dir).with_suffix(".txt")
                    labels[relative] = content
            except IngestCancelled:
                raise
            except Exception as exc:
                self._failure(failures, xml_path, "voc_parse", exc)

        if not labels:
            return {
                "success": 0,
                "status": "failed",
                "classes_detected": dict(self.class_map),
                "failed_count": len(failures),
                "failures": failures,
                "out_dir": str(output_dir),
            }
        return self._commit_result(
            format_name="voc",
            output_dir=output_dir,
            labels=labels,
            total_sources=len(xml_files),
            annotations_written=annotations_written,
            annotations_skipped=annotations_skipped,
            failures=failures,
            overwrite=overwrite,
            should_cancel=should_cancel,
        )

    def convert_coco_to_yolo(
        self,
        json_path: str,
        out_label_dir: str,
        *,
        overwrite: bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        source = Path(json_path).expanduser()
        output_dir = Path(out_label_dir).expanduser()
        if not source.is_file():
            return {"error": f"COCO JSON 文件不存在: {source}"}
        try:
            if source.stat().st_size > self.settings.max_json_bytes:
                return {"error": "COCO JSON 文件大小超过配置上限"}
            data = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return {"error": f"JSON解析失败: {exc}"}
        if not isinstance(data, dict):
            return {"error": "COCO JSON root must be an object"}

        failures: list[dict[str, str]] = []
        category_names: dict[int, str] = {}
        for index, category in enumerate(self._record_list(data.get("categories"))):
            self._check_cancel(should_cancel)
            if not isinstance(category, dict):
                self._failure(failures, index, "coco_category", "记录不是对象")
                continue
            try:
                category_id = self._coerce_id(category.get("id"), "category id")
                name = self._normalize_class_name(category.get("name"))
                if name is None:
                    raise ValueError("category name 为空")
                if category_id in category_names:
                    raise ValueError("category id 重复")
                category_names[category_id] = name
                self._get_class_id(name)
            except ValueError as exc:
                self._failure(failures, index, "coco_category", exc)

        images: dict[int, dict[str, Any]] = {}
        used_paths: set[str] = set()
        for index, image in enumerate(self._record_list(data.get("images"))):
            self._check_cancel(should_cancel)
            if not isinstance(image, dict):
                self._failure(failures, index, "coco_image", "记录不是对象")
                continue
            try:
                image_id = self._coerce_id(image.get("id"), "image id")
                if image_id in images:
                    raise ValueError("image id 重复")
                relative = self._safe_label_relative_path(image.get("file_name"))
                path_key = relative.as_posix().casefold()
                if path_key in used_paths:
                    raise ValueError(f"标签输出路径冲突: {relative}")
                width = self._positive_dimension(image.get("width"), "image width")
                height = self._positive_dimension(image.get("height"), "image height")
                images[image_id] = {
                    "relative": relative,
                    "width": width,
                    "height": height,
                    "boxes": [],
                }
                used_paths.add(path_key)
            except ValueError as exc:
                self._failure(failures, index, "coco_image", exc)
        if len(images) > self.settings.max_source_files:
            return {"error": "COCO 图像记录数量超过配置上限"}

        annotations_skipped = 0
        for index, annotation in enumerate(
            self._record_list(data.get("annotations"))
        ):
            self._check_cancel(should_cancel)
            if not isinstance(annotation, dict):
                annotations_skipped += 1
                self._failure(failures, index, "coco_annotation", "记录不是对象")
                continue
            try:
                image_id = self._coerce_id(annotation.get("image_id"), "image_id")
                category_id = self._coerce_id(
                    annotation.get("category_id"), "category_id"
                )
                if image_id not in images:
                    raise ValueError("image_id 未定义")
                if category_id not in category_names:
                    raise ValueError("category_id 未定义")
                if annotation.get("iscrowd") and not self.settings.include_crowd:
                    annotations_skipped += 1
                    continue
                bbox = annotation.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    raise ValueError("bbox 必须包含四个数值")
                x, y, width, height = (float(value) for value in bbox)
                if not all(math.isfinite(value) for value in (x, y, width, height)):
                    raise ValueError("bbox 包含非有限数值")
                if width <= 0 or height <= 0:
                    raise ValueError("bbox 宽高必须为正数")
                class_id = self._get_class_id(category_names[category_id])
                images[image_id]["boxes"].append(
                    (class_id, x, y, x + width, y + height)
                )
            except (TypeError, ValueError) as exc:
                annotations_skipped += 1
                self._failure(failures, index, "coco_annotation", exc)

        labels: dict[Path, str] = {}
        annotations_written = 0
        for image in images.values():
            self._check_cancel(should_cancel)
            content, written, rejected = self._format_labels(
                image["boxes"], image["width"], image["height"]
            )
            annotations_written += written
            annotations_skipped += rejected
            if content or self.settings.create_empty_labels:
                labels[image["relative"]] = content
        if not labels:
            return {
                "success": 0,
                "status": "failed",
                "classes_detected": dict(self.class_map),
                "failed_count": len(failures),
                "failures": failures,
                "out_dir": str(output_dir),
            }
        return self._commit_result(
            format_name="coco",
            output_dir=output_dir,
            labels=labels,
            total_sources=len(images),
            annotations_written=annotations_written,
            annotations_skipped=annotations_skipped,
            failures=failures,
            overwrite=overwrite,
            should_cancel=should_cancel,
        )


__all__ = ["FormatIngester", "IngestCancelled"]
