"""Data conversion stage used by the automated workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yolov8.data.legacy_conversion_config import LegacyConversionSettings


class WorkflowDataConversionRunner:
    """Run configured VOC and COCO conversions with explicit result checks."""

    def __init__(self, config: Any, logger: Any) -> None:
        self.config = config
        self.logger = logger
        self.settings = LegacyConversionSettings.from_config(config)

    def _accepted(self, result: dict[str, Any]) -> bool:
        if not result.get("success"):
            return False
        return not (
            result.get("status") == "partial" and self.settings.fail_on_partial
        )

    def _load_voc_classes(self) -> list[str]:
        from yolov8.data.voc_converter import (
            load_classes_from_txt,
            load_classes_from_yaml,
        )

        classes_file = self.settings.voc_classes_file
        if not classes_file:
            return list(self.settings.voc_default_classes)
        source = Path(classes_file).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"VOC class file does not exist: {source}")
        suffix = source.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return load_classes_from_yaml(str(source))
        if suffix == ".txt":
            return load_classes_from_txt(str(source))
        raise ValueError("VOC class file must use .txt, .yaml, or .yml")

    def _run_voc(self) -> bool:
        if not self.settings.voc_enabled:
            return True
        source = Path(self.settings.voc_input_dir).expanduser()
        if not self.settings.voc_input_dir or not source.is_dir():
            self.logger.error("Configured VOC input directory does not exist: %s", source)
            return False
        if not self.settings.voc_output_dir:
            self.logger.error("Configured VOC output directory is empty")
            return False

        from yolov8.data.voc_converter import VOCToYOLOConverter

        converter = VOCToYOLOConverter(
            self._load_voc_classes(),
            cfg=self.config,
        )
        result = converter.convert_dir(
            str(source),
            self.settings.voc_output_dir,
        )
        if not self._accepted(result):
            self.logger.error("VOC conversion failed: %s", result)
            return False
        self.logger.info(
            "VOC conversion completed: %s label files",
            result.get("converted_files", 0),
        )
        return True

    def _run_coco(self) -> bool:
        if not self.settings.coco_enabled:
            return True
        source = Path(self.settings.coco_input_json).expanduser()
        if not self.settings.coco_input_json or not source.is_file():
            self.logger.error("Configured COCO JSON does not exist: %s", source)
            return False
        if not self.settings.coco_output_dir:
            self.logger.error("Configured COCO output directory is empty")
            return False
        image_dir: str | None = None
        if self.settings.coco_copy_images:
            images = Path(self.settings.coco_images_dir).expanduser()
            if not self.settings.coco_images_dir or not images.is_dir():
                self.logger.error("Configured COCO image directory does not exist: %s", images)
                return False
            image_dir = str(images)

        from yolov8.data.coco_converter import COCOToYOLOConverter

        converter = COCOToYOLOConverter(str(source), cfg=self.config)
        result = converter.convert_all(
            self.settings.coco_output_dir,
            image_dir,
        )
        if not self._accepted(result):
            self.logger.error("COCO conversion failed: %s", result)
            return False
        if self.settings.coco_create_data_yaml:
            data_root = (
                self.settings.coco_data_root or self.settings.coco_output_dir
            )
            output_root = Path(self.settings.coco_output_dir).expanduser().resolve()
            converter.create_data_yaml(
                str(output_root.parent / self.settings.data_yaml_filename),
                data_root,
                train=self.settings.coco_train or None,
                val=self.settings.coco_val or None,
                test=self.settings.coco_test or None,
            )
        self.logger.info(
            "COCO conversion completed: %s label files",
            result.get("converted_files", 0),
        )
        return True

    def run(self) -> bool:
        success = True
        for name, operation in (("VOC", self._run_voc), ("COCO", self._run_coco)):
            try:
                success = operation() and success
            except Exception as exc:
                self.logger.error("%s conversion raised an exception: %s", name, exc)
                success = False
        return success


__all__ = ["WorkflowDataConversionRunner"]
