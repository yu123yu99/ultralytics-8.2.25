"""Dataset splitting stage used by the automated workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yolov8.data.dataset_split_config import DatasetSplitSettings


class WorkflowDatasetSplitRunner:
    """Run the configured split service and verify its structured result."""

    def __init__(self, config: Any, logger: Any) -> None:
        self.config = config
        self.logger = logger

    def run(self) -> bool:
        try:
            settings = DatasetSplitSettings.from_config(self.config)
        except (TypeError, ValueError) as exc:
            self.logger.error("Dataset split configuration is invalid: %s", exc)
            return False
        if not settings.enabled:
            self.logger.info("Dataset splitting is disabled")
            return True

        configured_paths = (
            settings.images_dir,
            settings.labels_dir,
            settings.output_dir,
        )
        if not all(configured_paths):
            self.logger.error(
                "Dataset splitting requires images_dir, labels_dir, and output_dir"
            )
            return False

        images_dir = Path(settings.images_dir).expanduser()
        labels_dir = Path(settings.labels_dir).expanduser()
        if not images_dir.is_dir() or not labels_dir.is_dir():
            self.logger.error(
                "Dataset split inputs do not exist: images=%s, labels=%s",
                images_dir,
                labels_dir,
            )
            return False

        from yolov8.data.splitter import split_data

        result = split_data(
            file_path=str(images_dir),
            label_path=str(labels_dir),
            new_file_path=settings.output_dir,
            train_rate=settings.train_rate,
            val_rate=settings.val_rate,
            test_rate=settings.test_rate,
            random_seed=settings.random_seed,
            use_hardlinks=settings.use_hardlinks,
            cfg=self.config,
            overwrite=settings.overwrite,
        )
        if not result.get("success"):
            self.logger.error(
                "Dataset splitting failed: %s",
                result.get("error", result),
            )
            return False

        self.logger.info(
            "Dataset splitting %s: train=%s, val=%s, test=%s, output=%s",
            result.get("status", "completed"),
            result.get("split_counts", {}).get("train", 0),
            result.get("split_counts", {}).get("val", 0),
            result.get("split_counts", {}).get("test", 0),
            result.get("output_dir", settings.output_dir),
        )
        return True


__all__ = ["WorkflowDatasetSplitRunner"]
