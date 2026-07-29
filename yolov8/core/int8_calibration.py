"""Temporary Ultralytics dataset configuration for INT8 calibration."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml


def _normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, Mapping):
        normalized = {
            int(index): str(name)
            for index, name in names.items()
            if str(index).lstrip("-").isdigit()
        }
        if normalized:
            return normalized
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        normalized = {index: str(name) for index, name in enumerate(names)}
        if normalized:
            return normalized
    return {0: "class_0"}


@contextmanager
def temporary_calibration_dataset_config(
    image_paths: Sequence[str | Path], names: Any
) -> Iterator[Path]:
    """Yield a temporary dataset YAML backed by an absolute image list."""
    resolved_images = [Path(path).resolve() for path in image_paths]
    if not resolved_images or any(not path.is_file() for path in resolved_images):
        raise ValueError("calibration images must be existing files")

    with TemporaryDirectory(prefix="yolov8_int8_calibration_") as temp_dir:
        root = Path(temp_dir)
        image_list = root / "images.txt"
        image_list.write_text(
            "\n".join(str(path) for path in resolved_images) + "\n",
            encoding="utf-8",
        )

        dataset_yaml = root / "calibration.yaml"
        dataset_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(root),
                    "val": str(image_list),
                    "names": _normalize_names(names),
                },
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        yield dataset_yaml


__all__ = ["temporary_calibration_dataset_config"]
