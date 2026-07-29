"""Calibration data preparation for ONNX Runtime static quantization."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from yolov8.data.loaders.preprocessor import Preprocessor
from yolov8.utils.data.image_extensions import iter_image_files


class _ImageSizeConfig:
    def __init__(self, base_config: Any, image_size: int) -> None:
        self._base_config = base_config
        self._image_size = image_size
        from yolov8.utils.config import get_config_manager

        self._fallback_config = get_config_manager()

    def get(self, key: str, default: Any = None) -> Any:
        if key == "training.imgsz":
            return self._image_size
        getter = getattr(self._base_config, "get", None)
        if not callable(getter):
            value = default
        else:
            try:
                value = getter(key, default=default)
            except TypeError:
                value = getter(key, default)
        if value is not default:
            return value
        try:
            return self._fallback_config.get(key, default=default)
        except TypeError:
            return self._fallback_config.get(key, default)


def _dataset_root(
    yaml_path: Path,
    payload: Mapping[str, Any],
) -> Path:
    raw_root = str(payload.get("path", "") or "").strip()
    if not raw_root:
        return yaml_path.parent
    root = Path(raw_root).expanduser()
    return root if root.is_absolute() else (yaml_path.parent / root).resolve()


def _resolve_listed_image(
    value: str,
    *,
    list_path: Path,
    root: Path,
) -> Path | None:
    image_path = Path(value).expanduser()
    if image_path.is_absolute():
        return image_path if image_path.is_file() else None
    candidates = (
        (list_path.parent / image_path).resolve(),
        (root / image_path).resolve(),
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _images_from_entry(
    entry: Any,
    *,
    root: Path,
    config: Any,
) -> list[Path]:
    entries = entry if isinstance(entry, list) else [entry]
    images: list[Path] = []
    for raw_value in entries:
        value = str(raw_value or "").strip()
        if not value:
            continue
        path = Path(value).expanduser()
        path = path if path.is_absolute() else (root / path).resolve()
        if path.is_dir():
            images.extend(
                iter_image_files(path, recursive=True, config=config)
            )
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8").splitlines():
                listed_value = line.strip()
                if not listed_value:
                    continue
                image_path = _resolve_listed_image(
                    listed_value,
                    list_path=path,
                    root=root,
                )
                if image_path is not None:
                    images.append(image_path)
        elif path.is_file():
            images.extend(iter_image_files(path, config=config))
    return images


def resolve_calibration_images(
    source: str | Path,
    *,
    max_images: int,
    config: Any,
) -> list[Path]:
    path = Path(source).expanduser()
    if max_images <= 0:
        raise ValueError("max_images must be positive")
    if path.is_dir():
        images = iter_image_files(path, recursive=True, config=config)
    elif path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, Mapping):
            raise ValueError(f"数据集配置不是映射: {path}")
        root = _dataset_root(path.resolve(), payload)
        entry = payload.get("val") or payload.get("train")
        images = _images_from_entry(entry, root=root, config=config)
    elif path.is_file():
        images = iter_image_files(path.resolve(), config=config)
    else:
        raise FileNotFoundError(f"校准数据不存在: {source}")

    unique = sorted({image.resolve() for image in images})
    if not unique:
        raise ValueError(f"校准数据中没有可用图像: {source}")
    return unique[:max_images]


class ONNXCalibrationDataReader:
    """Duck-typed ONNX Runtime calibration reader."""

    def __init__(
        self,
        model_path: str | Path,
        images: list[Path],
        *,
        image_size: int,
        config: Any,
    ) -> None:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = session.get_inputs()[0].name
        self._preprocessor = Preprocessor(_ImageSizeConfig(config, image_size))
        self._images = [
            image_path
            for image_path in images
            if cv2.imread(str(image_path)) is not None
        ]
        if not self._images:
            raise ValueError("校准图像均无法读取")
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        while self._index < len(self._images):
            image_path = self._images[self._index]
            self._index += 1
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            return {
                self.input_name: np.ascontiguousarray(
                    self._preprocessor(image),
                    dtype=np.float32,
                )
            }
        return None

    def rewind(self) -> None:
        self._index = 0


def build_onnx_calibration_reader(
    model_path: str | Path,
    source: str | Path,
    *,
    image_size: int,
    max_images: int,
    config: Any,
) -> ONNXCalibrationDataReader:
    images = resolve_calibration_images(
        source,
        max_images=max_images,
        config=config,
    )
    return ONNXCalibrationDataReader(
        model_path,
        images,
        image_size=image_size,
        config=config,
    )


__all__ = [
    "ONNXCalibrationDataReader",
    "build_onnx_calibration_reader",
    "resolve_calibration_images",
]
