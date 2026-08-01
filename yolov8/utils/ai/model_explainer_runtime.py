"""Pure validation and visualization primitives for model explanations."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn


_SUPPORTED_IMAGE_SUFFIXES = frozenset({".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})


@dataclass(frozen=True, slots=True)
class ValidatedDetection:
    confidence: float
    bbox: Optional[tuple[float, float, float, float]]


def validate_image_array(image: Any) -> np.ndarray:
    """Return a validated, contiguous BGR or grayscale image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ValueError("image must have shape (H, W), (H, W, 1), (H, W, 3), or (H, W, 4)")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image must not be empty")
    if image.dtype == np.bool_ or not np.issubdtype(image.dtype, np.number):
        raise TypeError("image dtype must be numeric")
    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite values")
    return np.ascontiguousarray(image)


def load_image(image_path: Any) -> tuple[Path, np.ndarray]:
    if not isinstance(image_path, (str, Path)) or not str(image_path).strip():
        raise ValueError("image_path must be a non-empty path")
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return path, image


def validate_target_class(target_class: Any) -> Optional[int]:
    if target_class is None:
        return None
    if isinstance(target_class, bool) or not isinstance(target_class, (int, np.integer)):
        raise TypeError("target_class must be a non-negative integer or None")
    normalized = int(target_class)
    if normalized < 0:
        raise ValueError("target_class must be a non-negative integer")
    return normalized


def validate_blur_kernel(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("blur_kernel must be zero or a positive odd integer")
    normalized = int(value)
    if normalized < 0 or (normalized > 0 and normalized % 2 == 0):
        raise ValueError("blur_kernel must be zero or a positive odd integer")
    return normalized


def normalize_detections(
    detections: Any,
    image_shape: tuple[int, ...],
) -> tuple[ValidatedDetection, ...]:
    if isinstance(detections, (str, bytes)) or not isinstance(detections, Sequence):
        raise TypeError("detections must be a sequence of mappings")
    height, width = image_shape[:2]
    normalized: list[ValidatedDetection] = []
    for index, detection in enumerate(detections):
        if not isinstance(detection, Mapping):
            raise TypeError(f"detections[{index}] must be a mapping")
        confidence = _finite_probability(detection.get("confidence", 0.0), f"detections[{index}].confidence")
        raw_bbox = detection.get("bbox")
        bbox: Optional[tuple[float, float, float, float]] = None
        if raw_bbox is not None:
            if isinstance(raw_bbox, (str, bytes)) or not isinstance(raw_bbox, Sequence) or len(raw_bbox) != 4:
                raise ValueError(f"detections[{index}].bbox must contain four coordinates")
            coordinates = tuple(_finite_number(value, f"detections[{index}].bbox") for value in raw_bbox)
            x1, y1, x2, y2 = coordinates
            x1, x2 = min(max(x1, 0.0), width), min(max(x2, 0.0), width)
            y1, y2 = min(max(y1, 0.0), height), min(max(y2, 0.0), height)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"detections[{index}].bbox must have positive area inside the image")
            bbox = (x1, y1, x2, y2)
        normalized.append(ValidatedDetection(confidence=confidence, bbox=bbox))
    return tuple(normalized)


def prediction_summary(detections: Sequence[ValidatedDetection]) -> dict[str, float | int]:
    if not detections:
        return {
            "average_confidence": 0.0,
            "min_confidence": 0.0,
            "max_confidence": 0.0,
            "total_detections": 0,
        }
    confidences = np.asarray([item.confidence for item in detections], dtype=np.float64)
    return {
        "average_confidence": float(confidences.mean()),
        "min_confidence": float(confidences.min()),
        "max_confidence": float(confidences.max()),
        "total_detections": len(detections),
    }


def uncertainty_analysis(
    detections: Sequence[ValidatedDetection],
    *,
    medium_threshold: float,
    low_threshold: float,
) -> dict[str, float | str]:
    if not detections:
        return {
            "uncertainty_level": "high",
            "average_confidence": 0.0,
            "confidence_std": 0.0,
        }
    confidences = np.asarray([item.confidence for item in detections], dtype=np.float64)
    average = float(confidences.mean())
    if average >= low_threshold:
        level = "low"
    elif average >= medium_threshold:
        level = "medium"
    else:
        level = "high"
    return {
        "uncertainty_level": level,
        "average_confidence": average,
        "confidence_std": float(confidences.std()),
    }


def feature_importance(
    detections: Sequence[ValidatedDetection],
    image_shape: tuple[int, ...],
) -> dict[str, float]:
    image_area = float(image_shape[0] * image_shape[1])
    importance: dict[str, float] = {}
    for index, detection in enumerate(detections):
        if detection.bbox is None:
            continue
        x1, y1, x2, y2 = detection.bbox
        area_ratio = ((x2 - x1) * (y2 - y1)) / image_area
        importance[f"detection_{index}"] = float(area_ratio * detection.confidence)
    return importance


def generate_gradcam(
    yolo_model: Any,
    image: np.ndarray,
    *,
    image_size: int,
    device: str,
    target_layer: Optional[str],
    target_class: Optional[int],
) -> np.ndarray:
    """Generate a true Grad-CAM map from a YOLO PyTorch model."""
    torch_model = getattr(yolo_model, "model", None)
    if not isinstance(torch_model, nn.Module):
        torch_model = getattr(torch_model, "model", None)
    if not isinstance(torch_model, nn.Module):
        raise TypeError("The loaded model does not expose a PyTorch nn.Module")
    torch_model = torch_model.to(device)
    torch_model.eval()
    layer = _find_target_layer(torch_model, target_layer)
    tensor = _preprocess_image(image, image_size).to(device).requires_grad_(True)
    torch_model.zero_grad(set_to_none=True)
    with _ActivationCapture(layer) as capture:
        with torch.enable_grad():
            output = torch_model(tensor)
            score = _extract_target_score(output, target_class)
            score.backward()
    if capture.activation is None or capture.gradient is None:
        raise RuntimeError("Target layer did not expose differentiable activations")
    return _compute_gradcam(capture.activation, capture.gradient, image.shape[1::-1])


def detection_heatmap(
    image_shape: tuple[int, ...],
    result: Any,
    *,
    target_class: Optional[int] = None,
) -> np.ndarray:
    height, width = image_shape[:2]
    heatmap = np.zeros((height, width), dtype=np.float32)
    for box, confidence, class_id in _iter_result_boxes(result):
        if target_class is not None and class_id != target_class:
            continue
        bounds = _clip_box(box, width, height)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        heatmap[y1:y2, x1:x2] += confidence
    return _normalized_map(heatmap)


def detection_attention_map(
    image_shape: tuple[int, ...],
    result: Any,
    *,
    sigma_scale: float,
) -> np.ndarray:
    height, width = image_shape[:2]
    attention = np.zeros((height, width), dtype=np.float32)
    for box, confidence, _class_id in _iter_result_boxes(result):
        bounds = _clip_box(box, width, height)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        box_width = x2 - x1
        box_height = y2 - y1
        x_coordinates = np.arange(box_width, dtype=np.float32) - (box_width - 1) / 2
        y_coordinates = np.arange(box_height, dtype=np.float32) - (box_height - 1) / 2
        sigma_x = max(box_width * sigma_scale, np.finfo(np.float32).eps)
        sigma_y = max(box_height * sigma_scale, np.finfo(np.float32).eps)
        gaussian = np.exp(
            -0.5
            * (
                (x_coordinates[np.newaxis, :] / sigma_x) ** 2
                + (y_coordinates[:, np.newaxis] / sigma_y) ** 2
            )
        )
        attention[y1:y2, x1:x2] += gaussian.astype(np.float32) * confidence
    return _normalized_map(attention)


def overlay_map(
    image: np.ndarray,
    heatmap: np.ndarray,
    *,
    alpha: float,
    colormap: int,
) -> np.ndarray:
    validated = validate_image_array(image)
    if heatmap.shape != validated.shape[:2] or not np.isfinite(heatmap).all():
        raise ValueError("heatmap must be finite and match the image dimensions")
    if heatmap.size == 0 or float(heatmap.max()) <= 0:
        return validated.copy()
    colored = cv2.applyColorMap(np.clip(heatmap * 255, 0, 255).astype(np.uint8), colormap)
    if validated.ndim == 2:
        base = cv2.cvtColor(validated.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif validated.shape[2] == 1:
        base = cv2.cvtColor(validated[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif validated.shape[2] == 4:
        base = cv2.cvtColor(validated.astype(np.uint8), cv2.COLOR_BGRA2BGR)
    else:
        base = validated.astype(np.uint8, copy=False)
    return cv2.addWeighted(base, 1 - alpha, colored, alpha, 0)


def resolve_output_path(
    image_path: Path,
    output_path: Any,
    output_dir: Path,
    prefix: str,
) -> Path:
    if output_path is None:
        suffix = image_path.suffix.lower()
        if suffix not in _SUPPORTED_IMAGE_SUFFIXES:
            suffix = ".png"
        return output_dir / f"{prefix}_{image_path.stem}{suffix}"
    if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
        raise ValueError("output_path must be a non-empty path or None")
    path = Path(output_path)
    if path.suffix.lower() not in _SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported output image format: {path.suffix or '<missing>'}")
    return path


def atomic_write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix.lower(), image)
    if not success:
        raise OSError(f"Unable to encode output image: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=path.suffix,
        dir=str(path.parent),
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded.tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


class _ActivationCapture:
    def __init__(self, layer: nn.Module) -> None:
        self.activation: Optional[torch.Tensor] = None
        self.gradient: Optional[torch.Tensor] = None
        self._handle = layer.register_forward_hook(self._capture)

    def _capture(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        tensor = _first_tensor(output)
        if tensor is None or not tensor.requires_grad:
            return
        self.activation = tensor.detach()
        tensor.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient: torch.Tensor) -> None:
        self.gradient = gradient.detach()

    def __enter__(self) -> "_ActivationCapture":
        return self

    def __exit__(self, *_args: Any) -> None:
        self._handle.remove()


def _find_target_layer(model: nn.Module, layer_name: Optional[str]) -> nn.Module:
    modules = dict(model.named_modules())
    if layer_name is not None:
        normalized = layer_name.strip()
        if not normalized:
            raise ValueError("target_layer must not be empty")
        layer = modules.get(normalized)
        if layer is None:
            raise ValueError(f"Target layer does not exist: {normalized}")
        return layer
    convolution_layers = [module for module in modules.values() if isinstance(module, nn.Conv2d)]
    if not convolution_layers:
        raise ValueError("The model does not contain a convolution layer for Grad-CAM")
    return convolution_layers[-1]


def _preprocess_image(image: np.ndarray, image_size: int) -> torch.Tensor:
    bgr = validate_image_array(image)
    if bgr.ndim == 2:
        rgb = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif bgr.shape[2] == 1:
        rgb = cv2.cvtColor(bgr[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif bgr.shape[2] == 4:
        rgb = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    return torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)


def _extract_target_score(output: Any, target_class: Optional[int]) -> torch.Tensor:
    tensors = [tensor for tensor in _iter_tensors(output) if tensor.requires_grad and tensor.numel()]
    if not tensors:
        raise RuntimeError("Model output does not contain a differentiable tensor")
    tensor = tensors[0]
    if target_class is None:
        return tensor.max()
    class_channel = target_class + 4
    if tensor.ndim >= 3:
        first_is_channel_axis = (
            tensor.shape[1] > class_channel
            and (
                tensor.shape[-1] <= class_channel
                or tensor.shape[1] <= tensor.shape[-1]
            )
        )
        if first_is_channel_axis:
            return tensor[:, class_channel, ...].max()
    if tensor.ndim >= 2 and tensor.shape[-1] > class_channel:
        return tensor[..., class_channel].max()
    raise ValueError(f"target_class {target_class} is outside the model output range")


def _compute_gradcam(
    activation: torch.Tensor,
    gradient: torch.Tensor,
    target_size: tuple[int, int],
) -> np.ndarray:
    if activation.ndim != 4 or gradient.shape != activation.shape:
        raise RuntimeError("Grad-CAM requires matching four-dimensional activations and gradients")
    weights = gradient.mean(dim=(-1, -2), keepdim=True)
    heatmap = torch.relu((weights * activation).sum(dim=1))[0].cpu().numpy()
    return cv2.resize(_normalized_map(heatmap), target_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _iter_tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)


def _first_tensor(value: Any) -> Optional[torch.Tensor]:
    return next(_iter_tensors(value), None)


def _iter_result_boxes(result: Any):
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return
    xyxy = _to_numpy(getattr(boxes, "xyxy", None), "boxes.xyxy")
    confidences = _to_numpy(getattr(boxes, "conf", None), "boxes.conf").reshape(-1)
    classes = _to_numpy(getattr(boxes, "cls", None), "boxes.cls").reshape(-1)
    if xyxy.ndim != 2 or xyxy.shape[1] != 4:
        raise ValueError("boxes.xyxy must have shape (N, 4)")
    if not (len(xyxy) == len(confidences) == len(classes)):
        raise ValueError("Detection box arrays must have equal lengths")
    for index, box in enumerate(xyxy):
        confidence = _finite_probability(confidences[index], f"boxes.conf[{index}]")
        class_value = _finite_number(classes[index], f"boxes.cls[{index}]")
        if not class_value.is_integer() or class_value < 0:
            raise ValueError(f"boxes.cls[{index}] must be a non-negative integer")
        yield box, confidence, int(class_value)


def _to_numpy(value: Any, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"{name} is missing")
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")
    return array


def _clip_box(box: Any, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    coordinates = np.asarray(box, dtype=np.float64).reshape(-1)
    if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
        raise ValueError("Each detection box must contain four finite coordinates")
    x1, x2 = int(np.floor(coordinates[0])), int(np.ceil(coordinates[2]))
    y1, y2 = int(np.floor(coordinates[1])), int(np.ceil(coordinates[3]))
    x1, x2 = min(max(x1, 0), width), min(max(x2, 0), width)
    y1, y2 = min(max(y1, 0), height), min(max(y2, 0), height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _normalized_map(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Explanation map must contain only finite values")
    minimum = float(array.min()) if array.size else 0.0
    maximum = float(array.max()) if array.size else 0.0
    if maximum <= minimum:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - minimum) / (maximum - minimum)).astype(np.float32)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite number") from exc
    if not np.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _finite_probability(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


__all__ = [
    "ValidatedDetection",
    "atomic_write_image",
    "detection_attention_map",
    "detection_heatmap",
    "feature_importance",
    "generate_gradcam",
    "load_image",
    "normalize_detections",
    "overlay_map",
    "prediction_summary",
    "resolve_output_path",
    "uncertainty_analysis",
    "validate_blur_kernel",
    "validate_image_array",
    "validate_target_class",
]
