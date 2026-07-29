"""Validated result types and parsers for open-vocabulary detection."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np


def _finite_number(value: Any, name: str) -> float:
    item = getattr(value, "item", None)
    if callable(item):
        value = item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _probability(value: Any, name: str) -> float:
    normalized = _finite_number(value, name)
    if not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


def _coordinates(
    values: Any,
    name: str,
    *,
    allow_empty: bool,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a coordinate sequence")
    if allow_empty and not values:
        return ()
    if len(values) != 4:
        raise ValueError(f"{name} must contain four values")
    return tuple(
        _finite_number(value, f"{name}[{index}]")
        for index, value in enumerate(values)
    )


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Immutable, JSON-friendly open-vocabulary detection result."""

    class_name: str
    conf: float
    bbox_xyxy: tuple[float, ...] | list[float] = ()
    bbox_norm: tuple[float, ...] | list[float] | None = None
    prompt_matched: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.class_name, str) or not self.class_name.strip():
            raise ValueError("class_name must be a non-empty string")
        class_name = self.class_name.strip()
        confidence = _probability(self.conf, "conf")
        bbox_xyxy = _coordinates(
            self.bbox_xyxy,
            "bbox_xyxy",
            allow_empty=True,
        )
        if bbox_xyxy and (
            bbox_xyxy[2] <= bbox_xyxy[0] or bbox_xyxy[3] <= bbox_xyxy[1]
        ):
            raise ValueError("bbox_xyxy must have positive width and height")

        bbox_norm = None
        if self.bbox_norm is not None:
            bbox_norm = _coordinates(
                self.bbox_norm,
                "bbox_norm",
                allow_empty=False,
            )
            if any(not 0 <= value <= 1 for value in bbox_norm):
                raise ValueError("bbox_norm values must be between 0 and 1")
            if bbox_norm[2] <= 0 or bbox_norm[3] <= 0:
                raise ValueError("bbox_norm must have positive width and height")
        if not isinstance(self.prompt_matched, str):
            raise TypeError("prompt_matched must be a string")

        object.__setattr__(self, "class_name", class_name)
        object.__setattr__(self, "conf", confidence)
        object.__setattr__(self, "bbox_xyxy", bbox_xyxy)
        object.__setattr__(self, "bbox_norm", bbox_norm)
        object.__setattr__(self, "prompt_matched", self.prompt_matched.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "conf": round(self.conf, 4),
            "bbox_xyxy": [round(value, 2) for value in self.bbox_xyxy],
            "bbox_norm": [
                round(value, 6) for value in (self.bbox_norm or ())
            ],
            "prompt_matched": self.prompt_matched,
        }


def _tensor_values(value: Any) -> list[float]:
    current = value
    for method_name in ("detach", "cpu"):
        method = getattr(current, method_name, None)
        if callable(method):
            current = method()
    numpy_method = getattr(current, "numpy", None)
    if callable(numpy_method):
        current = numpy_method()
    array = np.asarray(current, dtype=float).reshape(-1)
    if array.size != 4 or not np.isfinite(array).all():
        raise ValueError("xyxy must contain four finite values")
    return array.tolist()


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, Mapping):
        value = names.get(class_id, class_id)
    elif (
        isinstance(names, Sequence)
        and not isinstance(names, (str, bytes))
        and class_id < len(names)
    ):
        value = names[class_id]
    else:
        value = class_id
    return str(value)


def parse_yolo_results(
    raw_results: Any,
    texts: Sequence[str] | None,
    *,
    logger: Any,
) -> list[DetectionResult]:
    detections: list[DetectionResult] = []
    if raw_results is None:
        return detections
    if isinstance(raw_results, (str, bytes)) or not isinstance(
        raw_results, Iterable
    ):
        raise TypeError("YOLO results must be iterable")

    for result in raw_results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        try:
            if len(boxes) == 0:
                continue
            height, width = getattr(result, "orig_shape")
            height = _finite_number(height, "orig_shape.height")
            width = _finite_number(width, "orig_shape.width")
            if height <= 0 or width <= 0:
                raise ValueError("orig_shape dimensions must be positive")
        except Exception as exc:
            logger.debug("Skipping invalid YOLO result: %s", exc)
            continue

        names = getattr(result, "names", None)
        for box in boxes:
            try:
                class_id_value = _finite_number(
                    getattr(box, "cls"),
                    "box.cls",
                )
                if not class_id_value.is_integer() or class_id_value < 0:
                    raise ValueError("box.cls must be a non-negative integer")
                class_id = int(class_id_value)
                confidence = _probability(getattr(box, "conf"), "box.conf")
                xyxy_source = getattr(box, "xyxy")
                x1, y1, x2, y2 = _tensor_values(xyxy_source)
                x1 = min(max(x1, 0.0), width)
                x2 = min(max(x2, 0.0), width)
                y1 = min(max(y1, 0.0), height)
                y2 = min(max(y2, 0.0), height)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError("clipped bbox has no area")

                class_name = _class_name(names, class_id)
                prompt = (
                    texts[class_id]
                    if texts is not None and class_id < len(texts)
                    else class_name
                )
                detections.append(
                    DetectionResult(
                        class_name=class_name,
                        conf=confidence,
                        bbox_xyxy=(x1, y1, x2, y2),
                        bbox_norm=(
                            (x1 + x2) / 2.0 / width,
                            (y1 + y2) / 2.0 / height,
                            (x2 - x1) / width,
                            (y2 - y1) / height,
                        ),
                        prompt_matched=prompt,
                    )
                )
            except Exception as exc:
                logger.debug("Skipping invalid YOLO box: %s", exc)
    return detections


def match_prompt(name: str, texts: Sequence[str]) -> str | None:
    normalized_name = name.casefold()
    for text in texts:
        normalized_text = text.casefold()
        if normalized_text in normalized_name or normalized_name in normalized_text:
            return text
    return None


def parse_vlm_response(
    response: Any,
    texts: Sequence[str],
    *,
    confidence_threshold: float,
) -> list[DetectionResult]:
    if not getattr(response, "success", False):
        return []

    candidates: list[tuple[Any, Any]] = []
    structured = getattr(response, "detections", None)
    if isinstance(structured, Sequence) and not isinstance(
        structured, (str, bytes)
    ):
        for item in structured:
            if not isinstance(item, Mapping):
                continue
            candidates.append(
                (
                    item.get("class_name", item.get("name")),
                    item.get("confidence", item.get("conf")),
                )
            )

    raw_text = getattr(response, "raw_text", "") or ""
    if isinstance(raw_text, str):
        for line in raw_text.splitlines():
            cleaned = line.strip().strip("`").lstrip("-* ").strip()
            parts = cleaned.split("|")
            if len(parts) >= 2:
                candidates.append((parts[0].strip(), parts[1].strip()))

    best_by_prompt: dict[str, DetectionResult] = {}
    for raw_name, raw_confidence in candidates:
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        try:
            confidence_value = (
                float(raw_confidence.strip())
                if isinstance(raw_confidence, str)
                else raw_confidence
            )
            confidence = _probability(confidence_value, "VLM confidence")
        except (OverflowError, TypeError, ValueError):
            continue
        if confidence < confidence_threshold:
            continue
        name = raw_name.strip()
        prompt = match_prompt(name, texts)
        if prompt is None:
            continue
        key = prompt.casefold()
        candidate = DetectionResult(
            class_name=name,
            conf=confidence,
            prompt_matched=prompt,
        )
        previous = best_by_prompt.get(key)
        if previous is None or candidate.conf > previous.conf:
            best_by_prompt[key] = candidate
    return list(best_by_prompt.values())


__all__ = [
    "DetectionResult",
    "match_prompt",
    "parse_vlm_response",
    "parse_yolo_results",
]
