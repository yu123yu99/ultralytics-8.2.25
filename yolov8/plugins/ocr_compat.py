"""PaddleOCR version and result compatibility helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from numbers import Real
from typing import Any

import numpy as np


def paddleocr_api_major() -> int | None:
    """Return the installed PaddleOCR major version when available."""
    try:
        version = metadata.version("paddleocr")
        return int(version.split(".", maxsplit=1)[0])
    except (metadata.PackageNotFoundError, TypeError, ValueError):
        return None


def initialization_candidates(
    *,
    lang: str,
    use_angle_cls: bool,
    use_gpu: bool,
    api_major: int | None,
) -> list[dict[str, Any]]:
    """Build ordered constructor arguments for PaddleOCR 3.x and 2.x."""
    modern = {
        "lang": lang,
        "device": "gpu:0" if use_gpu else "cpu",
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": use_angle_cls,
    }
    legacy = [
        {
            "use_angle_cls": use_angle_cls,
            "lang": lang,
            "use_gpu": use_gpu,
            "show_log": False,
        },
        {
            "use_angle_cls": use_angle_cls,
            "lang": lang,
            "use_gpu": use_gpu,
        },
        {"use_angle_cls": use_angle_cls, "lang": lang},
    ]
    return [modern, *legacy] if api_major is None or api_major >= 3 else [*legacy, modern]


def run_paddle_ocr(
    model: Any,
    image: np.ndarray,
    *,
    use_angle_cls: bool,
    api_major: int | None,
) -> tuple[str | None, float]:
    """Run one OCR request and normalize either major API result shape."""
    predict = getattr(model, "predict", None)
    if api_major is not None and api_major >= 3 and callable(predict):
        raw_result = predict(
            image,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=use_angle_cls,
        )
    else:
        ocr = getattr(model, "ocr", None)
        if not callable(ocr):
            if not callable(predict):
                raise TypeError("PaddleOCR backend exposes neither predict() nor ocr()")
            raw_result = predict(image)
        else:
            raw_result = ocr(image, cls=use_angle_cls)
    return normalize_ocr_result(raw_result)


def normalize_ocr_result(raw_result: Any) -> tuple[str | None, float]:
    """Extract text and mean confidence from PaddleOCR 2.x or 3.x output."""
    pairs: list[tuple[str, float]] = []
    _collect_modern_pairs(raw_result, pairs)
    if not pairs:
        _collect_legacy_pairs(raw_result, pairs)
    if not pairs:
        return None, 0.0
    return " ".join(text for text, _ in pairs), sum(score for _, score in pairs) / len(pairs)


def _collect_modern_pairs(
    value: Any,
    pairs: list[tuple[str, float]],
) -> None:
    for item in _iter_result_items(value):
        payload = _result_mapping(item)
        if payload is None:
            continue
        nested = payload.get("res")
        if isinstance(nested, Mapping):
            payload = nested
        texts = payload.get("rec_texts")
        scores = payload.get("rec_scores")
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
            continue
        if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
            continue
        for text, score in zip(texts, scores, strict=False):
            pair = _valid_pair(text, score)
            if pair is not None:
                pairs.append(pair)


def _iter_result_items(value: Any) -> Iterable[Any]:
    if value is None:
        return ()
    if isinstance(value, Mapping) or hasattr(value, "json"):
        return (value,)
    if isinstance(value, Iterable) and not isinstance(
        value,
        (str, bytes, bytearray, np.ndarray),
    ):
        return value
    return ()


def _result_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    payload = getattr(value, "json", None)
    if callable(payload):
        payload = payload()
    return payload if isinstance(payload, Mapping) else None


def _collect_legacy_pairs(
    value: Any,
    pairs: list[tuple[str, float]],
) -> None:
    if not isinstance(value, Sequence) or isinstance(
        value,
        (str, bytes, bytearray, np.ndarray),
    ):
        return
    if len(value) >= 2 and isinstance(value[1], Sequence):
        recognition = value[1]
        if len(recognition) >= 2:
            pair = _valid_pair(recognition[0], recognition[1])
            if pair is not None:
                pairs.append(pair)
                return
    for item in value:
        _collect_legacy_pairs(item, pairs)


def _valid_pair(text: Any, score: Any) -> tuple[str, float] | None:
    normalized_text = str(text).strip() if isinstance(text, str) else ""
    if not normalized_text or isinstance(score, bool) or not isinstance(score, Real):
        return None
    normalized_score = float(score)
    if not math.isfinite(normalized_score):
        return None
    return normalized_text, normalized_score


__all__ = [
    "initialization_candidates",
    "normalize_ocr_result",
    "paddleocr_api_major",
    "run_paddle_ocr",
]
