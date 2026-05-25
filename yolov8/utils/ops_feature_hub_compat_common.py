#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common scalar helpers for ops feature hub compatibility modules."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "_get_project_root",
    "_now_text",
    "_slug",
    "_sha1_text",
    "_read_json",
    "_write_json",
    "_to_float",
    "_to_int",
    "_first_present",
    "_issue_count",
    "_normalize_path_text",
    "_same_dataset",
    "_parse_time",
    "_sort_time_key",
    "_average_values",
]


def _get_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    from yolov8.utils.common.path import get_path_helper

    return get_path_helper().project_root.resolve()


def _now_text(checked_at: datetime | None = None) -> str:
    return (checked_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


def _slug(value: str, fallback: str = "item") -> str:
    text = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value or ""))
    text = text.strip("._-")
    return text[:80] or fallback


def _sha1_text(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()


def _read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _to_float(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _to_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _first_present(payload: dict[str, Any], keys: tuple[str, ...], default=None):
    for key in keys:
        if key in payload and payload.get(key) not in (None, ""):
            return payload.get(key)
    return default


def _issue_count(value: Any) -> int:
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    if isinstance(value, dict):
        return len(value)
    if isinstance(value, (list, tuple, set)):
        return len(value)
    return 0


def _normalize_path_text(path: str | Path | None) -> str:
    return str(path or "").replace("\\", "/").strip().lower()


def _same_dataset(left: str | Path | None, right: str | Path | None) -> bool:
    left_text = _normalize_path_text(left)
    right_text = _normalize_path_text(right)
    if not left_text or not right_text:
        return False
    if left_text == right_text:
        return True
    return Path(left_text).name == Path(right_text).name


def _parse_time(text: str) -> datetime | None:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(str(text or ""), fmt)
        except ValueError:
            continue
    return None


def _sort_time_key(text: str) -> datetime:
    return _parse_time(text) or datetime.min


def _average_values(values: list[float]) -> float:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return 0.0
    return sum(finite_values) / len(finite_values)
