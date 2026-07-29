"""Validated and atomically persisted performance prediction history."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.common.file import atomic_write


_SCHEMA_VERSION = 1


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是正有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是正有限数值") from exc
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} 必须是正有限数值")
    return normalized


def _positive_int(value: Any, name: str) -> int:
    normalized = _positive_number(value, name)
    if not normalized.is_integer():
        raise ValueError(f"{name} 必须是正整数")
    return int(normalized)


@dataclass(frozen=True)
class TrainingRunRecord:
    timestamp: float
    dataset_size: int
    epochs: int
    batch_size: int
    model_size: str
    device: str
    input_size: int
    total_seconds: float

    @classmethod
    def from_mapping(cls, value: Any) -> "TrainingRunRecord":
        if not isinstance(value, dict):
            raise ValueError("历史记录必须是映射")
        model_size = value.get("model_size")
        device = value.get("device")
        if not isinstance(model_size, str) or not model_size.strip():
            raise ValueError("model_size 必须是非空字符串")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device 必须是非空字符串")
        return cls(
            timestamp=_positive_number(value.get("timestamp"), "timestamp"),
            dataset_size=_positive_int(value.get("dataset_size"), "dataset_size"),
            epochs=_positive_int(value.get("epochs"), "epochs"),
            batch_size=_positive_int(value.get("batch_size"), "batch_size"),
            model_size=model_size.strip().lower(),
            device=device.strip().lower(),
            input_size=_positive_int(value.get("input_size"), "input_size"),
            total_seconds=_positive_number(
                value.get("total_seconds"),
                "total_seconds",
            ),
        )


class PerformanceHistoryStore:
    """Keep only valid records and replace the history file atomically."""

    def __init__(
        self,
        path: Path,
        max_records: int,
        logger: logging.Logger,
    ) -> None:
        self.path = path
        self.max_records = max_records
        self.logger = logger
        self._lock = threading.Lock()
        self.records: list[TrainingRunRecord] = []
        self.invalid_records = 0
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            raw_records = (
                payload.get("records")
                if isinstance(payload, dict)
                else payload
            )
            if not isinstance(raw_records, list):
                raise ValueError("历史文件 records 必须是列表")
            records = []
            for raw_record in raw_records:
                try:
                    records.append(TrainingRunRecord.from_mapping(raw_record))
                except ValueError as exc:
                    self.invalid_records += 1
                    self.logger.warning("忽略无效性能历史记录: %s", exc)
            self.records = records[-self.max_records :]
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            self.load_error = str(exc)
            self.logger.warning("加载性能历史失败: %s", exc)

    def append(self, record: TrainingRunRecord) -> None:
        with self._lock:
            records = [*self.records, record][-self.max_records :]
            payload = {
                "schema_version": _SCHEMA_VERSION,
                "updated_at": time.time(),
                "records": [asdict(item) for item in records],
            }
            content = json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            if not atomic_write(
                self.path,
                content + "\n",
                encoding="utf-8",
            ):
                raise OSError(f"性能历史原子写入失败: {self.path}")
            self.records = records

    def as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(record) for record in self.records]

    def statistics(self) -> dict[str, Any]:
        return {
            "valid_records": len(self.records),
            "invalid_records": self.invalid_records,
            "load_error": self.load_error,
            "history_file": str(self.path),
        }


__all__ = ["PerformanceHistoryStore", "TrainingRunRecord"]
