"""Atomic baseline, report, history, and retrain-request persistence."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from yolov8.data.drift_config import DriftSettings
from yolov8.utils.common.file import atomic_write


logger = logging.getLogger(__name__)


class DriftStore:
    """Own all durable state written by the drift subsystem."""

    _history_lock = threading.Lock()
    _ticket_lock = threading.Lock()

    def __init__(self, settings: DriftSettings) -> None:
        self.settings = settings

    @staticmethod
    def _read_object(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"无法读取漂移状态文件 {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"漂移状态文件必须包含 JSON 对象: {path}")
        return payload

    @staticmethod
    def _write_object(path: Path, payload: dict[str, Any]) -> None:
        content = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        if not atomic_write(path, content + "\n", encoding="utf-8"):
            raise OSError(f"无法原子写入漂移状态文件: {path}")

    def save_baseline(
        self,
        payload: dict[str, Any],
        path: Path | None = None,
        *,
        overwrite: bool = False,
    ) -> Path:
        destination = (path or self.settings.baseline_file).expanduser().resolve()
        if destination.exists() and not overwrite:
            raise FileExistsError(f"漂移基线已存在: {destination}")
        self._write_object(destination, payload)
        return destination

    def load_baseline(self, path: Path | None = None) -> dict[str, Any]:
        source = (path or self.settings.baseline_file).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"漂移基线文件不存在: {source}")
        payload = self._read_object(source)
        if payload.get("schema_version") != 2:
            raise ValueError("漂移基线 schema_version 不受支持")
        if payload.get("feature_signature") != self.settings.feature_signature:
            raise ValueError("漂移基线特征签名与当前配置不一致，请重新建立基线")
        if payload.get("primary_metric") != self.settings.primary_metric:
            raise ValueError("漂移基线主指标与当前配置不一致，请重新建立基线")
        try:
            distribution = np.asarray(payload.get("distribution"), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("漂移基线分布不是有效数值数组") from exc
        if distribution.ndim != 1 or distribution.size != self.settings.bins * 4:
            raise ValueError("漂移基线分布维度无效")
        if not np.all(np.isfinite(distribution)) or np.any(distribution < 0.0):
            raise ValueError("漂移基线分布包含无效数值")
        if float(distribution.sum()) <= 0.0:
            raise ValueError("漂移基线分布总和必须大于 0")
        return payload

    def persist_comparison(
        self,
        payload: dict[str, Any],
        *,
        append_history: bool = True,
    ) -> Path:
        created_at = str(payload.get("created_at") or "")
        timestamp = "".join(char for char in created_at if char.isdigit())[:20]
        comparison_id = str(payload.get("comparison_id") or "drift")
        report_path = (
            (self.settings.report_dir / f"{timestamp}_{comparison_id}.json")
            .expanduser()
            .resolve()
        )
        payload["report_path"] = str(report_path)
        self._write_object(report_path, payload)
        if append_history:
            self._append_history(payload)
        return report_path

    def _append_history(self, payload: dict[str, Any]) -> None:
        path = self.settings.history_file.expanduser().resolve()
        source = payload.get("source_evidence", {})
        target = payload.get("target_evidence", {})
        compact_record = {
            "comparison_id": payload.get("comparison_id"),
            "created_at": payload.get("created_at"),
            "status": payload.get("status"),
            "level": payload.get("level"),
            "source": payload.get("source"),
            "target": payload.get("target"),
            "source_coverage": source.get("coverage")
            if isinstance(source, dict)
            else None,
            "target_coverage": target.get("coverage")
            if isinstance(target, dict)
            else None,
            "metrics": payload.get("metrics", {}),
            "primary_metric": payload.get("primary_metric"),
            "primary_value": payload.get("primary_value"),
            "warning_threshold": payload.get("warning_threshold"),
            "severe_threshold": payload.get("severe_threshold"),
            "threshold_source": payload.get("threshold_source"),
            "report_path": payload.get("report_path"),
            "alert": payload.get("alert", {}),
            "retrain": payload.get("retrain", {}),
        }
        with self._history_lock:
            records: list[dict[str, Any]] = []
            if path.is_file():
                try:
                    existing = self._read_object(path)
                    raw_records = existing.get("comparisons", [])
                    if isinstance(raw_records, list):
                        records = [
                            dict(item) for item in raw_records if isinstance(item, dict)
                        ]
                except ValueError as exc:
                    logger.warning("忽略损坏的漂移历史文件: %s", exc)
            records.append(compact_record)
            records = records[-self.settings.max_history_records :]
            self._write_object(
                path,
                {
                    "schema_version": 2,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "comparisons": records,
                },
            )

    def queue_retrain(self, request: dict[str, Any]) -> tuple[Path, bool]:
        path = self.settings.retrain_ticket_file.expanduser().resolve()
        with self._ticket_lock:
            if path.is_file():
                try:
                    existing = self._read_object(path)
                    if existing.get("status") == "pending":
                        return path, False
                except ValueError:
                    logger.warning("覆盖损坏的漂移重训请求: %s", path)
            self._write_object(path, request)
        return path, True


__all__ = ["DriftStore"]
