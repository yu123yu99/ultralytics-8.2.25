#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测结果导出工具 (InferenceExporter)

将每帧的推理统计数据（时间戳、FPS、目标数、类别分布）
导出为 CSV 或 JSON 文件，方便数据分析与审计。
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.config.config_utils   import GUIConfigManager
from yolov8.gui.widgets.gui_defaults import get_gui_default
from yolov8.utils.common.path     import get_path_helper

logger = logging.getLogger(__name__)

_EXPORTER_EXTENSION_KEYS = {
    "csv": "csv_extension",
    "json": "json_extension",
}


class InferenceExporter:
    """
    检测结果数据导出器。

    使用示例::

        exporter = InferenceExporter()
        exporter.record(stats_dict)      # 在推理回调中调用
        exporter.save_csv()              # 会话结束时调用
        exporter.save_json()
    """

    def __init__(self) -> None:
        self._config  = GUIConfigManager()
        self._records: list[dict[str, Any]] = []
        self._session_start = self._new_session_start()

    # ------------------------------------------------------------------
    # 数据积累
    # ------------------------------------------------------------------

    def record(self, stats: dict) -> None:
        """
        记录一帧推理统计。

        Args:
            stats: VideoThread 的 stats_updated 信号携带的字典，
                   期望字段: fps, count, class_counts, timestamp
        """
        row: dict[str, Any] = {
            "timestamp": stats.get("timestamp", datetime.now().isoformat()),
            "fps":       round(float(stats.get("fps", 0.0)), 2),
            "count":     int(stats.get("count", 0)),
        }
        # 展平类别分布
        class_counts: dict[str, int] = stats.get("class_counts", {})
        for cls_name, cnt in class_counts.items():
            row[f"class_{cls_name}"] = cnt

        self._records.append(row)

    @property
    def record_count(self) -> int:
        """Return the number of inference frames available for export."""
        return len(self._records)

    def clear(self) -> None:
        """清空已记录的数据（新推理会话开始时调用）。"""
        self._records.clear()
        self._session_start = self._new_session_start()

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------

    def save_csv(self, path: Path | None = None) -> Path:
        """
        将推理记录导出为 CSV 文件。

        Returns:
            实际保存的 Path。
        """
        out_path = self._default_path("csv") if path is None else self._with_default_extension(path, "csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        self._require_records()

        all_keys: list[str] = list(dict.fromkeys(k for row in self._records for k in row))
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._records)

        logger.info("InferenceExporter: 已导出 %d 帧到 %s", len(self._records), out_path)
        return out_path

    def save_json(self, path: Path | None = None) -> Path:
        """
        将推理记录导出为 JSON 文件。

        Returns:
            实际保存的 Path。
        """
        out_path = self._default_path("json") if path is None else self._with_default_extension(path, "json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._require_records()

        payload = {
            "session":  self._session_start,
            "frames":   len(self._records),
            "records":  self._records,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        logger.info("InferenceExporter: 已导出 %d 帧到 %s", len(self._records), out_path)
        return out_path

    # ------------------------------------------------------------------
    # 私有辅助
    # ------------------------------------------------------------------

    def _default_string(self, key: str) -> str:
        return str(get_gui_default(f"inference_exporter.{key}"))

    def _require_records(self) -> None:
        if self._records:
            return
        message = "没有可导出的推理记录"
        logger.warning("InferenceExporter: %s。", message)
        raise ValueError(message)

    def _new_session_start(self) -> str:
        return datetime.now().strftime(self._default_string("session_timestamp_format"))

    def _extension_for(self, export_format: str) -> str:
        extension = self._default_string(_EXPORTER_EXTENSION_KEYS[export_format])
        if extension and not extension.startswith("."):
            extension = f".{extension}"
        return extension

    def _with_default_extension(self, path: Path | str, export_format: str) -> Path:
        out_path = Path(path)
        return out_path if out_path.suffix else out_path.with_suffix(self._extension_for(export_format))

    def _default_path(self, export_format: str) -> Path:
        report_dir = get_path_helper().get_report_dir(create=True)
        return (
            report_dir
            / f"{self._default_string('file_prefix')}{self._session_start}{self._extension_for(export_format)}"
        )
