#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO 支持矩阵与运行证明报告工具。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

from yolov8.utils.yolo_family_adapter import build_yolo_support_matrix
from yolov8.utils.yolo_legacy_runtime import list_legacy_runtime_condition_snapshots

_CAPABILITY_NAMES = (
    "train",
    "validate",
    "predict",
    "track",
    "export",
    "report",
    "leaderboard",
    "ab_test",
    "release",
)
_CHECKLIST_CAPABILITY_NAMES = (
    "train",
    "validate",
    "predict",
    "track",
    "export",
    "ab_test",
    "release",
)
_YOLOV4_PLUS_FAMILIES = (
    "yolo26",
    "yolo12",
    "yolo11",
    "yolo10",
    "yolov9",
    "yolov8",
    "yolov7",
    "yolov6",
    "yolov5",
    "yolov4",
    "yolox",
    "yolor",
    "yolo_nas",
    "ppyoloe",
)
_LEGACY_CONDITION_FAMILIES = ("yolov6", "yolov7")
_TASK_ORDER = {
    "detect": 0,
    "segment": 1,
    "classify": 2,
    "pose": 3,
    "obb": 4,
    "track": 5,
}


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _support_status(enabled: bool) -> str:
    return "支持" if enabled else "灰置"


def _runtime_status(enabled: bool) -> str:
    return "已就绪" if enabled else "缺失"


def _profile_primary_reason(profile) -> str:
    for capability in _CAPABILITY_NAMES:
        if not profile.capability_enabled(capability):
            reason = str(profile.capability_reason(capability) or "").strip()
            if reason:
                return reason
    notes = list(getattr(profile, "notes", []) or [])
    return str(notes[0]).strip() if notes else ""


def _format_smoke_status(enabled: bool, detail: str = "") -> str:
    return f"通过{detail}" if enabled else "灰置"


def _sorted_profiles(profiles: Iterable[object]) -> list[object]:
    family_order = {family: idx for idx, family in enumerate(_YOLOV4_PLUS_FAMILIES)}
    return sorted(
        profiles,
        key=lambda item: (
            family_order.get(str(getattr(item, "family", "")).strip().lower(), 999),
            _TASK_ORDER.get(str(getattr(item, "task_type", "")).strip().lower(), 999),
            str(getattr(item, "version", "")),
        ),
    )


def _build_support_matrix_markdown(profiles: Iterable[object]) -> str:
    lines = [
        "| 家族 | 任务 | 训练 | 验证 | 推理 | 跟踪 | 导出 | 报告 | 排行 | A/B | 发布 | 说明 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for profile in _sorted_profiles(profiles):
        values = [
            str(getattr(profile, "version", "")),
            str(getattr(profile, "task_label", "")),
        ]
        values.extend(_support_status(profile.capability_enabled(name)) for name in _CAPABILITY_NAMES)
        values.append(_profile_primary_reason(profile) or "-")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _build_yolov4_plus_checklist_markdown(profiles: Iterable[object]) -> str:
    lines = [
        "| 家族 | 任务 | 训练 | 验证 | 推理 | 跟踪 | 导出 | A/B | 发布 | 当前说明 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for profile in _sorted_profiles(profiles):
        family = str(getattr(profile, "family", "")).strip().lower()
        if family not in _YOLOV4_PLUS_FAMILIES:
            continue
        values = [
            str(getattr(profile, "version", "")),
            str(getattr(profile, "task_label", "")),
        ]
        values.extend(_support_status(profile.capability_enabled(name)) for name in _CHECKLIST_CAPABILITY_NAMES)
        values.append(_profile_primary_reason(profile) or "-")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _build_legacy_runtime_condition_markdown(*, config=None) -> str:
    rows = list_legacy_runtime_condition_snapshots(
        config=config,
        families=_LEGACY_CONDITION_FAMILIES,
    )
    if not rows:
        return "当前没有检测到需要额外说明的 legacy runtime 条件。"

    lines = [
        "| 家族 | Runtime | 检测导出 | 图像分类 | 实例分割 | Runtime 根目录 | 当前说明 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.display_name,
                    _runtime_status(row.runtime_available),
                    _support_status(row.detect_export_enabled),
                    _support_status(row.classify_enabled),
                    _support_status(row.segment_enabled),
                    row.runtime_root or "-",
                    row.summary_reason,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _build_ecosystem_smoke_markdown(results: Iterable[object]) -> str:
    lines = [
        "| 家族 | 推理 | 跟踪 | 导出 | 运行说明 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in results:
        predict_detail = f"({getattr(item, 'predict_count', 0)})" if getattr(item, "predict_enabled", False) else ""
        track_ids = list(getattr(item, "track_ids", []) or [])
        track_detail = f"({len(track_ids)})" if getattr(item, "track_enabled", False) and track_ids else ""
        export_output_path = str(getattr(item, "export_output_path", "") or "").strip()
        export_detail = ""
        if getattr(item, "export_enabled", False):
            export_detail = f"({Path(export_output_path).name if export_output_path else getattr(item, 'export_format', '')})"

        detail_parts: list[str] = []
        if getattr(item, "predict_enabled", False):
            detail_parts.append(f"推理检测数 {getattr(item, 'predict_count', 0)}")
        elif getattr(item, "predict_reason", ""):
            detail_parts.append(f"推理：{getattr(item, 'predict_reason')}")

        if getattr(item, "track_enabled", False):
            if track_ids:
                detail_parts.append("跟踪 ID " + ", ".join(str(track_id) for track_id in track_ids))
            else:
                detail_parts.append("跟踪已执行，当前未返回轨迹 ID")
        elif getattr(item, "track_reason", ""):
            detail_parts.append(f"跟踪：{getattr(item, 'track_reason')}")

        if getattr(item, "export_enabled", False):
            detail_parts.append(
                f"导出产物 {Path(export_output_path).name if export_output_path else getattr(item, 'export_format', '')}"
            )
        elif getattr(item, "export_reason", ""):
            detail_parts.append(f"导出：{getattr(item, 'export_reason')}")

        lines.append(
            "| "
            + " | ".join(
                [
                    str(getattr(item, "display_name", "")),
                    _format_smoke_status(getattr(item, "predict_enabled", False), predict_detail),
                    _format_smoke_status(getattr(item, "track_enabled", False), track_detail),
                    _format_smoke_status(getattr(item, "export_enabled", False), export_detail),
                    "；".join(detail_parts) or "-",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def build_yolo_support_report_markdown(
    *,
    config=None,
    ecosystem_results: Iterable[object] | None = None,
    checked_at: datetime | None = None,
) -> str:
    profiles = list(build_yolo_support_matrix(config=config))
    enabled_count = sum(
        1 for profile in profiles for capability in _CAPABILITY_NAMES if profile.capability_enabled(capability)
    )
    total_count = len(profiles) * len(_CAPABILITY_NAMES)
    timestamp = (checked_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# YOLO 支持现状报告",
        "",
        f"- 生成时间：{timestamp}",
        f"- 家族/任务条目：{len(profiles)}",
        f"- 已开放能力：{enabled_count}/{total_count}",
        "",
        "## 当前机器 YOLOv4+ 支持清单",
        "",
        _build_yolov4_plus_checklist_markdown(profiles),
        "",
        "## YOLOv6 / YOLOv7 条件接通说明",
        "",
        _build_legacy_runtime_condition_markdown(config=config),
        "",
        "## 支持矩阵",
        "",
        _build_support_matrix_markdown(profiles),
        "",
        "## 外部生态能力 Smoke 台账",
        "",
    ]
    smoke_results = list(ecosystem_results or [])
    if smoke_results:
        lines.append(_build_ecosystem_smoke_markdown(smoke_results))
    else:
        lines.append("当前尚未执行外部生态能力 Smoke，可在健康中心或模型库手动触发后重新导出。")
    lines.append("")
    return "\n".join(lines)


def export_yolo_support_report(
    *,
    project_root: str | Path | None = None,
    config=None,
    ecosystem_results: Iterable[object] | None = None,
    checked_at: datetime | None = None,
) -> Path:
    root = _project_root(project_root)
    out_dir = root / "runs" / "reports" / "support"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = (checked_at or datetime.now()).strftime("%Y%m%d_%H%M%S")
    output_path = out_dir / f"yolo_support_{timestamp}.md"
    output_path.write_text(
        build_yolo_support_report_markdown(
            config=config,
            ecosystem_results=ecosystem_results,
            checked_at=checked_at,
        ),
        encoding="utf-8",
    )
    return output_path


__all__ = [
    "build_yolo_support_report_markdown",
    "export_yolo_support_report",
]
