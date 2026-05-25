#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型库页面的视觉常量与格式化辅助。"""
from __future__ import annotations

from datetime import datetime
from html import escape
import re

from yolov8.utils.model_artifacts import (
    ModelValidationRecord,
    UnifiedModelRecord,
    delete_unified_model,
    group_archived_model_records,
    list_supported_model_task_types,
    list_unified_models,
    model_task_type_to_label,
    normalize_model_tags,
    rank_model_validation_records,
    resolve_unified_model_dir,
    select_archived_model_cleanup_records,
    update_model_library_metadata,
    validation_record_primary_metric_value,
)

_BG = "#0A0E1A"
_CARD = "#101827"
_CARD_ALT = "#0F172A"
_BORDER = "#1E293B"
_CYAN = "#00E5FF"
_GREEN = "#10B981"
_YELLOW = "#F59E0B"
_RED = "#EF4444"
_TEXT = "#E5E7EB"
_MUTED = "#94A3B8"

PAGE_STYLE = f"""
QWidget {{
    background: {_BG};
    color: {_TEXT};
    font-family: "Microsoft YaHei";
}}
QFrame#Card {{
    background: {_CARD};
    border: 1px solid {_BORDER};
    border-radius: 10px;
}}
QLabel#PageTitle {{
    color: {_CYAN};
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 1px;
}}
QLabel#SectionTitle {{
    color: {_TEXT};
    font-size: 12px;
    font-weight: 700;
}}
QLabel#MutedText {{
    color: {_MUTED};
    font-size: 11px;
}}
QPushButton {{
    min-height: 28px;
    padding: 4px 12px;
    border-radius: 7px;
    font-weight: 700;
}}
QPushButton#BtnPrimary {{
    color: #031018;
    background: {_CYAN};
    border: 1px solid {_CYAN};
}}
QPushButton#BtnSecondary {{
    color: {_CYAN};
    background: {_CARD_ALT};
    border: 1px solid {_BORDER};
}}
QPushButton#BtnDanger {{
    color: #FCA5A5;
    background: {_CARD_ALT};
    border: 1px solid #7F1D1D;
}}
QPushButton:hover {{
    border-color: {_CYAN};
}}
QLineEdit, QComboBox {{
    min-height: 28px;
    padding: 3px 8px;
    background: {_CARD_ALT};
    color: {_TEXT};
    border: 1px solid {_BORDER};
    border-radius: 7px;
}}
QLineEdit:focus, QComboBox:focus {{
    border-color: {_CYAN};
}}
QTableWidget {{
    background: #080B14;
    color: {_TEXT};
    gridline-color: {_BORDER};
    border: 1px solid {_BORDER};
    selection-background-color: #123142;
    selection-color: {_TEXT};
}}
QHeaderView::section {{
    background: {_CARD_ALT};
    color: {_CYAN};
    border: 1px solid {_BORDER};
    padding: 6px;
    font-weight: 700;
}}
QTextEdit {{
    background: #080B14;
    color: {_MUTED};
    border: 1px solid {_BORDER};
    border-radius: 8px;
    font-family: Consolas, "Microsoft YaHei";
    font-size: 11px;
}}
"""

TASK_TYPE_FILTER_OPTIONS = [
    ("全部任务", "all"),
    ("未设置", "unset"),
]
TASK_TYPE_EDIT_OPTIONS = [("未设置", "")]
for _task_type in list_supported_model_task_types():
    _task_label = model_task_type_to_label(_task_type)
    TASK_TYPE_FILTER_OPTIONS.append((_task_label, _task_type))
    TASK_TYPE_EDIT_OPTIONS.append((_task_label, _task_type))

_KEYWORD_SPLIT_RE = re.compile(r"[,，\n]+")


def format_model_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def format_model_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def format_status_text(record: UnifiedModelRecord) -> str:
    return " / ".join(record.status_labels) if record.status_labels else "-"


def format_task_label(task_type: str) -> str:
    return model_task_type_to_label(task_type)


def format_validation_score(record: UnifiedModelRecord) -> str:
    if record.best_validation is None:
        return "-"
    label = str(record.best_validation.primary_metric_label or "mAP50")
    value = validation_record_primary_metric_value(record.best_validation)
    return f"{label}: {value:.4f}"


def format_validation_count(record: UnifiedModelRecord) -> str:
    return str(len(record.validation_history))


def format_validation_summary(record: UnifiedModelRecord) -> str:
    latest = record.latest_validation
    best = record.best_validation
    if latest is None or best is None:
        return "暂无验证记录"
    best_label = str(best.primary_metric_label or "mAP50")
    latest_label = str(latest.primary_metric_label or best_label)
    return (
        f"最佳{best_label}: {validation_record_primary_metric_value(best):.4f} | "
        f"最新{latest_label}: {validation_record_primary_metric_value(latest):.4f} | "
        f"Precision: {latest.precision:.4f} | Recall: {latest.recall:.4f}"
    )


def _format_metric_delta(value: float) -> str:
    return f"{value:+.4f}"


def _validation_dataset_text(record: ModelValidationRecord | None) -> str:
    if record is None:
        return "-"
    return record.dataset_path or "-"


def format_tags_text(tags: list[str]) -> str:
    return "、".join(tags) if tags else "-"


def format_tags_for_edit(tags: list[str]) -> str:
    return ", ".join(tags)


def parse_tags_text(text: str) -> list[str]:
    return normalize_model_tags(_KEYWORD_SPLIT_RE.sub(",", str(text or "")))


def collect_model_tags(records: list[UnifiedModelRecord]) -> list[str]:
    tags: set[str] = set()
    for record in records:
        for tag in record.tags:
            normalized = str(tag or "").strip()
            if normalized:
                tags.add(normalized)
    return sorted(tags, key=str.lower)


def build_model_detail(record: UnifiedModelRecord) -> str:
    validation_lines = [
        f"验证概览: {format_validation_summary(record)}",
        f"验证次数: {format_validation_count(record)}",
    ]
    if record.latest_validation is not None:
        validation_lines.extend(
            [
                f"最新验证时间: {record.latest_validation.checked_at}",
                f"最新验证数据集: {_validation_dataset_text(record.latest_validation)}",
            ]
        )
    return "\n".join(
        [
            f"模型名称: {record.name}",
            f"来源类型: {record.source_label}",
            f"任务类型: {format_task_label(record.task_type)}",
            f"当前状态: {format_status_text(record)}",
            f"模型标签: {format_tags_text(record.tags)}",
            f"备注说明: {record.note or '-'}",
            *validation_lines,
            f"文件大小: {format_model_size(record.size_bytes)}",
            f"更新时间: {format_model_time(record.modified_at)}",
            f"相对路径: {record.relative_path}",
            f"绝对路径: {record.absolute_path}",
        ]
    )


def _highlight_html(text: str, keyword: str) -> str:
    escaped_text = escape(str(text or ""))
    keyword = str(keyword or "").strip()
    if not keyword:
        return escaped_text
    escaped_keyword = escape(keyword)
    pattern = re.compile(re.escape(escaped_keyword), re.IGNORECASE)
    return pattern.sub(
        lambda match: (
            '<span style="background-color:#FACC15; color:#111827; '
            f'font-weight:800;">{match.group(0)}</span>'
        ),
        escaped_text,
    )


def build_model_detail_html(record: UnifiedModelRecord, keyword: str = "") -> str:
    rows = [
        ("模型名称", record.name),
        ("来源类型", record.source_label),
        ("任务类型", format_task_label(record.task_type)),
        ("当前状态", format_status_text(record)),
        ("模型标签", format_tags_text(record.tags)),
        ("备注说明", record.note or "-"),
        ("验证概览", format_validation_summary(record)),
        ("验证次数", format_validation_count(record)),
        ("最新验证时间", record.latest_validation.checked_at if record.latest_validation else "-"),
        ("最新验证数据集", _validation_dataset_text(record.latest_validation)),
        ("文件大小", format_model_size(record.size_bytes)),
        ("更新时间", format_model_time(record.modified_at)),
        ("相对路径", record.relative_path),
        ("绝对路径", record.absolute_path),
    ]
    body = "\n".join(
        (
            '<p style="margin:3px 0;">'
            f'<span style="color:#94A3B8;">{escape(label)}:</span> '
            f'<span style="color:#E5E7EB;">{_highlight_html(value, keyword)}</span>'
            "</p>"
        )
        for label, value in rows
    )
    return f'<div style="font-family: Consolas, Microsoft YaHei; font-size: 12px;">{body}</div>'


def build_model_compare_text(selected: UnifiedModelRecord, best: UnifiedModelRecord) -> str:
    selected_best = selected.best_validation
    best_record = best.best_validation
    if selected_best is None or best_record is None:
        return "当前模型或排行榜最佳模型缺少验证记录，暂时无法对比。"

    selected_label = str(selected_best.primary_metric_label or "mAP50")
    best_label = str(best_record.primary_metric_label or selected_label)
    selected_value = validation_record_primary_metric_value(selected_best)
    best_value = validation_record_primary_metric_value(best_record)
    return "\n".join(
        [
            "模型验证一键对比",
            "",
            f"当前模型: {selected.name}",
            f"排行榜最佳: {best.name}",
            f"当前模型最佳{selected_label}: {selected_value:.4f}",
            f"排行榜最佳{best_label}: {best_value:.4f}",
            f"{selected_label} 差值: {_format_metric_delta(selected_value - best_value)}",
            f"mAP50-95 差值: {_format_metric_delta(selected_best.map5095 - best_record.map5095)}",
            f"Precision 差值: {_format_metric_delta(selected_best.precision - best_record.precision)}",
            f"Recall 差值: {_format_metric_delta(selected_best.recall - best_record.recall)}",
            "",
            f"当前模型验证数据集: {_validation_dataset_text(selected_best)}",
            f"排行榜最佳验证数据集: {_validation_dataset_text(best_record)}",
            f"当前模型验证时间: {selected_best.checked_at}",
            f"排行榜最佳验证时间: {best_record.checked_at}",
            "",
            "建议: 先确认两次验证是否使用同一数据集与同一任务口径，再决定是否切换默认模型。",
        ]
    )


def source_to_color(source_kind: str) -> str:
    return {
        "archived_training": _GREEN,
        "base_model": _CYAN,
        "manual": _YELLOW,
    }.get(source_kind, _MUTED)


__all__ = [
    "PAGE_STYLE",
    "TASK_TYPE_EDIT_OPTIONS",
    "TASK_TYPE_FILTER_OPTIONS",
    "ModelValidationRecord",
    "UnifiedModelRecord",
    "build_model_compare_text",
    "build_model_detail",
    "build_model_detail_html",
    "collect_model_tags",
    "delete_unified_model",
    "format_model_size",
    "format_model_time",
    "format_status_text",
    "format_tags_for_edit",
    "format_tags_text",
    "format_task_label",
    "format_validation_count",
    "format_validation_score",
    "format_validation_summary",
    "group_archived_model_records",
    "list_unified_models",
    "parse_tags_text",
    "rank_model_validation_records",
    "resolve_unified_model_dir",
    "select_archived_model_cleanup_records",
    "source_to_color",
    "update_model_library_metadata",
    "validation_record_primary_metric_value",
]
