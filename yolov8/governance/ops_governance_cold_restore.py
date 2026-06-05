"""Cold data restore helpers for ops governance."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from yolov8.utils.ops_feature_hub_records import (
    OpsCenterColdRestorePreview,
    OpsCenterColdRestoreRecord,
)


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _default_archive_query(**kwargs: Any) -> list[dict[str, Any]]:
    from yolov8.governance.ops_governance import _query_ops_center_cold_archive_impl

    return _query_ops_center_cold_archive_impl(**kwargs)


def _preview_ops_center_cold_restore_impl(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    month: str = "",
    limit: int = 20,
    archive_query: Callable[..., list[dict[str, Any]]] | None = None,
) -> OpsCenterColdRestorePreview:
    root = _hub._get_project_root(project_root)
    query_archive = archive_query or _default_archive_query
    rows = query_archive(project_root=root, keyword=keyword, month=month, limit=limit)
    preview_id = f"ops_cold_restore_preview_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    restore_dir = _hub._ops_center_dir(root) / "restored_layers" / preview_id
    warnings = [
        "恢复只会写入临时查看区，不会覆盖当前热层在线文件。",
        "如需正式恢复，请先人工核对文件内容和时间范围。",
    ]
    report_dir = _hub._ops_center_dir(root) / "governance" / "cold_restore"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{preview_id}.md"
    summary = f"命中 {len(rows)} 个冷数据文件，准备恢复到 {restore_dir}。"
    lines = [
        "# 冷数据恢复预览",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 关键字：{keyword or '-'}",
        f"- 月份：{month or '-'}",
        f"- 命中文件：{len(rows)}",
        f"- 临时查看区：{restore_dir}",
        "",
        "## 文件清单",
    ]
    lines.extend(
        [f"- {item.get('path', '-')} | {item.get('month', '-')} | {item.get('archive_path', '-')}" for item in rows]
        or ["- 暂无命中冷数据。"]
    )
    lines.extend(["", "## 注意事项", *[f"- {item}" for item in warnings]])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    preview = OpsCenterColdRestorePreview(
        preview_id=preview_id,
        generated_at=_hub._now_text(),
        keyword=str(keyword or "").strip(),
        month=str(month or "").strip(),
        restore_dir=str(restore_dir),
        item_count=len(rows),
        items=rows,
        warnings=warnings,
        summary=summary,
        markdown_path=str(markdown_path),
    )
    rows_payload = _hub._read_list_payload(_hub._ops_governance_path(root), "cold_restore_previews")
    rows_payload.insert(0, asdict(preview))
    _hub._write_list_payload(_hub._ops_governance_path(root), "cold_restore_previews", rows_payload[:80])
    return preview


def _list_ops_center_cold_restore_previews_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterColdRestorePreview]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "cold_restore_previews",
        OpsCenterColdRestorePreview,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _execute_ops_center_cold_restore_impl(
    *,
    project_root: str | Path | None = None,
    preview_id: str = "",
    keyword: str = "",
    month: str = "",
    limit: int = 20,
    archive_query: Callable[..., list[dict[str, Any]]] | None = None,
) -> OpsCenterColdRestoreRecord:
    root = _hub._get_project_root(project_root)
    preview = next(
        (item for item in _list_ops_center_cold_restore_previews_impl(project_root=root) if item.preview_id == preview_id),
        None,
    )
    if preview is None:
        preview = _preview_ops_center_cold_restore_impl(
            project_root=root,
            keyword=keyword,
            month=month,
            limit=limit,
            archive_query=archive_query,
        )
    restore_id = f"ops_cold_restore_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    restore_dir = _hub._ops_center_dir(root) / "restored_layers" / restore_id
    restore_dir.mkdir(parents=True, exist_ok=True)
    restored = 0
    skipped = 0
    restored_items: list[dict[str, Any]] = []
    for item in preview.items:
        source = Path(str(item.get("archive_path", "") or ""))
        if not source.is_file():
            skipped += 1
            continue
        relative = Path(str(item.get("path", source.name) or source.name))
        target = restore_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target = target.with_name(f"{target.stem}_{restored + 1}{target.suffix}")
        shutil.copy2(source, target)
        restored += 1
        restored_item = dict(item)
        restored_item["restored_path"] = str(target)
        restored_items.append(restored_item)
    markdown_path = restore_dir / "冷数据恢复报告.md"
    json_path = restore_dir / "冷数据恢复报告.json"
    summary = f"已恢复 {restored} 个冷数据文件到临时查看区，跳过 {skipped} 个不可用文件。"
    lines = [
        "# 冷数据恢复执行报告",
        "",
        f"- 执行时间：{_hub._now_text()}",
        f"- 预览编号：{preview.preview_id}",
        f"- 恢复目录：{restore_dir}",
        f"- 摘要：{summary}",
        "",
        "## 恢复文件",
    ]
    lines.extend(
        [f"- {item.get('path', '-')} -> {item.get('restored_path', '-')}" for item in restored_items]
        or ["- 暂无文件被恢复。"]
    )
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsCenterColdRestoreRecord(
        restore_id=restore_id,
        restored_at=_hub._now_text(),
        preview_id=preview.preview_id,
        restore_dir=str(restore_dir),
        restored_file_count=restored,
        skipped_file_count=skipped,
        summary=summary,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        items=restored_items,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "cold_restore_records")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "cold_restore_records", rows[:120])
    return record


def _list_ops_center_cold_restore_records_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCenterColdRestoreRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "cold_restore_records",
        OpsCenterColdRestoreRecord,
    )
    records = sorted(records, key=lambda item: item.restored_at, reverse=True)
    return records[:limit] if limit else records
