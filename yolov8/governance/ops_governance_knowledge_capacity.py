"""Ops governance capacity forecast implementations."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub_records import OpsCapacityForecastRecord
from yolov8.governance.ops_governance_ledger import _list_ops_ledger_sync_metrics_impl


def _generate_ops_capacity_forecast_impl(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
) -> OpsCapacityForecastRecord:
    root = _hub._get_project_root(project_root)
    ops_root = _hub._ops_center_dir(root)
    hot_bytes = 0
    cold_bytes = 0
    if ops_root.exists():
        for path in ops_root.rglob("*"):
            if not path.is_file():
                continue
            try:
                size = int(path.stat().st_size or 0)
            except OSError:
                continue
            try:
                relative = path.relative_to(ops_root)
            except ValueError:
                relative = path
            if relative.parts and relative.parts[0] in {"archive", "restored_layers"}:
                cold_bytes += size
            else:
                hot_bytes += size
    metrics = _list_ops_ledger_sync_metrics_impl(project_root=root, limit=100)
    dated_sizes: dict[str, int] = {}
    for item in metrics:
        label = str(item.finished_at or "")[:10]
        if label:
            dated_sizes[label] = max(dated_sizes.get(label, 0), int(item.db_size_bytes or 0))
    if len(dated_sizes) >= 2:
        ordered = sorted(dated_sizes.items())
        growth = max(ordered[-1][1] - ordered[0][1], 0)
        try:
            start_day = datetime.strptime(ordered[0][0], "%Y-%m-%d")
            end_day = datetime.strptime(ordered[-1][0], "%Y-%m-%d")
            span = max((end_day - start_day).days, 1)
        except ValueError:
            span = 1
        avg_daily = int(growth / span)
    else:
        avg_daily = int(max(hot_bytes, 1) / max(int(days or 30), 1))
    predicted = hot_bytes + avg_daily * 30
    risk_level = "低"
    retention = 45
    if predicted >= 5 * 1024 * 1024 * 1024:
        risk_level = "高"
        retention = 14
    elif predicted >= 1024 * 1024 * 1024:
        risk_level = "中"
        retention = 30
    maintenance_hour = 3
    suggestions = [
        f"建议热层保留 {retention} 天，超过后按月归档。",
        f"建议每天 {maintenance_hour}:00 左右执行 SQLite VACUUM 和冷数据索引检查。",
        "容量增长较快时，优先压缩报告、截图和历史 JSON 台账。",
    ]
    forecast_id = f"ops_capacity_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "capacity"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{forecast_id}.md"
    json_path = report_dir / f"{forecast_id}.json"
    summary = (
        f"ops_center 当前总量 {_hub._format_bytes(hot_bytes + cold_bytes)}，"
        f"预计 30 天后热层约 {_hub._format_bytes(predicted)}，风险 {risk_level}。"
    )
    lines = [
        "# ops_center 容量预测与保留策略推荐",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 热层体积：{_hub._format_bytes(hot_bytes)}",
        f"- 冷层体积：{_hub._format_bytes(cold_bytes)}",
        f"- 日均增长：{_hub._format_bytes(avg_daily)}",
        f"- 30 天预测：{_hub._format_bytes(predicted)}",
        f"- 推荐保留：{retention} 天",
        f"- 风险：{risk_level}",
        "",
        "## 建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsCapacityForecastRecord(
        forecast_id=forecast_id,
        generated_at=_hub._now_text(),
        days=int(days or 30),
        hot_bytes=hot_bytes,
        cold_bytes=cold_bytes,
        total_bytes=hot_bytes + cold_bytes,
        avg_daily_growth_bytes=avg_daily,
        predicted_30d_bytes=predicted,
        recommended_retention_days=retention,
        recommended_maintenance_hour=maintenance_hour,
        risk_level=risk_level,
        summary=summary,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "capacity_forecasts")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "capacity_forecasts", rows[:120])
    return record


def _list_ops_capacity_forecasts_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCapacityForecastRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "capacity_forecasts",
        OpsCapacityForecastRecord,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records
