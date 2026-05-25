"""多站点发布效果对比能力。"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _hub() -> Any:
    import yolov8.utils.ops_feature_hub as hub

    return hub


def _compat() -> Any:
    import yolov8.utils.ops_feature_hub_compat as compat

    return compat


def build_multi_site_effect_comparison_report(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
) -> Any:
    hub = _hub()
    compat = _compat()
    root = compat._get_project_root(project_root)
    releases = list(hub.list_model_release_records(project_root=root) or [])
    release = next((item for item in releases if item.release_id == release_id), None) if release_id else (releases[0] if releases else None)
    if release is None:
        raise ValueError("未找到可对比的模型发布记录")

    correlation = hub.build_model_data_runtime_correlation_report(project_root=root, release_id=release.release_id)
    release_time = compat._parse_time(str(getattr(release, "released_at", "") or "")) or datetime.min

    snapshots = list(hub.list_multi_site_health_snapshots(project_root=root) or [])
    grouped_snapshots: dict[str, list[Any]] = {}
    for item in snapshots:
        site_key = str(getattr(item, "site_id", "") or getattr(item, "site_name", "") or "")
        grouped_snapshots.setdefault(site_key, []).append(item)

    rows: list[Any] = []
    improved_sites = 0
    regressed_sites = 0
    for site_key, site_items in grouped_snapshots.items():
        before_items = [
            item
            for item in site_items
            if (compat._parse_time(str(getattr(item, "recorded_at", "") or "")) or datetime.min) <= release_time
        ]
        after_items = [
            item
            for item in site_items
            if (compat._parse_time(str(getattr(item, "recorded_at", "") or "")) or datetime.min) > release_time
        ]
        before = sorted(before_items, key=lambda item: compat._parse_time(str(getattr(item, "recorded_at", "") or "")) or datetime.min)[-1] if before_items else None
        after = sorted(after_items, key=lambda item: compat._parse_time(str(getattr(item, "recorded_at", "") or "")) or datetime.min)[0] if after_items else None
        if before is None and after is None:
            continue

        before_risk = float(getattr(before, "risk_score", 0.0) or 0.0) if before else 0.0
        after_risk = float(getattr(after, "risk_score", 0.0) or 0.0) if after else before_risk
        before_alerts = int(getattr(before, "alert_total", 0) or 0) if before else 0
        after_alerts = int(getattr(after, "alert_total", 0) or 0) if after else before_alerts
        risk_delta = round(after_risk - before_risk, 2)
        alert_delta = after_alerts - before_alerts
        if risk_delta < 0 or alert_delta < 0:
            improved_sites += 1
        elif risk_delta > 0 or alert_delta > 0:
            regressed_sites += 1

        rows.append(
            hub.MultiSiteEffectComparisonRow(
                site_id=site_key,
                site_name=str(getattr(after or before, "site_name", "") or site_key),
                group_name=str(getattr(after or before, "group_name", "") or ""),
                before_risk=before_risk,
                after_risk=after_risk,
                risk_delta=risk_delta,
                before_alerts=before_alerts,
                after_alerts=after_alerts,
                alert_delta=alert_delta,
                release_model=str(getattr(release, "model_path", "") or ""),
                dataset_name=str(getattr(correlation, "dataset_name", "") or ""),
                verdict="改善" if risk_delta < 0 or alert_delta < 0 else ("回退" if risk_delta > 0 or alert_delta > 0 else "持平"),
            )
        )

    tickets = list(hub.list_alert_tickets(project_root=root) or [])
    camera_map: dict[str, dict[str, Any]] = {}
    class_map: dict[str, dict[str, Any]] = {}
    for ticket in tickets:
        created = compat._parse_time(str(getattr(ticket, "created_at", "") or "")) or datetime.min
        bucket = "before" if created <= release_time else "after"
        camera_id = str(getattr(ticket, "camera_id", "") or "-")
        category = str(getattr(ticket, "category", "") or "未分类")
        camera_entry = camera_map.setdefault(camera_id, {"camera_id": camera_id, "before_count": 0, "after_count": 0, "delta": 0})
        camera_entry[f"{bucket}_count"] += 1
        camera_entry["delta"] = camera_entry["after_count"] - camera_entry["before_count"]
        class_entry = class_map.setdefault(category, {"category": category, "before_count": 0, "after_count": 0, "delta": 0})
        class_entry[f"{bucket}_count"] += 1
        class_entry["delta"] = class_entry["after_count"] - class_entry["before_count"]

    policies = list(hub.list_camera_inference_policies(project_root=root) or [])
    model_diffs = [
        {
            "camera_id": str(getattr(item, "camera_id", "") or ""),
            "camera_label": str(getattr(item, "camera_label", "") or ""),
            "model_path": str(getattr(item, "model_path", "") or ""),
            "confidence": float(getattr(item, "confidence", 0.0) or 0.0),
            "enabled": bool(getattr(item, "enabled", False)),
        }
        for item in policies
    ]
    roi_rule_rows = [
        {
            "camera_id": str(getattr(item, "camera_id", "") or ""),
            "camera_label": str(getattr(item, "camera_label", "") or ""),
            "roi": str(getattr(item, "roi", "") or ""),
            "alert_rule": str(getattr(item, "alert_rule", "") or ""),
        }
        for item in policies
    ]

    report_id = f"multi_site_effect_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = compat._ops_center_dir(root) / "governance" / "multi_site_effect_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    html_path = report_dir / f"{report_id}.html"
    pdf_path = report_dir / f"{report_id}.pdf"
    json_path = report_dir / f"{report_id}.json"
    suggestions = list(getattr(correlation, "suggestions", []) or []) or ["建议继续观察发布后的站点变化趋势。"]

    site_lines = [
        f"- {row.site_name}：风险 {row.before_risk:.1f} -> {row.after_risk:.1f}，告警 {row.before_alerts} -> {row.after_alerts}"
        for row in rows
    ] or ["- 暂无站点变化数据"]
    camera_lines = [
        f"- {item['camera_id']}：发布前 {item['before_count']} 条，发布后 {item['after_count']} 条，变化 {item['delta']:+d}"
        for item in camera_map.values()
    ] or ["- 暂无摄像头变化数据"]
    class_lines = [
        f"- {item['category']}：发布前 {item['before_count']} 条，发布后 {item['after_count']} 条，变化 {item['delta']:+d}"
        for item in class_map.values()
    ] or ["- 暂无类别变化数据"]
    roi_lines = [
        f"- {item['camera_id']} / {item['camera_label'] or '-'}：ROI={item['roi'] or '-'}，规则={item['alert_rule'] or '-'}"
        for item in roi_rule_rows
    ] or ["- 暂无 ROI/规则数据"]

    lines = [
        "# 多站点效果对比报告",
        "",
        f"- 发布编号：{release.release_id}",
        f"- 模型：{getattr(release, 'model_path', '') or '-'}",
        f"- 结论：{getattr(correlation, 'verdict', '') or '暂无结论'}",
        "",
        "## 站点变化概览",
        *site_lines,
        "",
        "## 摄像头级变化",
        *camera_lines,
        "",
        "## 类别级变化",
        *class_lines,
        "",
        "## ROI/规则复盘",
        *roi_lines,
        "",
        "## 建议",
        *[f"- {item}" for item in suggestions],
        "",
    ]
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(compat._html_from_markdown(markdown_text, "多站点效果对比报告"), encoding="utf-8")
    compat._write_pdf_report(pdf_path, "多站点效果对比报告", [line for line in markdown_text.splitlines() if line.strip()])

    report = hub.MultiSiteEffectComparisonReport(
        report_id=report_id,
        generated_at=compat._now_text(),
        release_id=str(release.release_id),
        model_path=str(getattr(release, "model_path", "") or ""),
        dataset_snapshot_id=str(getattr(correlation, "dataset_snapshot_id", "") or ""),
        dataset_name=str(getattr(correlation, "dataset_name", "") or ""),
        before_fps=float(getattr(correlation, "before_fps", 0.0) or 0.0),
        after_fps=float(getattr(correlation, "after_fps", 0.0) or 0.0),
        fps_delta=round(float(getattr(correlation, "after_fps", 0.0) or 0.0) - float(getattr(correlation, "before_fps", 0.0) or 0.0), 2),
        improved_sites=improved_sites,
        regressed_sites=regressed_sites,
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        verdict=str(getattr(correlation, "verdict", "") or "暂无结论"),
        suggestions=suggestions,
        rows=rows,
        camera_rows=list(camera_map.values()),
        class_deltas=list(class_map.values()),
        model_diffs=model_diffs,
        roi_rule_rows=roi_rule_rows,
    )
    json_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    stored_rows = compat._read_list_payload(compat._ops_governance_path(root), "multi_site_effect_comparison_reports")
    stored_rows.insert(0, asdict(report))
    compat._write_list_payload(compat._ops_governance_path(root), "multi_site_effect_comparison_reports", stored_rows[:120])
    return report


def list_multi_site_effect_comparison_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[Any]:
    hub = _hub()
    compat = _compat()
    records = compat._list_records_from_index(
        compat._ops_governance_path(project_root),
        "multi_site_effect_comparison_reports",
        hub.MultiSiteEffectComparisonReport,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = [
    "build_multi_site_effect_comparison_report",
    "list_multi_site_effect_comparison_reports",
]
