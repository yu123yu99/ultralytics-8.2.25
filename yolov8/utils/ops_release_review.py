"""模型发布效果复盘能力。"""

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


def build_model_release_effect_review_v2(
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
        raise ValueError("未找到可复盘的模型发布记录")

    samples = list(hub.list_stability_samples(project_root=root) or [])
    release_time = compat._parse_time(str(getattr(release, "released_at", "") or "")) or datetime.min
    before_samples = [
        item
        for item in samples
        if (compat._parse_time(str(getattr(item, "sampled_at", "") or "")) or datetime.min) <= release_time
    ]
    after_samples = [
        item
        for item in samples
        if (compat._parse_time(str(getattr(item, "sampled_at", "") or "")) or datetime.min) > release_time
    ]
    before_fps = round(sum(float(getattr(item, "fps", 0.0) or 0.0) for item in before_samples) / len(before_samples), 2) if before_samples else 0.0
    after_fps = round(sum(float(getattr(item, "fps", 0.0) or 0.0) for item in after_samples) / len(after_samples), 2) if after_samples else 0.0
    fps_delta = round(after_fps - before_fps, 2)

    quality_records = list(hub.list_dataset_quality_rankings(project_root=root) or [])
    snapshots = list(hub.list_dataset_version_snapshots(project_root=root) or [])
    tickets = list(hub.list_alert_tickets(project_root=root) or [])
    alert_delta = len(tickets)
    risk_score = max(0.0, 50.0 - fps_delta * 2 + alert_delta * 3)
    verdict = "建议保留" if fps_delta >= 0 and alert_delta <= 3 else "建议回滚"
    keep_recommendation = "继续观察" if verdict == "建议保留" else "建议回滚到上一稳定版本"

    before_after_rows = [
        {"metric": "发布前 FPS", "value": before_fps},
        {"metric": "发布后 FPS", "value": after_fps},
        {"metric": "FPS 变化", "value": fps_delta},
        {"metric": "告警数量", "value": alert_delta},
    ]
    dataset_rows = [
        {
            "dataset_key": str(getattr(item, "dataset_key", "") or getattr(item, "dataset_name", "") or ""),
            "score": float(getattr(item, "score", 0.0) or 0.0),
            "sample_count": int(getattr(item, "sample_count", 0) or 0),
        }
        for item in quality_records[:5]
    ]
    if not dataset_rows:
        for item in snapshots[:5]:
            dataset_rows.append(
                {
                    "dataset_key": str(getattr(item, "dataset_key", "") or getattr(item, "dataset_name", "") or ""),
                    "score": float(getattr(item, "quality_score", 0.0) or 0.0),
                    "sample_count": int(getattr(item, "sample_count", 0) or 0),
                }
            )
    camera_rows = [
        {"camera_id": str(getattr(item, "camera_id", "") or ""), "fps": float(getattr(item, "fps", 0.0) or 0.0)}
        for item in after_samples[:10]
    ]
    class_rows: list[dict[str, Any]] = []
    suggestions = [
        "结合告警工单与稳定性采样继续观察发布窗口。",
        "若后续 FPS 继续下降或告警升高，建议触发回滚审批。",
    ]

    report_id = f"ops_release_effect_v2_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = compat._ops_center_dir(root) / "release_effect_reviews"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    html_path = report_dir / f"{report_id}.html"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 模型发布效果复盘报告",
        "",
        f"- 发布记录：{release.release_id}",
        f"- 模型：{getattr(release, 'model_path', '') or '-'}",
        f"- 结论：{verdict}",
        f"- 保留建议：{keep_recommendation}",
        "",
        "## 关键指标",
        *[f"- {row['metric']}：{row['value']}" for row in before_after_rows],
        "",
        "## 数据集质量",
        *(
            [f"- {row['dataset_key']}：质量分 {row['score']:.1f}，样本数 {row['sample_count']}" for row in dataset_rows]
            if dataset_rows
            else ["- 暂无数据集质量记录"]
        ),
        "",
        "## 建议",
        *[f"- {item}" for item in suggestions],
        "",
    ]
    markdown_text = "\n".join(lines)
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text("<html><body><pre>" + markdown_text + "</pre></body></html>", encoding="utf-8")
    report = hub.ModelReleaseEffectReviewV2Report(
        report_id=report_id,
        generated_at=compat._now_text(),
        release_id=str(release.release_id),
        model_path=str(getattr(release, "model_path", "") or ""),
        verdict=verdict,
        keep_recommendation=keep_recommendation,
        fps_delta=fps_delta,
        alert_delta=alert_delta,
        risk_score=float(risk_score),
        before_after_rows=before_after_rows,
        camera_rows=camera_rows,
        class_rows=class_rows,
        dataset_rows=dataset_rows,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        json_path=str(json_path),
    )
    json_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rows = compat._read_list_payload(compat._ops_governance_path(root), "model_release_effect_review_v2_reports")
    rows.insert(0, asdict(report))
    compat._write_list_payload(compat._ops_governance_path(root), "model_release_effect_review_v2_reports", rows[:120])
    return report


def list_model_release_effect_review_v2_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[Any]:
    hub = _hub()
    compat = _compat()
    records = compat._list_records_from_index(
        compat._ops_governance_path(project_root),
        "model_release_effect_review_v2_reports",
        hub.ModelReleaseEffectReviewV2Report,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = [
    "build_model_release_effect_review_v2",
    "list_model_release_effect_review_v2_reports",
]
