"""Dataset quality leaderboard and production-review report helpers."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    DatasetQualityRecord,
    Path,
    ProductionReviewReport,
    _IMG_EXTS,
    _QUALITY_FILE,
    _first_present,
    _get_project_root,
    _issue_count,
    _normalize_path_text,
    _now_text,
    _read_json,
    _sha1_text,
    _to_float,
    _to_int,
    _write_json,
    asdict,
    csv,
    datetime,
    json,
)

__all__ = [
    "resolve_dataset_quality_leaderboard_path",
    "record_dataset_quality_result",
    "list_dataset_quality_rankings",
    "build_production_review_timeline",
    "export_production_review_report",
]

_COMPAT_NAMES = (
    "Any",
    "DatasetQualityRecord",
    "Path",
    "ProductionReviewReport",
    "_IMG_EXTS",
    "_QUALITY_FILE",
    "_first_present",
    "_get_project_root",
    "_issue_count",
    "_normalize_path_text",
    "_now_text",
    "_read_json",
    "_sha1_text",
    "_to_float",
    "_to_int",
    "_write_json",
    "asdict",
    "csv",
    "datetime",
    "json",
)

def _quality_dir(project_root: str | Path | None = None) -> Path:
    return _get_project_root(project_root) / "runs" / "reports" / "dataset_quality"

def resolve_dataset_quality_leaderboard_path(
    *,
    project_root: str | Path | None = None,
) -> Path:
    """返回数据集质量排行榜 JSON 文件路径。"""
    return _quality_dir(project_root) / _QUALITY_FILE

def _count_images(directory: str | Path) -> int:
    path = Path(directory)
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in _IMG_EXTS)

def _count_labels(directory: str | Path) -> int:
    path = Path(directory)
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*.txt") if item.is_file())

def _normalize_class_distribution(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    normalized: dict[str, int] = {}
    for key, raw in value.items():
        count = _to_int(raw)
        if count > 0:
            normalized[str(key)] = count
    return normalized

def _derive_long_tail_classes(distribution: dict[str, int]) -> list[str]:
    if not distribution:
        return []
    max_count = max(distribution.values())
    threshold = max(1, int(max_count * 0.1))
    return [name for name, count in sorted(distribution.items()) if count <= threshold]

def record_dataset_quality_result(
    image_dir: str | Path,
    label_dir: str | Path,
    result: dict[str, Any],
    *,
    project_root: str | Path | None = None,
    checked_at: datetime | None = None,
) -> DatasetQualityRecord:
    """记录一次数据集质量检查结果，并维护质量排行榜。"""
    root = _get_project_root(project_root)
    checked = _now_text(checked_at)
    image_text = str(image_dir or "")
    label_text = str(label_dir or "")
    dataset_key = _sha1_text(_normalize_path_text(Path(image_text).resolve() if image_text else image_text))[:16]
    errors = len(result.get("errors", []) or [])
    warnings = len(result.get("warnings", []) or [])
    distribution = _normalize_class_distribution(
        result.get("class_distribution")
        or result.get("class_counts")
        or result.get("distribution")
        or {}
    )
    long_tail = list(result.get("long_tail_classes") or []) or _derive_long_tail_classes(distribution)
    score = _to_float(result.get("overall_score", result.get("score", 100.0 - errors * 5 - warnings * 2)))

    record = DatasetQualityRecord(
        dataset_key=dataset_key,
        image_dir=image_text,
        label_dir=label_text,
        checked_at=checked,
        score=max(min(score, 100.0), 0.0),
        sample_count=_to_int(
            _first_present(result, ("sample_count", "total_images", "image_count"), None),
            default=_count_images(image_text),
        ),
        label_count=_to_int(
            _first_present(result, ("label_count", "total_labels"), None),
            default=_count_labels(label_text),
        ),
        class_distribution=distribution,
        bad_images=_issue_count(_first_present(result, ("bad_images", "corrupt_images", "invalid_images"), [])),
        empty_labels=_issue_count(_first_present(result, ("empty_labels", "empty_label_files"), [])),
        out_of_bounds_labels=_issue_count(_first_present(result, ("out_of_bounds_labels", "invalid_boxes"), [])),
        long_tail_classes=[str(item) for item in long_tail],
        errors=errors,
        warnings=warnings,
        recommendations=[str(item) for item in (result.get("recommendations", []) or [])],
    )

    leaderboard_path = _quality_dir(root) / _QUALITY_FILE
    payload = _read_json(leaderboard_path, {"datasets": {}})
    datasets = payload.setdefault("datasets", {})
    previous = datasets.get(dataset_key, {}) if isinstance(datasets, dict) else {}
    history = list(previous.get("history", []) or []) if isinstance(previous, dict) else []
    history.insert(0, {
        "checked_at": checked,
        "score": record.score,
        "errors": record.errors,
        "warnings": record.warnings,
        "sample_count": record.sample_count,
    })
    record.history = history[:20]
    datasets[dataset_key] = asdict(record)
    payload["updated_at"] = checked
    _write_json(leaderboard_path, payload)
    return record

def list_dataset_quality_rankings(
    *,
    project_root: str | Path | None = None,
) -> list[DatasetQualityRecord]:
    """读取数据集质量排行榜。"""
    payload = _read_json(_quality_dir(project_root) / _QUALITY_FILE, {"datasets": {}})
    records: list[DatasetQualityRecord] = []
    for item in (payload.get("datasets", {}) or {}).values():
        if not isinstance(item, dict):
            continue
        try:
            records.append(DatasetQualityRecord(**item))
        except TypeError:
            continue
    return sorted(records, key=lambda item: (-item.score, -item.sample_count, item.image_dir.lower()))

def _parse_jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value in (None, ""):
        return {}
    try:
        return json.loads(str(value))
    except Exception:
        return value

def _event_text_matches(event: dict[str, Any], keyword: str) -> bool:
    if not keyword:
        return True
    needle = keyword.lower()
    return needle in json.dumps(event, ensure_ascii=False).lower()

def build_production_review_timeline(
    start_ts: float,
    end_ts: float,
    *,
    protocol: str | None = None,
    camera: str | None = None,
    class_name: str | None = None,
    audit_logger=None,
) -> list[dict[str, Any]]:
    """把检测、告警、截图/录像和协议操作串成生产复盘时间线。"""
    if audit_logger is None:
        from yolov8.core.audit_logger import AuditLogger

        audit_logger = AuditLogger.instance()

    alerts = audit_logger.query_alerts(start_ts, end_ts)
    detections = audit_logger.query_detections(start_ts, end_ts)
    ops = audit_logger.query_protocol_ops(start_ts, end_ts, protocol=protocol)

    events: list[dict[str, Any]] = []
    for row in alerts:
        event = {
            "time": datetime.fromtimestamp(row.get("triggered_at", 0)).strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": row.get("triggered_at", 0),
            "type": "报警",
            "camera": row.get("camera", ""),
            "model": row.get("model", ""),
            "category": row.get("matched_classes", ""),
            "summary": f"{row.get('rule_name', '')} 命中 {row.get('matched_count', 0)} 次",
            "evidence": row.get("clip_path", "") or row.get("screenshot_path", ""),
            "raw": row,
        }
        if _event_text_matches(event, camera or "") and _event_text_matches(event, class_name or ""):
            events.append(event)

    for row in detections:
        class_summary = _parse_jsonish(row.get("class_summary", ""))
        event = {
            "time": datetime.fromtimestamp(row.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": row.get("ts", 0),
            "type": "检测",
            "camera": row.get("camera", ""),
            "model": row.get("model", ""),
            "category": class_summary,
            "summary": f"检测到 {row.get('total_objects', 0)} 个目标，耗时 {row.get('inference_ms', 0):.1f} ms",
            "evidence": row.get("screenshot_path", ""),
            "raw": row,
        }
        if _event_text_matches(event, camera or "") and _event_text_matches(event, class_name or ""):
            events.append(event)

    for row in ops:
        event = {
            "time": datetime.fromtimestamp(row.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": row.get("ts", 0),
            "type": "协议",
            "camera": "",
            "model": "",
            "category": row.get("protocol", ""),
            "summary": f"{row.get('protocol', '')} {row.get('operation', '')} -> {row.get('target', '')}",
            "evidence": "",
            "raw": row,
        }
        if _event_text_matches(event, camera or "") and _event_text_matches(event, class_name or ""):
            events.append(event)

    return sorted(events, key=lambda item: float(item.get("timestamp", 0)))

def export_production_review_report(
    start_ts: float,
    end_ts: float,
    *,
    protocol: str | None = None,
    camera: str | None = None,
    class_name: str | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    audit_logger=None,
) -> ProductionReviewReport:
    """导出生产运行记录与告警复盘报告。"""
    root = _get_project_root(project_root)
    events = build_production_review_timeline(
        start_ts,
        end_ts,
        protocol=protocol,
        camera=camera,
        class_name=class_name,
        audit_logger=audit_logger,
    )
    report_dir = Path(output_dir) if output_dir else root / "runs" / "reports" / "production_review"
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = f"production_review_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    md_path = report_dir / f"{stem}.md"
    csv_path = report_dir / f"{stem}.csv"
    json_path = report_dir / f"{stem}.json"

    lines = [
        "# 生产运行记录与告警复盘",
        "",
        f"- 查询开始：{datetime.fromtimestamp(start_ts).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 查询结束：{datetime.fromtimestamp(end_ts).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 协议过滤：{protocol or '全部'}",
        f"- 摄像头过滤：{camera or '全部'}",
        f"- 类别过滤：{class_name or '全部'}",
        f"- 事件总数：{len(events)}",
        "",
        "## 时间线",
        "",
    ]
    if events:
        for event in events:
            evidence = f"，证据：{event['evidence']}" if event.get("evidence") else ""
            lines.append(f"- {event['time']} [{event['type']}] {event['summary']}{evidence}")
    else:
        lines.append("- 当前条件下没有查询到生产复盘事件。")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["time", "type", "camera", "model", "category", "summary", "evidence"])
        writer.writeheader()
        for event in events:
            writer.writerow({key: event.get(key, "") for key in writer.fieldnames})

    _write_json(json_path, {"events": events, "event_count": len(events)})
    return ProductionReviewReport(
        output_dir=str(report_dir),
        markdown_path=str(md_path),
        csv_path=str(csv_path),
        json_path=str(json_path),
        event_count=len(events),
    )
