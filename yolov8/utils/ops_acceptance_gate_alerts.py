"""Alert rule replay and alert replay follow-up helpers."""

from __future__ import annotations

import logging

from yolov8.utils.ops_acceptance_gate_common import (
    ActiveLearningSample,
    AlertReplaySimulationReport,
    AlertTicketRecord,
    Any,
    Path,
    _alert_simulation_report_index_path,
    _get_project_root,
    _now_text,
    _ops_center_dir,
    _parse_jsonish,
    _parse_time,
    _read_json,
    _read_list_payload,
    _to_float,
    _write_json,
    _write_list_payload,
    asdict,
    create_alert_ticket,
    datetime,
    json,
    list_alert_tickets,
    record_active_learning_sample,
    time,
    update_alert_ticket,
)

__all__ = [
    '_load_alert_rules_for_simulation',
    '_normalize_simulation_detections',
    '_load_alert_simulation_frames',
    '_filter_alert_simulation_frames',
    '_rule_matches_basic',
    'run_alert_rule_replay_simulation',
    'list_alert_replay_simulation_reports',
    '_load_alert_replay_payload',
    'save_alert_replay_report_ticket',
    'push_alert_replay_false_positive_samples',
]

logger = logging.getLogger(__name__)

def _load_alert_rules_for_simulation(root: Path) -> list[dict[str, Any]]:
    path = root / "yolov8" / "config" / "alert_rules.json"
    rows = _read_json(path, [])
    return rows if isinstance(rows, list) else []

def _normalize_simulation_detections(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = _parse_jsonish(value)
    if isinstance(value, dict):
        detections: list[dict[str, Any]] = []
        for name, count in value.items():
            for _ in range(max(1, int(_to_float(count, 1)))):
                detections.append({"class_name": str(name), "conf": 0.99})
        return detections
    if not isinstance(value, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        name = item.get("class_name", item.get("class", item.get("label", item.get("name", ""))))
        normalized.append({"class_name": str(name), "conf": _to_float(item.get("conf", item.get("confidence", 1.0)), 1.0)})
    return normalized

def _load_alert_simulation_frames(
    root: Path,
    frames: list[dict[str, Any]] | None,
    history_path: str | Path | None,
) -> list[dict[str, Any]]:
    if frames is not None:
        return list(frames)
    if history_path:
        path = Path(history_path)
        if path.is_file():
            if path.suffix.lower() == ".jsonl":
                return [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            payload = _read_json(path, [])
            if isinstance(payload, dict):
                payload = payload.get("frames", [])
            return payload if isinstance(payload, list) else []
    try:
        from yolov8.core.audit_logger import AuditLogger

        end_ts = time.time()
        rows = AuditLogger.instance().query_detections(end_ts - 7 * 86400, end_ts)
        loaded = []
        for row in rows[-200:]:
            loaded.append(
                {
                    "timestamp": row.get("ts", time.time()),
                    "camera_id": row.get("camera", row.get("cam_id", 0)),
                    "rule_id": row.get("rule_id", row.get("rule_name", "")),
                    "rule_name": row.get("rule_name", row.get("rule_id", "")),
                    "ticket_id": row.get("ticket_id", ""),
                    "detections": _normalize_simulation_detections(row.get("class_summary", {})),
                }
            )
        if loaded:
            return loaded
    except Exception as exc:
        logger.warning("Failed to load alert replay frames; falling back to ticket history: %s", exc)
    ticket_frames = []
    for ticket in list_alert_tickets(project_root=root)[:100]:
        ticket_frames.append(
            {
                "timestamp": ticket.created_at,
                "camera_id": ticket.camera_id,
                "ticket_id": ticket.ticket_id,
                "rule_id": ticket.rule_name,
                "rule_name": ticket.rule_name,
                "detections": _normalize_simulation_detections(ticket.category),
                "expected_rules": [ticket.rule_name] if ticket.rule_name else [],
                "expected_alert": True,
            }
        )
    return ticket_frames

def _filter_alert_simulation_frames(
    frames: list[dict[str, Any]],
    *,
    start_at: str | None = None,
    end_at: str | None = None,
    camera_id: str | None = None,
    rule_id: str | None = None,
    ticket_id: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    start_dt = _parse_time(start_at or "")
    end_dt = _parse_time(end_at or "")
    camera_filter = str(camera_id or "").strip()
    rule_filter = str(rule_id or "").strip()
    ticket_filter = str(ticket_id or "").strip()
    selected: list[dict[str, Any]] = []
    for frame in frames:
        frame_time = _parse_time(str(frame.get("timestamp", ""))) or _parse_time(str(frame.get("created_at", "")))
        if start_dt is not None and (frame_time is None or frame_time < start_dt):
            continue
        if end_dt is not None and (frame_time is None or frame_time > end_dt):
            continue
        if camera_filter and str(frame.get("camera_id", "")).strip() != camera_filter:
            continue
        expected_rules = {str(item).strip() for item in frame.get("expected_rules", []) or [] if str(item).strip()}
        frame_rule_keys = {
            str(frame.get("rule_id", "")).strip(),
            str(frame.get("rule_name", "")).strip(),
        } | expected_rules
        frame_rule_keys.discard("")
        if rule_filter and rule_filter not in frame_rule_keys:
            continue
        if ticket_filter and str(frame.get("ticket_id", "")).strip() != ticket_filter:
            continue
        selected.append(frame)
    filters = [
        f"时间 {start_at or '-'} ~ {end_at or '-'}",
        f"摄像头 {camera_filter or '全部'}",
        f"规则 {rule_filter or '全部'}",
        f"工单 {ticket_filter or '全部'}",
    ]
    return selected, " | ".join(filters)

def _rule_matches_basic(rule: dict[str, Any], detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    condition = rule.get("condition", {}) if isinstance(rule.get("condition"), dict) else {}
    class_name = str(condition.get("class_name", "") or "").lower()
    min_conf = _to_float(condition.get("min_conf", 0.0), 0.0)
    min_count = max(1, int(_to_float(condition.get("min_count", 1), 1)))
    candidates = []
    for item in detections:
        name = str(item.get("class_name", "") or "").lower()
        conf = _to_float(item.get("conf", item.get("confidence", 0.0)), 0.0)
        if conf < min_conf:
            continue
        if class_name and class_name not in name:
            continue
        candidates.append(item)
    return candidates if len(candidates) >= min_count else []

def run_alert_rule_replay_simulation(
    *,
    project_root: str | Path | None = None,
    frames: list[dict[str, Any]] | None = None,
    history_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    start_at: str | None = None,
    end_at: str | None = None,
    camera_id: str | None = None,
    rule_id: str | None = None,
    ticket_id: str | None = None,
) -> AlertReplaySimulationReport:
    """用历史检测帧回放告警规则，生成误报、漏报与冲突风险报告。"""
    root = _get_project_root(project_root)
    generated_at = _now_text()
    report_id = f"alert_replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(output_dir) if output_dir else _ops_center_dir(root) / "alert_replay_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = out_dir / f"{report_id}.md"
    json_path = out_dir / f"{report_id}.json"
    rules = [item for item in _load_alert_rules_for_simulation(root) if isinstance(item, dict)]
    active_rules = [item for item in rules if item.get("enabled", True)]
    if rule_id:
        active_rules = [
            item
            for item in active_rules
            if str(item.get("id", "")).strip() == str(rule_id).strip()
            or str(item.get("name", "")).strip() == str(rule_id).strip()
        ]
    replay_frames, filter_summary = _filter_alert_simulation_frames(
        _load_alert_simulation_frames(root, frames, history_path),
        start_at=start_at,
        end_at=end_at,
        camera_id=camera_id,
        rule_id=rule_id,
        ticket_id=ticket_id,
    )

    hit_count = 0
    missed_count = 0
    false_positive_count = 0
    conflict_count = 0
    findings: list[str] = []
    frame_rows: list[dict[str, Any]] = []
    for index, frame in enumerate(replay_frames):
        detections = _normalize_simulation_detections(frame.get("detections", frame.get("class_summary", [])))
        hits: list[dict[str, Any]] = []
        for rule in active_rules:
            matched = _rule_matches_basic(rule, detections)
            if matched:
                hits.append({"rule_id": rule.get("id", ""), "rule_name": rule.get("name", "未命名规则"), "matched": len(matched)})
        expected_rules = {str(item) for item in frame.get("expected_rules", []) or []}
        expected_alert = frame.get("expected_alert", None)
        hit_names = {str(item["rule_id"]) for item in hits} | {str(item["rule_name"]) for item in hits}
        misses = sorted(expected_rules - hit_names)
        if misses:
            missed_count += len(misses)
            findings.append(f"第 {index + 1} 帧存在漏报风险：期望命中 {', '.join(misses)}，实际未命中。")
        if expected_alert is False and hits:
            false_positive_count += 1
            findings.append(f"第 {index + 1} 帧存在误报风险：无期望告警但命中 {', '.join(item['rule_name'] for item in hits)}。")
        if len(hits) > 1:
            conflict_count += 1
            findings.append(f"第 {index + 1} 帧存在规则冲突：同时命中 {', '.join(item['rule_name'] for item in hits)}。")
        hit_count += len(hits)
        frame_rows.append(
            {
                "index": index + 1,
                "camera_id": frame.get("camera_id", ""),
                "ticket_id": frame.get("ticket_id", ""),
                "image_path": frame.get("image_path", ""),
                "frame_path": frame.get("frame_path", ""),
                "screenshot_path": frame.get("screenshot_path", ""),
                "expected_alert": expected_alert,
                "expected_rules": sorted(expected_rules),
                "possible_false_positive": bool(expected_alert is False and hits),
                "detections": detections,
                "hits": hits,
            }
        )
    if not replay_frames:
        findings.append("暂无可用于回放的历史检测记录，请先运行一段生产检测或导入 JSON/JSONL 历史帧。")
    if not active_rules:
        findings.append("当前没有启用的告警规则，请先在告警规则页启用规则。")

    lines = [
        "# 告警策略仿真回放报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 启用规则数：{len(active_rules)}",
        f"- 回放帧数：{len(replay_frames)}",
        f"- 命中次数：{hit_count}",
        f"- 漏报风险：{missed_count}",
        f"- 误报风险：{false_positive_count}",
        f"- 规则冲突：{conflict_count}",
        f"- 回放筛选：{filter_summary}",
        "",
        "## 结论与建议",
        "",
    ]
    lines.extend(f"- {item}" for item in (findings or ["未发现明显误报、漏报或规则冲突风险。"]))
    lines.extend(["", "## 回放明细", ""])
    for row in frame_rows[:80]:
        hit_text = "、".join(item["rule_name"] for item in row["hits"]) or "未命中"
        class_text = "、".join(item.get("class_name", "-") for item in row["detections"]) or "无目标"
        lines.append(f"- 第 {row['index']} 帧 | 摄像头 {row['camera_id'] or '-'} | 目标 {class_text} | 结果 {hit_text}")
    markdown_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    report = AlertReplaySimulationReport(
        report_id=report_id,
        generated_at=generated_at,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        frame_count=len(replay_frames),
        rule_count=len(active_rules),
        hit_count=hit_count,
        missed_count=missed_count,
        possible_false_positive_count=false_positive_count,
        conflict_count=conflict_count,
        filter_summary=filter_summary,
        selected_filters={
            "start_at": start_at or "",
            "end_at": end_at or "",
            "camera_id": camera_id or "",
            "rule_id": rule_id or "",
            "ticket_id": ticket_id or "",
        },
        findings=findings,
    )
    _write_json(json_path, asdict(report) | {"frames": frame_rows[:200]})
    rows = _read_list_payload(_alert_simulation_report_index_path(root), "reports")
    rows.insert(0, asdict(report))
    _write_list_payload(_alert_simulation_report_index_path(root), "reports", rows[:100])
    return report

def list_alert_replay_simulation_reports(
    *,
    project_root: str | Path | None = None,
) -> list[AlertReplaySimulationReport]:
    records: list[AlertReplaySimulationReport] = []
    for row in _read_list_payload(_alert_simulation_report_index_path(project_root), "reports"):
        if not isinstance(row, dict):
            continue
        try:
            records.append(AlertReplaySimulationReport(**row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: item.generated_at, reverse=True)

def _load_alert_replay_payload(
    report_id: str,
    *,
    project_root: str | Path | None = None,
) -> tuple[AlertReplaySimulationReport, dict[str, Any]]:
    record = next(
        (item for item in list_alert_replay_simulation_reports(project_root=project_root) if item.report_id == report_id),
        None,
    )
    if record is None:
        raise ValueError(f"未找到回放报告：{report_id}")
    payload = _read_json(Path(record.json_path), {})
    if not isinstance(payload, dict):
        payload = {}
    return record, payload

def save_alert_replay_report_ticket(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    assignee: str = "",
    note: str = "",
) -> AlertTicketRecord:
    record, payload = _load_alert_replay_payload(report_id, project_root=project_root)
    findings = list(payload.get("findings", []) or [])
    filters = payload.get("selected_filters", {}) if isinstance(payload.get("selected_filters"), dict) else {}
    alert_event = {
        "id": record.report_id,
        "rule_name": "告警回放复盘",
        "camera": str(filters.get("camera_id", "") or ""),
        "matched_classes": "、".join(findings[:3]) or "历史回放复盘",
        "matched_count": max(1, int(record.possible_false_positive_count or 0) + int(record.missed_count or 0)),
        "actions_executed": note or f"回放报告：{record.markdown_path}",
        "screenshot_path": str(payload.get("frames", [{}])[0].get("screenshot_path", "")) if payload.get("frames") else "",
    }
    ticket = create_alert_ticket(alert_event, project_root=project_root, assignee=assignee, note=note)
    return update_alert_ticket(
        ticket.ticket_id,
        status="处理中",
        project_root=project_root,
        assignee=assignee or ticket.assignee,
        note=(note or ticket.note or "") + (f"\n回放报告：{record.markdown_path}" if record.markdown_path else ""),
        review_report_path=record.markdown_path,
        is_false_positive=record.possible_false_positive_count > 0 and record.missed_count == 0,
    )

def push_alert_replay_false_positive_samples(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    max_samples: int = 20,
) -> list[ActiveLearningSample]:
    record, payload = _load_alert_replay_payload(report_id, project_root=project_root)
    created: list[ActiveLearningSample] = []
    seen_paths: set[str] = set()
    for frame in payload.get("frames", []) or []:
        if len(created) >= max_samples:
            break
        if not frame.get("possible_false_positive"):
            continue
        candidate_paths = [
            frame.get("image_path", ""),
            frame.get("frame_path", ""),
            frame.get("screenshot_path", ""),
        ]
        image_path = next((str(item) for item in candidate_paths if str(item).strip() and Path(str(item)).is_file()), "")
        if not image_path or image_path in seen_paths:
            continue
        seen_paths.add(image_path)
        try:
            created.append(
                record_active_learning_sample(
                    image_path,
                    reason="告警回放疑似误报",
                    source=f"告警回放:{record.report_id}",
                    confidence=max(
                        [float(item.get("conf", 0.0) or 0.0) for item in frame.get("detections", []) or []] or [0.0]
                    ),
                    metadata={
                        "report_id": record.report_id,
                        "camera_id": frame.get("camera_id", ""),
                        "rule_hits": frame.get("hits", []),
                        "frame_index": frame.get("index", 0),
                    },
                    project_root=project_root,
                )
            )
        except Exception as exc:
            logger.warning("Failed to register alert replay sample %s: %s", image_path, exc)
            continue
    return created
