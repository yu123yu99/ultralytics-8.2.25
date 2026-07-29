"""Model rollback approval operations."""

from __future__ import annotations

import logging

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    ModelReleaseObservationRecord,
    ModelReleaseRecord,
    ModelRollbackApprovalRecord,
    ModelRollbackAuditBundle,
    Path,
    _get_project_root,
    _list_records_from_index,
    _model_rollback_approval_path,
    _model_rollback_audit_path,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _release_history_path,
    _safe_config_set_prediction_model,
    _sha1_text,
    _write_json,
    _write_list_payload,
    asdict,
    datetime,
    timedelta,
)
from yolov8.utils.ops_operator import resolve_ops_operator


logger = logging.getLogger(__name__)

__all__ = [
    "rollback_latest_gray_release",
    "list_model_rollback_approvals",
    "refresh_model_rollback_approval_statuses",
    "execute_model_rollback_approval",
    "approve_model_rollback_approval",
    "reject_model_rollback_approval",
    "export_model_rollback_audit_report",
]

_COMPAT_NAMES = (
    "Any",
    "ModelReleaseObservationRecord",
    "ModelReleaseRecord",
    "ModelRollbackApprovalRecord",
    "ModelRollbackAuditBundle",
    "Path",
    "_get_project_root",
    "_list_records_from_index",
    "_model_rollback_approval_path",
    "_model_rollback_audit_path",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_list_payload",
    "_release_history_path",
    "_safe_config_set_prediction_model",
    "_sha1_text",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "datetime",
    "timedelta",
)


def _write_model_rollback_approval_report(
    root: Path,
    approval: ModelRollbackApprovalRecord,
) -> Path:
    report_dir = _ops_center_dir(root) / "model_rollback_approvals"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{approval.approval_id}.md"
    lines = [
        "# 模型回滚审批单",
        "",
        f"- 审批单号：{approval.approval_id}",
        f"- 创建时间：{approval.created_at}",
        f"- 更新时间：{approval.updated_at}",
        f"- 发布记录：{approval.release_id}",
        f"- 观察窗口：{approval.window_label or '-'}",
        f"- 当前模型：{approval.source_model_path or '-'}",
        f"- 建议回滚到：{approval.rollback_target_model or '-'}",
        f"- 风险结论：{approval.risk_verdict or '-'}",
        f"- 关联工单：{approval.ticket_id or '-'}",
        f"- 审批状态：{approval.status}",
        f"- 审批要求：{approval.required_approvers} 人确认",
        f"- 当前审批人：{'、'.join(approval.current_approvers) if approval.current_approvers else '-'}",
        f"- 审批人：{approval.approved_by or '-'}",
        f"- 审批时间：{approval.approved_at or '-'}",
        f"- 执行时间：{approval.executed_at or '-'}",
        f"- 审批超时：{approval.expires_at or '-'}",
        f"- 驳回人：{approval.rejected_by or '-'}",
        f"- 驳回时间：{approval.rejected_at or '-'}",
        "",
        "## 建议说明",
        f"- {approval.reason or '请结合上线观察窗口和生产工单尽快复核。'}",
    ]
    if approval.approval_notes:
        lines.extend(["", "## 审批备注", *[f"- {item}" for item in approval.approval_notes]])
    if approval.rejection_reason:
        lines.extend(["", "## 驳回原因", f"- {approval.rejection_reason}"])
    if approval.execution_note:
        lines.extend(["", "## 执行备注", f"- {approval.execution_note}"])
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path

def _mark_model_rollback_approval_timeout(
    approval: ModelRollbackApprovalRecord,
    *,
    now: datetime | None = None,
) -> bool:
    if approval.status not in {"待审批", "待二审"}:
        return False
    expire_dt = _parse_time(approval.expires_at)
    now_dt = now or datetime.now()
    if expire_dt is None or now_dt <= expire_dt:
        return False
    approval.updated_at = _now_text(now_dt)
    approval.status = "已超时"
    return True

def _upsert_model_rollback_approval(
    *,
    project_root: str | Path | None,
    release: ModelReleaseRecord,
    observation: ModelReleaseObservationRecord,
) -> ModelRollbackApprovalRecord | None:
    root = _get_project_root(project_root)
    rollback_target = str(release.previous_model_path or "").strip()
    if not rollback_target:
        return None

    path = _model_rollback_approval_path(root)
    rows = _read_list_payload(path, "approvals")
    now_text = _now_text()
    approval_payload: dict[str, Any] | None = None
    approval_index = -1
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if str(row.get("observation_id", "")) == observation.observation_id:
            approval_payload = dict(row)
            approval_index = index
            break

    required_approvers = 2
    expire_hours = 2.0
    try:
        from yolov8.utils.common.env_config import get_config_manager
        cm = get_config_manager()
        if cm:
            required_approvers = int(cm.get("ops.rollback.required_approvers", 2))
            expire_hours = float(cm.get("ops.rollback.expire_hours", 2.0))
    except Exception as exc:
        logger.warning("Failed to load rollback approval settings; using defaults: %s", exc)

    if approval_payload is None:
        approval_payload = {
            "approval_id": f"rollback_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_sha1_text(observation.observation_id)[:6]}",
            "created_at": now_text,
            "updated_at": now_text,
            "release_id": release.release_id,
            "observation_id": observation.observation_id,
            "window_label": observation.window_label,
            "source_model_path": release.model_path,
            "rollback_target_model": rollback_target,
            "risk_verdict": observation.verdict,
            "reason": "；".join(observation.suggestions) or observation.verdict,
            "status": "待审批",
            "ticket_id": observation.ticket_id,
            "report_path": "",
            "required_approvers": required_approvers,
            "current_approvers": [],
            "approval_notes": [],
            "approved_by": "",
            "approved_at": "",
            "executed_at": "",
            "execution_note": "",
            "expires_at": _now_text(datetime.now() + timedelta(hours=expire_hours)),
            "rejected_by": "",
            "rejected_at": "",
            "rejection_reason": "",
            "audit_report_path": "",
        }
    elif str(approval_payload.get("status", "")) != "已执行":
        approval_payload.update(
            {
                "updated_at": now_text,
                "window_label": observation.window_label,
                "source_model_path": release.model_path,
                "rollback_target_model": rollback_target,
                "risk_verdict": observation.verdict,
                "reason": "；".join(observation.suggestions) or observation.verdict,
                "ticket_id": observation.ticket_id,
                "status": "待审批" if str(approval_payload.get("status", "") or "待审批") in {"已驳回", "已超时"} else str(approval_payload.get("status", "") or "待审批"),
                "required_approvers": int(approval_payload.get("required_approvers", required_approvers) or required_approvers),
                "current_approvers": list(approval_payload.get("current_approvers", []) or []),
                "approval_notes": list(approval_payload.get("approval_notes", []) or []),
                "expires_at": str(approval_payload.get("expires_at", "") or _now_text(datetime.now() + timedelta(hours=expire_hours))),
            }
        )

    approval = ModelRollbackApprovalRecord(**approval_payload)
    report_path = _write_model_rollback_approval_report(root, approval)
    approval.report_path = str(report_path)
    approval.updated_at = now_text if approval.status != "已执行" else approval.updated_at
    approval_payload = asdict(approval)
    if approval_index >= 0:
        rows[approval_index] = approval_payload
    else:
        rows.insert(0, approval_payload)
    _write_list_payload(path, "approvals", rows[:300])
    return approval

def rollback_latest_gray_release(
    *,
    config=None,
    release_id: str = "",
    operator: str | None = None,
    note: str = "",
    reason: str = "",
    project_root: str | Path | None = None,
) -> ModelReleaseRecord:
    path = _release_history_path(project_root)
    rows = _read_list_payload(path, "releases")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if release_id and str(row.get("release_id", "")) != str(release_id):
            continue
        previous_model_path = str(row.get("previous_model_path", "") or "")
        if not previous_model_path or bool(row.get("rolled_back")):
            continue
        if config is not None:
            _safe_config_set_prediction_model(config, previous_model_path)
        row["rolled_back"] = True
        row["rolled_back_at"] = _now_text()
        row["rollback_operator"] = resolve_ops_operator(operator)
        row["rollback_note"] = note
        row["rollback_reason"] = reason or note
        rows[index] = row
        _write_list_payload(path, "releases", rows)
        return ModelReleaseRecord(**row)
    raise ValueError("暂无可回滚的灰度发布记录")

def list_model_rollback_approvals(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
    limit: int | None = None,
) -> list[ModelRollbackApprovalRecord]:
    """读取模型回滚审批记录。"""

    refresh_model_rollback_approval_statuses(project_root=project_root)
    records = _list_records_from_index(_model_rollback_approval_path(project_root), "approvals", ModelRollbackApprovalRecord)
    if status:
        records = [item for item in records if item.status == status]
    records = sorted(records, key=lambda item: (item.updated_at or item.created_at), reverse=True)
    return records[:limit] if limit else records

def refresh_model_rollback_approval_statuses(
    *,
    project_root: str | Path | None = None,
    now: datetime | None = None,
) -> list[ModelRollbackApprovalRecord]:
    """刷新回滚审批状态，自动把超时审批标记为已超时。"""

    root = _get_project_root(project_root)
    path = _model_rollback_approval_path(root)
    rows = _read_list_payload(path, "approvals")
    dirty = False
    records: list[ModelRollbackApprovalRecord] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        try:
            approval = ModelRollbackApprovalRecord(**row)
        except TypeError:
            continue
        if _mark_model_rollback_approval_timeout(approval, now=now):
            approval.report_path = str(_write_model_rollback_approval_report(root, approval))
            rows[index] = asdict(approval)
            dirty = True
        records.append(approval)
    if dirty:
        _write_list_payload(path, "approvals", rows[:300])
    return sorted(records, key=lambda item: (item.updated_at or item.created_at), reverse=True)

def execute_model_rollback_approval(
    *,
    approval_id: str = "",
    config=None,
    operator: str | None = None,
    note: str = "",
    project_root: str | Path | None = None,
) -> ModelRollbackApprovalRecord:
    """执行待审批的模型回滚建议，并落盘审批结果。"""

    root = _get_project_root(project_root)
    path = _model_rollback_approval_path(root)
    rows = _read_list_payload(path, "approvals")
    target_index = -1
    payload: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if approval_id and str(row.get("approval_id", "")) != approval_id:
            continue
        if str(row.get("status", "")) == "已执行":
            if approval_id:
                raise ValueError("该回滚审批已执行，无需重复处理。")
            continue
        payload = dict(row)
        target_index = index
        break
    if payload is None:
        raise ValueError("暂无待执行的回滚审批。")

    approval = ModelRollbackApprovalRecord(**payload)
    resolved_operator = resolve_ops_operator(operator)
    release = rollback_latest_gray_release(
        config=config,
        release_id=approval.release_id,
        operator=resolved_operator,
        note=note or approval.reason or "运维闭环中心一键审批回滚",
        reason=approval.reason or note or "运维闭环中心一键审批回滚",
        project_root=root,
    )
    now_text = _now_text()
    approval.updated_at = now_text
    approval.status = "已执行"
    approval.approved_by = resolved_operator
    approval.approved_at = now_text
    approval.executed_at = release.rolled_back_at or now_text
    approval.execution_note = note or approval.reason or "已通过一键审批执行回滚。"
    if not approval.current_approvers:
        approval.current_approvers = [approval.approved_by]
    if not approval.approval_notes and approval.execution_note:
        approval.approval_notes = [approval.execution_note]
    approval.rollback_target_model = release.previous_model_path or approval.rollback_target_model
    approval.report_path = str(_write_model_rollback_approval_report(root, approval))
    rows[target_index] = asdict(approval)
    _write_list_payload(path, "approvals", rows[:300])
    return approval

def approve_model_rollback_approval(
    *,
    approval_id: str = "",
    config=None,
    operator: str | None = None,
    note: str = "",
    project_root: str | Path | None = None,
) -> ModelRollbackApprovalRecord:
    """提交回滚审批，一审通过后进入待二审，二审通过后自动执行回滚。"""

    root = _get_project_root(project_root)
    path = _model_rollback_approval_path(root)
    rows = _read_list_payload(path, "approvals")
    target_index = -1
    payload: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if approval_id and str(row.get("approval_id", "")) != approval_id:
            continue
        payload = dict(row)
        target_index = index
        break
    if payload is None:
        raise ValueError("未找到待审批的回滚记录。")

    approval = ModelRollbackApprovalRecord(**payload)
    refresh_changed = _mark_model_rollback_approval_timeout(approval)
    if refresh_changed:
        approval.report_path = str(_write_model_rollback_approval_report(root, approval))
        rows[target_index] = asdict(approval)
        _write_list_payload(path, "approvals", rows[:300])
    if approval.status == "已执行":
        raise ValueError("该回滚审批已执行，无需重复审批。")
    if approval.status == "已驳回":
        raise ValueError("该回滚审批已被驳回，请重新评估上线观察结果。")
    if approval.status == "已超时":
        raise ValueError("该回滚审批已超时，请重新发起回滚建议。")

    approver = resolve_ops_operator(operator, fallback="审批人")
    if approver in approval.current_approvers:
        raise ValueError("同一审批人不能重复确认回滚审批。")

    now_text = _now_text()
    approval.updated_at = now_text
    approval.current_approvers = list(approval.current_approvers) + [approver]
    if note:
        approval.approval_notes = list(approval.approval_notes) + [f"{approver}：{note}"]
    approval.approved_by = "、".join(approval.current_approvers)
    approval.approved_at = now_text

    if len(approval.current_approvers) >= max(int(approval.required_approvers or 2), 1):
        release = rollback_latest_gray_release(
            config=config,
            release_id=approval.release_id,
            operator=approver,
            note=note or approval.reason or "通过双人审批执行回滚。",
            reason=approval.reason or note or "通过双人审批执行回滚。",
            project_root=root,
        )
        approval.status = "已执行"
        approval.executed_at = release.rolled_back_at or now_text
        approval.execution_note = note or approval.reason or "已通过双人审批执行回滚。"
        approval.rollback_target_model = release.previous_model_path or approval.rollback_target_model
    else:
        approval.status = "待二审"
    approval.report_path = str(_write_model_rollback_approval_report(root, approval))
    rows[target_index] = asdict(approval)
    _write_list_payload(path, "approvals", rows[:300])
    return approval

def reject_model_rollback_approval(
    *,
    approval_id: str = "",
    operator: str | None = None,
    reason: str = "",
    project_root: str | Path | None = None,
) -> ModelRollbackApprovalRecord:
    """驳回回滚审批，并记录驳回原因。"""

    root = _get_project_root(project_root)
    path = _model_rollback_approval_path(root)
    rows = _read_list_payload(path, "approvals")
    target_index = -1
    payload: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if approval_id and str(row.get("approval_id", "")) != approval_id:
            continue
        payload = dict(row)
        target_index = index
        break
    if payload is None:
        raise ValueError("未找到可驳回的回滚审批。")

    approval = ModelRollbackApprovalRecord(**payload)
    if approval.status == "已执行":
        raise ValueError("该回滚审批已执行，不能再驳回。")
    approval.updated_at = _now_text()
    approval.status = "已驳回"
    approval.rejected_by = resolve_ops_operator(operator, fallback="审批人")
    approval.rejected_at = approval.updated_at
    approval.rejection_reason = str(reason or "").strip() or "结合现场情况决定暂不回滚。"
    approval.report_path = str(_write_model_rollback_approval_report(root, approval))
    rows[target_index] = asdict(approval)
    _write_list_payload(path, "approvals", rows[:300])
    return approval

def export_model_rollback_audit_report(
    *,
    project_root: str | Path | None = None,
    approval_id: str = "",
) -> ModelRollbackAuditBundle:
    """导出回滚审批审计报告。"""

    root = _get_project_root(project_root)
    approvals = list_model_rollback_approvals(project_root=root)
    if approval_id:
        approvals = [item for item in approvals if item.approval_id == approval_id]
    export_id = f"rollback_audit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _ops_center_dir(root) / "model_rollback_audits"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{export_id}.md"
    json_path = report_dir / f"{export_id}.json"
    lines = [
        "# 回滚审批审计报告",
        "",
        f"- 生成时间：{_now_text()}",
        f"- 审批数量：{len(approvals)}",
        "",
        "## 审批明细",
    ]
    if approvals:
        for item in approvals:
            lines.extend(
                [
                    f"### {item.approval_id}",
                    f"- 状态：{item.status}",
                    f"- 当前模型：{item.source_model_path or '-'}",
                    f"- 回滚目标：{item.rollback_target_model or '-'}",
                    f"- 审批人：{'、'.join(item.current_approvers) if item.current_approvers else item.approved_by or '-'}",
                    f"- 驳回人：{item.rejected_by or '-'}",
                    f"- 超时截止：{item.expires_at or '-'}",
                    f"- 备注：{'；'.join(item.approval_notes) if item.approval_notes else item.reason or '-'}",
                    "",
                ]
            )
    else:
        lines.append("- 当前没有可导出的回滚审批记录。")
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    _write_json(json_path, {"export_id": export_id, "approvals": [asdict(item) for item in approvals]})
    bundle = ModelRollbackAuditBundle(
        export_id=export_id,
        generated_at=_now_text(),
        approval_count=len(approvals),
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    rows = _read_list_payload(_model_rollback_audit_path(root), "exports")
    rows.insert(0, asdict(bundle))
    _write_list_payload(_model_rollback_audit_path(root), "exports", rows[:200])
    if approval_id and approvals:
        path = _model_rollback_approval_path(root)
        approval_rows = _read_list_payload(path, "approvals")
        for index, row in enumerate(approval_rows):
            if not isinstance(row, dict) or str(row.get("approval_id", "")) != approval_id:
                continue
            row["audit_report_path"] = bundle.markdown_path
            approval_rows[index] = row
            break
        _write_list_payload(path, "approvals", approval_rows[:300])
    return bundle
