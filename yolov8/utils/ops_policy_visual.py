from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    OpsPolicyApprovalPreviewRecord,
    OpsPolicyApprovalRecord,
    OpsPolicyRollbackRecord,
    OpsPolicyRule,
    OpsPolicySimulationRecord,
)
from yolov8.utils.ops_policy_storage import _list_policy_records, _policy_path


@dataclass
class OpsPolicyFlowNode:
    stage: str
    node_id: str
    title: str
    status: str
    description: str = ""
    active: bool = False
    enabled: bool = True


@dataclass
class OpsPolicyFlowEdge:
    source_id: str
    target_id: str
    label: str = ""


@dataclass
class OpsPolicyFlowSnapshot:
    snapshot_id: str
    generated_at: str
    rule_id: str
    rule_name: str
    summary: str
    nodes: list[OpsPolicyFlowNode] = field(default_factory=list)
    edges: list[OpsPolicyFlowEdge] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


@dataclass
class OpsPolicyFlowTemplateNodeState:
    node_id: str
    order: int = 0
    enabled: bool = True


@dataclass
class OpsPolicyFlowTemplateRecord:
    template_id: str
    created_at: str
    updated_at: str
    name: str
    rule_id: str
    rule_name: str = ""
    note: str = ""
    node_states: list[OpsPolicyFlowTemplateNodeState] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""


def _list_rules(project_root: str | Path | None = None) -> list[OpsPolicyRule]:
    path = _policy_path(project_root)
    rows = _hub._read_list_payload(path, "rules")
    if not rows:
        defaults = _hub._default_ops_policy_rules()
        _hub._write_list_payload(path, "rules", [asdict(item) for item in defaults])
        return defaults
    rules = [item for item in (_hub._coerce_ops_policy_rule(row) for row in rows) if item is not None]
    return sorted(rules, key=lambda item: item.updated_at or item.created_at, reverse=True)


def _latest_matching(records, rule_id: str, *, attr_names: tuple[str, ...]) -> object | None:
    matched = [
        item
        for item in records
        if str(getattr(item, "rule_id", "") or "") == str(rule_id or "")
    ]
    if not matched:
        return None
    return sorted(
        matched,
        key=lambda item: tuple(str(getattr(item, attr, "") or "") for attr in attr_names),
        reverse=True,
    )[0]


def _flow_template_index_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_governance_path(project_root)


def _flow_template_report_dir(project_root: str | Path | None = None) -> Path:
    path = _hub._ops_center_dir(project_root) / "ops_policy_flow_templates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _coerce_template_row(payload: dict) -> OpsPolicyFlowTemplateRecord | None:
    if not isinstance(payload, dict):
        return None
    node_rows = []
    for row in list(payload.get("node_states", []) or []):
        if not isinstance(row, dict):
            continue
        node_rows.append(
            OpsPolicyFlowTemplateNodeState(
                node_id=str(row.get("node_id", "") or ""),
                order=int(row.get("order", 0) or 0),
                enabled=bool(row.get("enabled", True)),
            )
        )
    return OpsPolicyFlowTemplateRecord(
        template_id=str(payload.get("template_id", "") or ""),
        created_at=str(payload.get("created_at", "") or ""),
        updated_at=str(payload.get("updated_at", "") or payload.get("created_at", "") or ""),
        name=str(payload.get("name", "") or ""),
        rule_id=str(payload.get("rule_id", "") or ""),
        rule_name=str(payload.get("rule_name", "") or ""),
        note=str(payload.get("note", "") or ""),
        node_states=node_rows,
        markdown_path=str(payload.get("markdown_path", "") or ""),
        json_path=str(payload.get("json_path", "") or ""),
    )


def list_ops_policy_flow_templates(
    *,
    project_root: str | Path | None = None,
    rule_id: str = "",
    limit: int | None = None,
) -> list[OpsPolicyFlowTemplateRecord]:
    rows = _hub._read_list_payload(_flow_template_index_path(project_root), "ops_policy_flow_templates")
    records = []
    for row in rows:
        record = _coerce_template_row(row)
        if record is None:
            continue
        if rule_id and str(record.rule_id or "") != str(rule_id or ""):
            continue
        records.append(record)
    records = sorted(records, key=lambda item: item.updated_at or item.created_at, reverse=True)
    return records[:limit] if limit else records


def save_ops_policy_flow_template(
    *,
    project_root: str | Path | None = None,
    rule_id: str,
    name: str,
    rule_name: str = "",
    node_states: list[dict] | list[OpsPolicyFlowTemplateNodeState] | None = None,
    template_id: str = "",
    note: str = "",
) -> OpsPolicyFlowTemplateRecord:
    root = _hub._get_project_root(project_root)
    normalized_rule_id = str(rule_id or "").strip()
    if not normalized_rule_id:
        raise ValueError("保存流程模板前请先选择策略规则。")
    normalized_name = str(name or "").strip() or "当前策略流程模板"
    current_time = _hub._now_text()
    normalized_template_id = str(template_id or "").strip() or (
        f"ops_policy_flow_tpl_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_hub._sha1_text(normalized_rule_id + normalized_name)[:6]}"
    )
    states: list[OpsPolicyFlowTemplateNodeState] = []
    for index, row in enumerate(list(node_states or [])):
        if isinstance(row, OpsPolicyFlowTemplateNodeState):
            states.append(row)
            continue
        if not isinstance(row, dict):
            continue
        states.append(
            OpsPolicyFlowTemplateNodeState(
                node_id=str(row.get("node_id", "") or ""),
                order=int(row.get("order", index) or index),
                enabled=bool(row.get("enabled", True)),
            )
        )
    states = [item for item in states if str(item.node_id or "").strip()]
    if not states:
        raise ValueError("流程模板至少需要一个节点状态。")

    report_dir = _flow_template_report_dir(root)
    markdown_path = report_dir / f"{normalized_template_id}.md"
    json_path = report_dir / f"{normalized_template_id}.json"
    record = OpsPolicyFlowTemplateRecord(
        template_id=normalized_template_id,
        created_at=current_time,
        updated_at=current_time,
        name=normalized_name,
        rule_id=normalized_rule_id,
        rule_name=str(rule_name or "").strip(),
        note=str(note or "").strip(),
        node_states=sorted(states, key=lambda item: item.order),
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    rows = _hub._read_list_payload(_flow_template_index_path(root), "ops_policy_flow_templates")
    existing_row = next(
        (row for row in rows if isinstance(row, dict) and str(row.get("template_id", "") or "") == record.template_id),
        None,
    )
    if existing_row:
        record.created_at = str(existing_row.get("created_at", "") or current_time)
    payload = asdict(record)
    rows = [
        row
        for row in rows
        if not isinstance(row, dict) or str(row.get("template_id", "") or "") != record.template_id
    ]
    rows.insert(0, payload)
    _hub._write_list_payload(_flow_template_index_path(root), "ops_policy_flow_templates", rows[:200])
    _hub._write_json(json_path, payload)
    markdown_lines = [
        "# 策略流程模板",
        "",
        f"- 模板名称：{record.name}",
        f"- 策略名称：{record.rule_name or record.rule_id}",
        f"- 保存时间：{record.updated_at}",
        f"- 备注：{record.note or '无'}",
        "",
        "## 节点编排",
    ]
    for item in record.node_states:
        markdown_lines.append(
            f"- {item.order + 1}. {item.node_id} | {'启用' if item.enabled else '停用'}"
        )
    markdown_path.write_text("\n".join(markdown_lines).rstrip() + "\n", encoding="utf-8")
    return record


def delete_ops_policy_flow_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> bool:
    normalized_id = str(template_id or "").strip()
    if not normalized_id:
        return False
    template = next(
        (item for item in list_ops_policy_flow_templates(project_root=project_root) if item.template_id == normalized_id),
        None,
    )
    rows = _hub._read_list_payload(_flow_template_index_path(project_root), "ops_policy_flow_templates")
    before = len(rows)
    kept_rows = [
        row
        for row in rows
        if not isinstance(row, dict) or str(row.get("template_id", "") or "") != normalized_id
    ]
    if len(kept_rows) == before:
        return False
    _hub._write_list_payload(_flow_template_index_path(project_root), "ops_policy_flow_templates", kept_rows[:200])
    if template is not None:
        for path_text in (template.markdown_path, template.json_path):
            path = Path(path_text)
            if path.is_file():
                path.unlink(missing_ok=True)
    return True


def _resolve_flow_template(
    project_root: str | Path | None = None,
    *,
    template_id: str = "",
    rule_id: str = "",
) -> OpsPolicyFlowTemplateRecord | None:
    if template_id:
        return next(
            (item for item in list_ops_policy_flow_templates(project_root=project_root) if item.template_id == template_id),
            None,
        )
    if rule_id:
        templates = list_ops_policy_flow_templates(project_root=project_root, rule_id=rule_id, limit=1)
        return templates[0] if templates else None
    return None


def _apply_template_to_nodes(
    nodes: list[OpsPolicyFlowNode],
    template: OpsPolicyFlowTemplateRecord | None,
) -> list[OpsPolicyFlowNode]:
    if template is None:
        return nodes
    node_map = {item.node_id: item for item in nodes}
    ordered_nodes: list[OpsPolicyFlowNode] = []
    used_ids: set[str] = set()
    for state in sorted(template.node_states, key=lambda item: item.order):
        node = node_map.get(state.node_id)
        if node is None:
            continue
        node.enabled = bool(state.enabled)
        if not node.enabled:
            node.active = False
            node.status = "已停用"
            if node.description:
                node.description = f"{node.description}（已停用）"
        ordered_nodes.append(node)
        used_ids.add(node.node_id)
    for node in nodes:
        if node.node_id in used_ids:
            continue
        ordered_nodes.append(node)
    return ordered_nodes


def build_ops_policy_flow_snapshot(
    *,
    project_root: str | Path | None = None,
    rule_id: str = "",
    include_preview: bool = True,
    template_id: str = "",
) -> OpsPolicyFlowSnapshot:
    root = _hub._get_project_root(project_root)
    rules = _list_rules(root)
    selected_rule = next(
        (item for item in rules if str(item.rule_id or "") == str(rule_id or "")),
        next((item for item in rules if item.enabled), rules[0] if rules else None),
    )
    if selected_rule is None:
        raise ValueError("当前没有可用于生成流程图的策略规则。")

    simulation = None
    approval_preview = None
    approval = None
    rollback = None
    if include_preview:
        simulation = _latest_matching(
            _list_policy_records(root, "simulations", OpsPolicySimulationRecord),
            selected_rule.rule_id,
            attr_names=("generated_at",),
        )
        approval_preview = _latest_matching(
            _list_policy_records(root, "approval_previews", OpsPolicyApprovalPreviewRecord),
            selected_rule.rule_id,
            attr_names=("generated_at",),
        )
        approval = _latest_matching(
            _list_policy_records(root, "approvals", OpsPolicyApprovalRecord),
            selected_rule.rule_id,
            attr_names=("updated_at", "created_at"),
        )
        rollback = _latest_matching(
            _list_policy_records(root, "rollbacks", OpsPolicyRollbackRecord),
            selected_rule.rule_id,
            attr_names=("rolled_back_at",),
        )

    source_status = "等待预演"
    gate_status = f"至少命中 {max(int(selected_rule.min_signal_count or 1), 1)} 类信号"
    action_status = f"预置 {len(list(selected_rule.actions or []))} 个动作"
    approval_status = "尚未进入审批"
    rollback_status = "暂无回滚记录"
    site_hint = ""

    if simulation is not None:
        site_hint = str(simulation.site_name or "")
        source_status = f"最近命中 {int(simulation.matched_signal_count or 0)} 条信号"
        if simulation.cooldown_blocked:
            gate_status = "规则命中，但处于冷却期"
        elif simulation.would_trigger:
            gate_status = "条件满足，可执行动作"
            action_status = f"建议执行 {len(list(simulation.action_preview or [])) or len(list(selected_rule.actions or []))} 个动作"
        else:
            gate_status = "条件未满足，建议继续观察"
            action_status = "暂不执行动作"

    if approval_preview is not None:
        blockers = list(approval_preview.blockers or [])
        approval_status = "建议审批" if approval_preview.approval_required else "暂不建议审批"
        if blockers:
            approval_status += f"，阻塞 {len(blockers)} 项"

    if approval is not None:
        approval_status = str(approval.status or "审批处理中")
        if str(approval.execution_summary or "").strip():
            action_status = str(approval.execution_summary or action_status)

    if rollback is not None:
        rollback_status = str(rollback.status or rollback.summary or "已有回滚记录")

    nodes = [
        OpsPolicyFlowNode(
            stage="信号采集",
            node_id="signals",
            title="收件箱 / 健康预测 / 批量任务 / 上线观察",
            status=source_status,
            description="按策略信号源聚合高优先级消息、健康风险和失败任务。",
            active=simulation is not None,
        ),
        OpsPolicyFlowNode(
            stage="规则判断",
            node_id="gates",
            title="信号阈值 / 连续命中 / 关键字观察",
            status=gate_status,
            description=(
                f"最少信号 {max(int(selected_rule.min_signal_count or 1), 1)} 条，"
                f"健康连续 {max(int(selected_rule.health_consecutive or 1), 1)} 次，"
                f"批量失败阈值 {max(int(selected_rule.batch_failed_threshold or 1), 1)} 次。"
            ),
            active=simulation is not None and bool(getattr(simulation, "would_trigger", False)),
        ),
        OpsPolicyFlowNode(
            stage="动作编排",
            node_id="actions",
            title="巡检 / 工单 / 暂停同步 / 日报备注",
            status=action_status,
            description="、".join(list(selected_rule.actions or [])) or "暂无动作",
            active=approval is not None and str(getattr(approval, "status", "") or "") == "已执行",
        ),
        OpsPolicyFlowNode(
            stage="审批联动",
            node_id="approval",
            title="审批预演 / 审批单 / 执行留痕",
            status=approval_status,
            description="执行高影响动作前，支持审批预演、人工确认和结果回写。",
            active=approval_preview is not None or approval is not None,
        ),
        OpsPolicyFlowNode(
            stage="回滚复盘",
            node_id="rollback",
            title="回滚建议 / 复盘 / 周报沉淀",
            status=rollback_status,
            description="异常动作支持回滚，并将结果沉淀到复盘与周期报告。",
            active=rollback is not None,
        ),
    ]
    template = _resolve_flow_template(root, template_id=template_id, rule_id=selected_rule.rule_id)
    nodes = _apply_template_to_nodes(nodes, template)
    edges = [
        OpsPolicyFlowEdge("signals", "gates", "信号满足阈值"),
        OpsPolicyFlowEdge("gates", "actions", "规则命中"),
        OpsPolicyFlowEdge("actions", "approval", "高影响动作进入审批"),
        OpsPolicyFlowEdge("approval", "rollback", "执行后持续观察"),
    ]

    suggestions: list[str] = []
    if simulation is None:
        suggestions.append("建议先执行一次“模拟命中”或“策略预演”，让流程图带上实时状态。")
    elif not simulation.would_trigger:
        suggestions.append("当前信号还不足以触发动作，建议先观察高风险站点或降低不必要的规则阈值。")
    if approval_preview is not None and list(approval_preview.blockers or []):
        suggestions.append("审批前预演存在阻塞项，建议先处理阻塞项后再执行高影响动作。")
    if approval is None and simulation is not None and simulation.would_trigger:
        suggestions.append("当前规则已经满足触发条件，建议生成审批单并完成人工确认。")
    if rollback is not None:
        suggestions.append("该策略已有回滚记录，建议结合影响分析检查阈值是否过于激进。")
    if template is not None:
        suggestions.append(f"当前已套用流程模板：{template.name}。")
    if not suggestions:
        suggestions.append("当前流程链路稳定，可继续观察命中率、失败率和人工节省收益。")

    summary = (
        f"策略“{selected_rule.name}”当前流程状态：{gate_status}；"
        f"审批状态：{approval_status}；"
        f"重点站点：{site_hint or '全局'}。"
    )
    if template is not None:
        summary += f" 当前模板：{template.name}。"
    snapshot_id = f"ops_policy_flow_{_hub._sha1_text(selected_rule.rule_id + _hub._now_text())[:12]}"
    return OpsPolicyFlowSnapshot(
        snapshot_id=snapshot_id,
        generated_at=_hub._now_text(),
        rule_id=selected_rule.rule_id,
        rule_name=selected_rule.name,
        summary=summary,
        nodes=nodes,
        edges=edges,
        suggestions=suggestions,
    )


__all__ = [
    "OpsPolicyFlowEdge",
    "OpsPolicyFlowNode",
    "OpsPolicyFlowSnapshot",
    "OpsPolicyFlowTemplateNodeState",
    "OpsPolicyFlowTemplateRecord",
    "build_ops_policy_flow_snapshot",
    "delete_ops_policy_flow_template",
    "list_ops_policy_flow_templates",
    "save_ops_policy_flow_template",
]
