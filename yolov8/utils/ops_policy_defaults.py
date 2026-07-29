"""Default ops policy rules and digest delivery template helpers."""

# Names listed in _COMPAT_NAMES remain patchable on this split implementation.
# ruff: noqa: F401

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    OpsPolicyDigestDeliveryTemplate,
    OpsPolicyRule,
    Path,
    _now_text,
    _resolve_site_group_name,
    _slug,
    datetime,
    list_multi_site_registry_groups,
    list_multi_site_registry_sites,
)

__all__ = [
    "_default_ops_policy_rules",
    "_normalize_ops_policy_digest_message_types",
    "_normalize_ops_policy_digest_delivery_scope",
    "_resolve_ops_policy_digest_delivery_sites",
    "_build_builtin_ops_policy_digest_delivery_templates",
]

_COMPAT_NAMES = (
    "OpsPolicyDigestDeliveryTemplate",
    "OpsPolicyRule",
    "Path",
    "_now_text",
    "_resolve_site_group_name",
    "_slug",
    "datetime",
    "list_multi_site_registry_groups",
    "list_multi_site_registry_sites",
)

def _default_ops_policy_rules() -> list[OpsPolicyRule]:
    now_text = _now_text()
    return [
        OpsPolicyRule(
            rule_id="high_risk_site_auto_orchestration",
            name="高风险站点自动编排",
            description="当同一站点出现连续健康预测、收件箱高优先级消息、批量任务失败或上线观察风险时，自动生成巡检、暂停站点同步并写入周报备注。",
            enabled=True,
            min_signal_count=2,
            signal_sources=["收件箱", "健康预测", "批量任务失败", "上线观察"],
            min_priority=2,
            health_consecutive=2,
            batch_failed_threshold=1,
            observation_keywords=["建议回滚", "建议降级", "高风险", "回滚", "告警上升"],
            actions=["生成巡检任务", "暂停站点同步", "催办收件箱", "生成处置工单", "记录周报备注"],
            cooldown_minutes=60,
            created_at=now_text,
            updated_at=now_text,
            note="默认规则：保守执行，不直接禁用站点，只暂停同步并留痕。",
        )
    ]


"""
def _normalize_ops_policy_digest_message_types(message_types: list[str] | tuple[str, ...] | None) -> list[str]:
    normalized: list[str] = []
    aliases = {
        "overview": "overview",
        "digest": "overview",
        "summary": "overview",
        "总览": "overview",
        "摘要": "overview",
        "high_risk": "high_risk",
        "risk": "high_risk",
        "high-risk": "high_risk",
        "高风险": "high_risk",
        "高风险摘要": "high_risk",
        "benefit": "benefit",
        "impact": "benefit",
        "gain": "benefit",
        "收益": "benefit",
        "收益变化": "benefit",
    }
    for item in list(message_types or []):
        value = str(item or "").strip().lower()
        if value in {"overview", "digest", "summary", "鎬昏", "姒傝"}:
            normalized.append(key)
    return normalized or ["overview"]


def _normalize_ops_policy_digest_delivery_scope(scope: str) -> str:
    text = str(scope or "").strip().lower()
    if text in {"site_group", "group", "分组", "站点组"}:
        return "site_group"
    if text in {"selected", "site", "sites", "指定站点"}:
        return "selected"
    return "all"


def _resolve_ops_policy_digest_delivery_sites(
    root: Path,
    delivery_site_ids: list[str] | tuple[str, ...] | None,
    delivery_site_group: str | None = None,
) -> tuple[list[str], list[str]]:
    wanted: list[str] = []
    group_text = str(delivery_site_group or "").strip()
    if group_text and group_text not in {"全部站点", "全部分组"}:
        for site in list_multi_site_registry_sites(project_root=root, enabled_only=False):
            if _resolve_site_group_name(site) == group_text:
                wanted.append(str(site.site_id or site.site_name or "").strip())
    for item in list(delivery_site_ids or []):
        value = str(item or "").strip()
        if value and value not in wanted:
            wanted.append(value)
    if not wanted:
    delivery_site_ids: list[str] | tuple[str, ...] | None,
) -> tuple[list[str], list[str]]:
    wanted: list[str] = []
    for item in list(delivery_site_ids or []):
        value = str(item or "").strip()
        if value and value not in wanted:
            wanted.append(value)
    if not wanted:
        return [], []
    site_rows = list_multi_site_registry_sites(project_root=root, enabled_only=False)
    site_id_map = {str(item.site_id or ""): item for item in site_rows}
    site_name_map = {str(item.site_name or ""): item for item in site_rows}
        resolved_ids.append(resolved_id)
        resolved_names.append(resolved_name)
    return resolved_ids, resolved_names


"""


def _normalize_ops_policy_digest_message_types(message_types: list[str] | tuple[str, ...] | None) -> list[str]:
    normalized: list[str] = []
    aliases = {
        "overview": "overview",
        "digest": "overview",
        "summary": "overview",
        "总览": "overview",
        "摘要": "overview",
        "high_risk": "high_risk",
        "risk": "high_risk",
        "high-risk": "high_risk",
        "高风险": "high_risk",
        "高风险摘要": "high_risk",
        "benefit": "benefit",
        "impact": "benefit",
        "gain": "benefit",
        "收益": "benefit",
        "收益变化": "benefit",
    }
    for item in list(message_types or []):
        key = aliases.get(str(item or "").strip().lower())
        if key and key not in normalized:
            normalized.append(key)
    return normalized or ["overview"]


def _normalize_ops_policy_digest_delivery_scope(scope: str) -> str:
    text = str(scope or "").strip().lower()
    if text in {"site_group", "group", "分组", "站点组"}:
        return "site_group"
    if text in {"selected", "site", "sites", "指定站点"}:
        return "selected"
    return "all"


def _resolve_ops_policy_digest_delivery_sites(
    root: Path,
    delivery_site_ids: list[str] | tuple[str, ...] | None,
    delivery_site_group: str | None = None,
) -> tuple[list[str], list[str]]:
    wanted: list[str] = []
    group_text = str(delivery_site_group or "").strip()
    if group_text and group_text not in {"全部站点", "全部分组"}:
        for site in list_multi_site_registry_sites(project_root=root, enabled_only=False):
            if _resolve_site_group_name(site) == group_text:
                wanted.append(str(site.site_id or site.site_name or "").strip())
    for item in list(delivery_site_ids or []):
        value = str(item or "").strip()
        if value and value not in wanted:
            wanted.append(value)
    if not wanted:
        return [], []
    site_rows = list_multi_site_registry_sites(project_root=root, enabled_only=False)
    site_id_map = {str(item.site_id or ""): item for item in site_rows}
    site_name_map = {str(item.site_name or ""): item for item in site_rows}
    resolved_ids: list[str] = []
    resolved_names: list[str] = []
    for item in wanted:
        site = site_id_map.get(item) or site_name_map.get(item)
        resolved_id = str(getattr(site, "site_id", "") or item)
        resolved_name = str(getattr(site, "site_name", "") or item)
        if resolved_id in resolved_ids:
            continue
        resolved_ids.append(resolved_id)
        resolved_names.append(resolved_name)
    return resolved_ids, resolved_names


def _build_builtin_ops_policy_digest_delivery_templates(root: Path) -> list[OpsPolicyDigestDeliveryTemplate]:
    now_text = _now_text()
    templates = [
        OpsPolicyDigestDeliveryTemplate(
            template_id="builtin_all_overview",
            name="全部站点总览",
            created_at=now_text,
            updated_at=now_text,
            delivery_scope="all",
            delivery_message_types=["overview"],
            builtin=True,
            note="系统预设：向消息中心投递全部站点的策略报告总览。",
        ),
        OpsPolicyDigestDeliveryTemplate(
            template_id="builtin_all_high_risk",
            name="全部站点高风险摘要",
            created_at=now_text,
            updated_at=now_text,
            delivery_scope="all",
            delivery_message_types=["high_risk"],
            builtin=True,
            note="系统预设：只投递高风险摘要。",
        ),
        OpsPolicyDigestDeliveryTemplate(
            template_id="builtin_all_benefit",
            name="全部站点收益变化",
            created_at=now_text,
            updated_at=now_text,
            delivery_scope="all",
            delivery_message_types=["benefit"],
            builtin=True,
            note="系统预设：只投递策略收益变化。",
        ),
    ]
    for group_name in list_multi_site_registry_groups(project_root=root, enabled_only=False):
        site_ids, site_names = _resolve_ops_policy_digest_delivery_sites(root, [], delivery_site_group=group_name)
        group_slug = _slug(group_name, "group")
        templates.extend(
            [
                OpsPolicyDigestDeliveryTemplate(
                    template_id=f"builtin_group_{group_slug}_high_risk",
                    name=f"{group_name}高风险摘要",
                    created_at=now_text,
                    updated_at=now_text,
                    delivery_scope="site_group",
                    site_group=group_name,
                    delivery_site_ids=site_ids,
                    delivery_site_names=site_names,
                    delivery_message_types=["high_risk"],
                    builtin=True,
                    note="系统预设：只向该站点组投递高风险摘要。",
                ),
                OpsPolicyDigestDeliveryTemplate(
                    template_id=f"builtin_group_{group_slug}_benefit",
                    name=f"{group_name}收益变化",
                    created_at=now_text,
                    updated_at=now_text,
                    delivery_scope="site_group",
                    site_group=group_name,
                    delivery_site_ids=site_ids,
                    delivery_site_names=site_names,
                    delivery_message_types=["benefit"],
                    builtin=True,
                    note="系统预设：只向该站点组投递收益变化。",
                ),
            ]
        )
    return templates

