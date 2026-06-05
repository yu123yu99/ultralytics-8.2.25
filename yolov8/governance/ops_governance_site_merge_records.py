from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class OpsSiteBaselineTemplateRecord:
    template_id: str
    name: str
    created_at: str
    updated_at: str
    source_project_root: str
    site_group: str = ""
    note: str = ""
    default_model_path: str = ""
    training_model_path: str = ""
    camera_policy_count: int = 0
    alert_rule_count: int = 0
    camera_policy_rows: list[dict[str, Any]] = field(default_factory=list)
    alert_rule_rows: list[dict[str, Any]] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass
class OpsSiteThreeWayDiffRecord:
    diff_id: str
    generated_at: str
    template_id: str
    template_name: str
    target_site_id: str
    target_site_name: str
    target_group_name: str = ""
    current_vs_baseline_summary: str = ""
    pending_vs_baseline_summary: str = ""
    pending_vs_current_summary: str = ""
    merge_suggestion: str = ""
    recommended_components: list[str] = field(default_factory=list)
    camera_policy_diffs: list[dict[str, Any]] = field(default_factory=list)
    alert_rule_diffs: list[dict[str, Any]] = field(default_factory=list)
    conflict_items: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

__all__ = ["OpsSiteBaselineTemplateRecord", "OpsSiteThreeWayDiffRecord"]
