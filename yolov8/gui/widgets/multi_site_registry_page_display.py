"""Display and detail helpers for the multi-site registry page."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem


def _populate_merge_detail_tables(self) -> None:
    diff = self._selected_three_way_diff()
    self._camera_diff_table.setRowCount(0)
    self._rule_diff_table.setRowCount(0)
    if diff is None:
        return

    def _fill(table: QTableWidget, rows: list[dict]) -> None:
        table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            check_item = QTableWidgetItem("合并")
            check_item.setFlags(check_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            check_item.setCheckState(
                Qt.CheckState.Checked if bool(row.get("recommended", False)) else Qt.CheckState.Unchecked
            )
            check_item.setData(Qt.ItemDataRole.UserRole, str(row.get("item_id", "") or ""))
            table.setItem(row_index, 0, check_item)
            values = [
                str(row.get("label", "") or "-"),
                str(row.get("change_type", "") or "-"),
                str(row.get("baseline_summary", "") or "-"),
                str(row.get("current_summary", "") or "-"),
                str(row.get("pending_summary", "") or "-"),
            ]
            for col, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                table.setItem(row_index, col, item)

    _fill(self._camera_diff_table, list(getattr(diff, "camera_policy_diffs", []) or []))
    _fill(self._rule_diff_table, list(getattr(diff, "alert_rule_diffs", []) or []))

def _populate_registry_table(self, *, select_site_id: str = "") -> None:
    self._registry_table.setRowCount(0)
    visible_row = 0
    for site in self._sites:
        overview = self._overview_map.get(site.site_id)
        health_status = self._site_health_status(site)
        if not self._matches_health_filter(enabled=site.enabled, health_status=health_status):
            continue
        self._registry_table.insertRow(visible_row)
        risk_text = f"{overview.risk_score:.1f}" if overview else "--"
        model_text = overview.latest_model.split("/")[-1] if overview and overview.latest_model else "--"
        ticket_text = str(overview.open_ticket_total) if overview else "--"
        values = [
            site.site_id,
            site.site_name,
            str(getattr(site, "group_name", "") or "未分组"),
            site.project_root,
            "启用" if site.enabled else "停用",
            site.note or "-",
            health_status,
            risk_text,
            model_text,
            ticket_text,
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, site.site_id)
            self._registry_table.setItem(visible_row, col, item)
        if select_site_id and site.site_id == select_site_id:
            self._registry_table.selectRow(visible_row)
        visible_row += 1

def _populate_preview_table(self) -> None:
    self._preview_table.setRowCount(0)
    visible_row = 0
    for preview in self._previews:
        if not self._matches_health_filter(enabled=preview.enabled, health_status=preview.health_status):
            continue
        self._preview_table.insertRow(visible_row)
        suggestion = "；".join(preview.suggestions[:2]) if preview.suggestions else "已基本一致"
        values = [
            preview.site_name,
            "有差异" if preview.model_diff else "一致",
            str(preview.camera_policy_diff_count),
            str(preview.alert_rule_diff_count),
            preview.health_status,
            preview.last_synced_at or "未同步",
            suggestion,
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, preview.site_id)
            self._preview_table.setItem(visible_row, col, item)
        visible_row += 1

def _populate_three_way_table(self) -> None:
    self._three_way_table.setRowCount(0)
    visible_row = 0
    for diff in self._three_way_diffs:
        current_site = next((site for site in self._sites if site.site_id == diff.target_site_id), None)
        if current_site is not None:
            health_status = self._site_health_status(current_site)
            if not self._matches_health_filter(enabled=current_site.enabled, health_status=health_status):
                continue
        self._three_way_table.insertRow(visible_row)
        values = [
            diff.target_site_name,
            diff.current_vs_baseline_summary,
            diff.pending_vs_baseline_summary,
            diff.pending_vs_current_summary,
            diff.merge_suggestion,
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, diff.target_site_id)
            self._three_way_table.setItem(visible_row, col, item)
        visible_row += 1

def _on_registry_selection_changed(self) -> None:
    site = self._current_site()
    if site is None:
        return
    self._site_name_edit.setText(site.site_name)
    self._site_path_edit.setText(site.project_root)
    self._site_note_edit.setText(site.note)
    self._site_group_edit.setText(str(getattr(site, "group_name", "") or ""))
    self._refresh_detail_text()

def _refresh_detail_text(self) -> None:
    selected_site = self._current_site()
    selected_preview = None
    selected_diff = None
    preview_ids = self._selected_preview_site_ids()
    if preview_ids:
        selected_preview = self._preview_for_site(preview_ids[0])
    elif selected_site is not None:
        selected_preview = self._preview_for_site(selected_site.site_id)
    selected_diff = self._selected_three_way_diff()
    selected_template = next(
        (item for item in self._baseline_templates if item.template_id == self._selected_baseline_template_id()),
        self._baseline_templates[0] if self._baseline_templates else None,
    )
    self._populate_merge_detail_tables()

    lines = ["多站点协同详情", ""]
    if selected_site is not None:
        overview = self._overview_map.get(selected_site.site_id)
        lines.extend(
            [
                "当前站点",
                f"- 站点名称：{selected_site.site_name}",
                f"- 站点分组：{str(getattr(selected_site, 'group_name', '') or '未分组')}",
                f"- 项目路径：{selected_site.project_root}",
                f"- 状态：{'启用' if selected_site.enabled else '停用'}",
                f"- 备注：{selected_site.note or '无'}",
                f"- 健康状态：{overview.risk_level + '风险' if overview else '暂无概览'}",
                f"- 当前模型：{overview.latest_model or '未记录'}" if overview else "- 当前模型：未记录",
                f"- 待处理工单：{overview.open_ticket_total}" if overview else "- 待处理工单：未记录",
                "",
            ]
        )
    else:
        lines.extend(["当前站点", "- 暂未选中注册站点", ""])

    if selected_preview is not None:
        lines.extend(
            [
                "同步预览",
                f"- 目标站点：{selected_preview.site_name}",
                f"- 默认模型：{'存在差异' if selected_preview.model_diff else '一致'}",
                f"- 摄像头策略差异：{selected_preview.camera_policy_diff_count} 条",
                f"- 告警规则差异：{selected_preview.alert_rule_diff_count} 条",
                f"- 上次同步：{selected_preview.last_synced_at or '未同步'}",
                "- 建议：",
                *[f"  - {item}" for item in selected_preview.suggestions[:4]],
                "",
            ]
        )
    else:
        lines.extend(["同步预览", "- 暂无差异预览结果", ""])

    if selected_template is not None:
        lines.extend(
            [
                "基线模板",
                f"- 模板名称：{selected_template.name}",
                f"- 默认模型：{selected_template.default_model_path or '未配置'}",
                f"- 摄像头策略数量：{selected_template.camera_policy_count}",
                f"- 告警规则数量：{selected_template.alert_rule_count}",
                f"- 备注：{selected_template.note or '无'}",
                "",
            ]
        )
    else:
        lines.extend(["基线模板", "- 暂无基线模板，可先点击“保存当前为基线”。", ""])

    if selected_diff is not None:
        lines.extend(
            [
                "三方对比",
                f"- 当前站点 vs 基线：{selected_diff.current_vs_baseline_summary}",
                f"- 待发布版本 vs 基线：{selected_diff.pending_vs_baseline_summary}",
                f"- 待发布版本 vs 当前站点：{selected_diff.pending_vs_current_summary}",
                f"- 合并建议：{selected_diff.merge_suggestion}",
                f"- 推荐组件：{'、'.join(selected_diff.recommended_components) if selected_diff.recommended_components else '无需合并'}",
                f"- 冲突预览：{'、'.join(getattr(selected_diff, 'conflict_items', []) or []) if getattr(selected_diff, 'conflict_items', []) else '无'}",
                f"- 已勾选摄像头项：{len(self._selected_checked_ids(self._camera_diff_table))}",
                f"- 已勾选规则项：{len(self._selected_checked_ids(self._rule_diff_table))}",
                "",
            ]
        )
    else:
        lines.extend(["三方对比", "- 暂无三方对比结果，可先点击“生成三方对比”。", ""])

    lines.extend(
        [
            "筛选与导出",
            f"- 当前健康筛选：{self._current_health_filter()}",
            f"- 最近打开文件：{self._last_open_path or '暂无'}",
            "",
        ]
    )
    lines.append("最近同步记录")
    if self._sync_records:
        for item in self._sync_records[:5]:
            lines.append(
                f"- {item.created_at} | {item.target_site_name} | "
                f"模型{'是' if item.synced_default_model else '否'} / "
                f"策略{'是' if item.synced_camera_policies else '否'} / "
                f"规则{'是' if item.synced_alert_rules else '否'}"
            )
    else:
        lines.append("- 暂无同步记录")
    self._detail_text.setPlainText("\n".join(lines))


_DISPLAY_METHODS = (
    "_populate_merge_detail_tables",
    "_populate_registry_table",
    "_populate_preview_table",
    "_populate_three_way_table",
    "_on_registry_selection_changed",
    "_refresh_detail_text",
)


def install_multi_site_registry_page_display(page_cls) -> None:
    for name in _DISPLAY_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_multi_site_registry_page_display"]
