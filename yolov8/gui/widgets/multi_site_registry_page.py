#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多站点注册表与同步中心页面。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QTableWidget, QWidget

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.multi_site_registry_page_sections import (
    install_multi_site_registry_page_sections,
)
from yolov8.gui.widgets.multi_site_registry_page_display import (
    install_multi_site_registry_page_display,
)
from yolov8.governance.ops_governance import (
    apply_multi_site_three_way_merge,
    build_multi_site_three_way_diff,
    list_multi_site_baseline_templates,
    list_multi_site_three_way_diffs,
    save_multi_site_baseline_template,
)
from yolov8.utils.ops_feature_hub import (
    build_multi_site_ops_overview,
    build_multi_site_sync_previews,
    export_multi_site_sync_report,
    list_multi_site_registry_sites,
    list_multi_site_sync_records,
    register_multi_site_project,
    save_multi_site_registry_sites,
    sync_multi_site_configuration,
)


logger = logging.getLogger(__name__)


class MultiSiteRegistryPage(QWidget):
    """多站点注册表与同步中心。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._sites = []
        self._previews = []
        self._sync_records = []
        self._baseline_templates = []
        self._three_way_diffs = []
        self._overview_map = {}
        self._navigation_context: dict = {}
        self._last_open_path = ""
        self._build_ui()
        self._refresh_page()

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_center_view(self, message: str) -> None:
        self._sites = []
        self._previews = []
        self._sync_records = []
        self._baseline_templates = []
        self._three_way_diffs = []
        self._overview_map = {}
        self._registry_table.setRowCount(0)
        self._preview_table.setRowCount(0)
        self._three_way_table.setRowCount(0)
        self._camera_diff_table.setRowCount(0)
        self._rule_diff_table.setRowCount(0)
        self._baseline_template_combo.blockSignals(True)
        try:
            self._baseline_template_combo.clear()
            self._baseline_template_combo.addItem("自动选择最新基线", "")
        finally:
            self._baseline_template_combo.blockSignals(False)
        self._detail_text.setPlainText(f"多站点中心刷新失败：{message}")

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[MultiSiteRegistry] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_center_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _report_action_warning(self, message: str) -> None:
        self._set_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")


    def _browse_site_path(self) -> None:
        start_dir = self._site_path_edit.text().strip() or str(Path.cwd())
        path = QFileDialog.getExistingDirectory(self, "选择站点项目根目录", start_dir)
        if path:
            self._site_path_edit.setText(path)

    def _selected_site_ids(self) -> list[str]:
        rows = sorted({item.row() for item in self._registry_table.selectedItems()})
        site_ids: list[str] = []
        for row in rows:
            item = self._registry_table.item(row, 0)
            if item is None:
                continue
            site_id = str(item.data(Qt.ItemDataRole.UserRole) or item.text() or "").strip()
            if site_id:
                site_ids.append(site_id)
        return site_ids

    def _selected_preview_site_ids(self) -> list[str]:
        rows = sorted({item.row() for item in self._preview_table.selectedItems()})
        site_ids: list[str] = []
        for row in rows:
            item = self._preview_table.item(row, 0)
            if item is None:
                continue
            site_id = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
            if site_id:
                site_ids.append(site_id)
        return site_ids

    def _selected_three_way_site_ids(self) -> list[str]:
        rows = sorted({item.row() for item in self._three_way_table.selectedItems()})
        site_ids: list[str] = []
        for row in rows:
            item = self._three_way_table.item(row, 0)
            if item is None:
                continue
            site_id = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
            if site_id:
                site_ids.append(site_id)
        return site_ids

    def _selected_baseline_template_id(self) -> str:
        return str(self._baseline_template_combo.currentData() or "").strip()

    def _selected_three_way_diff(self):
        site_ids = self._selected_three_way_site_ids()
        if site_ids:
            return next((item for item in self._three_way_diffs if item.target_site_id == site_ids[0]), None)
        site = self._current_site()
        if site is not None:
            return next((item for item in self._three_way_diffs if item.target_site_id == site.site_id), None)
        return None

    def _selected_checked_ids(self, table: QTableWidget) -> list[str]:
        selected_ids: list[str] = []
        for row in range(table.rowCount()):
            check_item = table.item(row, 0)
            if check_item is None or check_item.checkState() != Qt.CheckState.Checked:
                continue
            item_id = str(check_item.data(Qt.ItemDataRole.UserRole) or "").strip()
            if item_id:
                selected_ids.append(item_id)
        return selected_ids


    def _select_all_merge_items(self) -> None:
        for table in (self._camera_diff_table, self._rule_diff_table):
            for row in range(table.rowCount()):
                item = table.item(row, 0)
                if item is not None:
                    item.setCheckState(Qt.CheckState.Checked)

    def _select_safe_merge_items(self) -> None:
        for table in (self._camera_diff_table, self._rule_diff_table):
            for row in range(table.rowCount()):
                check_item = table.item(row, 0)
                type_item = table.item(row, 2)
                if check_item is None:
                    continue
                is_conflict = type_item is not None and "冲突" in type_item.text()
                check_item.setCheckState(Qt.CheckState.Unchecked if is_conflict else Qt.CheckState.Checked)

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        self._apply_navigation_context()

    def _apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context:
            return False
        target_site_id = str(context.get("site_id", "") or "")
        target_site_name = str(context.get("site_name", "") or context.get("source_label", "") or "")
        target_group = str(context.get("group_name", "") or "")
        best_row = -1
        best_score = 0
        for row in range(self._registry_table.rowCount()):
            site_id_item = self._registry_table.item(row, 0)
            site_name_item = self._registry_table.item(row, 1)
            group_item = self._registry_table.item(row, 2)
            site_id = str(site_id_item.data(Qt.ItemDataRole.UserRole) if site_id_item else "")
            site_name = str(site_name_item.text() if site_name_item else "")
            group_name = str(group_item.text() if group_item else "")
            score = 0
            if target_site_id and site_id == target_site_id:
                score = max(score, 180)
            if target_site_name and target_site_name in site_name:
                score = max(score, 120)
            if target_group and target_group in group_name:
                score = max(score, 80)
            if score > best_score:
                best_score = score
                best_row = row
        if best_row < 0 or best_score <= 0:
            return False
        self._registry_table.selectRow(best_row)
        self._refresh_detail_text()
        return True

    def _resolve_target_site_ids(self) -> list[str]:
        return self._selected_three_way_site_ids() or self._selected_preview_site_ids() or self._selected_site_ids()

    def _current_health_filter(self) -> str:
        return str(self._health_filter_combo.currentData() or "全部站点")

    def _site_health_status(self, site) -> str:
        overview = self._overview_map.get(site.site_id)
        if overview is not None:
            return overview.risk_level + "风险"
        is_local = False
        try:
            is_local = self._project_root is not None and Path(site.project_root).resolve() == self._project_root.resolve()
        except Exception:
            is_local = False
        if is_local:
            return "本站点"
        return "未巡检"

    def _matches_health_filter(self, *, enabled: bool, health_status: str) -> bool:
        selected = self._current_health_filter()
        if selected in {"", "全部", "全部站点"}:
            return True
        if selected == "仅健康站点":
            return enabled and health_status in {"正常", "低风险", "本站点"}
        if selected == "有风险站点":
            return "中风险" in health_status or "高风险" in health_status or "配置待修复" in health_status
        if selected == "高风险站点":
            return "高风险" in health_status or "配置待修复" in health_status
        if selected == "停用站点":
            return not enabled
        return selected in health_status

    def _apply_health_filter(self, *_args) -> None:
        self._populate_registry_table()
        self._populate_preview_table()
        self._populate_three_way_table()
        self._refresh_detail_text()

    def _current_site(self):
        site_ids = self._selected_site_ids()
        if not site_ids:
            return None
        selected = site_ids[0]
        for site in self._sites:
            if site.site_id == selected:
                return site
        return None

    def _preview_for_site(self, site_id: str):
        for item in self._previews:
            if item.site_id == site_id:
                return item
        return None

    def _collect_site_inputs(self) -> tuple[str, Path, str, str] | None:
        site_name = self._site_name_edit.text().strip()
        site_path_text = self._site_path_edit.text().strip()
        note = self._site_note_edit.text().strip()
        group_name = self._site_group_edit.text().strip()
        if not site_path_text:
            ToastNotification.show_message("请先选择站点项目根目录", level="WARN")
            return None
        site_path = Path(site_path_text).expanduser().resolve()
        if not site_path.exists() or not site_path.is_dir():
            ToastNotification.show_message("站点项目路径不存在，请重新选择", level="WARN")
            return None
        return site_name, site_path, note, group_name

    def _add_site(self) -> None:
        collected = self._collect_site_inputs()
        if collected is None:
            return
        site_name, site_path, note, group_name = collected
        site = register_multi_site_project(
            site_name or site_path.name,
            site_path,
            project_root=self._project_root,
            note=note,
            enabled=True,
            group_name=group_name,
        )
        self._refresh_page(select_site_id=site.site_id)
        ToastNotification.show_message(f"站点已加入注册表：{site.site_name}", level="OK")

    def _update_selected_site(self) -> None:
        selected = self._current_site()
        if selected is None:
            ToastNotification.show_message("请先在站点表中选择要更新的站点", level="WARN")
            return
        collected = self._collect_site_inputs()
        if collected is None:
            return
        site_name, site_path, note, group_name = collected
        rows = []
        for site in self._sites:
            if site.site_id == selected.site_id:
                rows.append(
                    {
                        "site_id": site.site_id,
                        "site_name": site_name or selected.site_name,
                        "project_root": str(site_path),
                        "enabled": site.enabled,
                        "group_name": group_name or str(getattr(selected, "group_name", "") or ""),
                        "note": note,
                    }
                )
            else:
                rows.append(site)
        save_multi_site_registry_sites(rows, project_root=self._project_root)
        self._refresh_page(select_site_id=selected.site_id)
        ToastNotification.show_message("选中站点信息已更新", level="OK")

    def _toggle_selected_sites(self) -> None:
        site_ids = set(self._selected_site_ids())
        if not site_ids:
            ToastNotification.show_message("请先选择要启用或停用的站点", level="WARN")
            return
        rows = []
        toggled = 0
        for site in self._sites:
            if site.site_id in site_ids:
                toggled += 1
                rows.append(
                    {
                        "site_id": site.site_id,
                        "site_name": site.site_name,
                        "project_root": site.project_root,
                        "enabled": not site.enabled,
                        "group_name": str(getattr(site, "group_name", "") or ""),
                        "note": site.note,
                    }
                )
            else:
                rows.append(site)
        save_multi_site_registry_sites(rows, project_root=self._project_root)
        self._refresh_page(select_site_id=next(iter(site_ids), ""))
        ToastNotification.show_message(f"已切换 {toggled} 个站点的启停状态", level="OK")

    def _delete_selected_sites(self) -> None:
        site_ids = set(self._selected_site_ids())
        if not site_ids:
            ToastNotification.show_message("请先选择要删除的站点", level="WARN")
            return
        rows = [site for site in self._sites if site.site_id not in site_ids]
        save_multi_site_registry_sites(rows, project_root=self._project_root)
        self._refresh_page()
        ToastNotification.show_message(f"已从注册表删除 {len(site_ids)} 个站点", level="OK")

    def _preview_selected_sites(self) -> None:
        site_ids = self._selected_site_ids()
        try:
            self._previews = build_multi_site_sync_previews(
                project_root=self._project_root,
                target_site_ids=site_ids or None,
            )
        except Exception as exc:
            self._report_action_error("生成多站点差异预览", exc)
            return
        self._populate_preview_table()
        self._refresh_detail_text()
        target_text = f"{len(self._previews)} 个站点"
        self._set_status(f"差异预览已刷新：{target_text}")
        ToastNotification.show_message(f"差异预览已刷新：{target_text}", level="OK")

    def _refresh_baseline_template_combo(self, selected_id: str = "") -> None:
        current_id = selected_id or self._selected_baseline_template_id()
        self._baseline_template_combo.blockSignals(True)
        try:
            self._baseline_template_combo.clear()
            self._baseline_template_combo.addItem("自动选择最新基线", "")
            for template in self._baseline_templates:
                label = (
                    f"{template.name}（模型 {Path(template.default_model_path or '-').name} / "
                    f"策略 {template.camera_policy_count} / 规则 {template.alert_rule_count}）"
                )
                self._baseline_template_combo.addItem(label, template.template_id)
            index = self._baseline_template_combo.findData(current_id)
            self._baseline_template_combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self._baseline_template_combo.blockSignals(False)

    def _save_baseline_template(self) -> None:
        try:
            template = save_multi_site_baseline_template(
                project_root=self._project_root,
                name=self._baseline_name_edit.text().strip(),
                site_group=self._site_group_edit.text().strip(),
                note="通过多站点注册表保存的站点配置基线模板。",
            )
        except Exception as exc:
            self._report_action_error("保存基线模板", exc)
            return
        self._baseline_templates = list(list_multi_site_baseline_templates(project_root=self._project_root, limit=50))
        self._refresh_baseline_template_combo(template.template_id)
        self._baseline_name_edit.setText(template.name)
        self._refresh_detail_text()
        self._set_status(f"已保存站点配置基线：{template.name}")
        ToastNotification.show_message(f"已保存站点配置基线：{template.name}", level="OK")

    def _build_three_way_diff(self) -> None:
        site_ids = self._resolve_target_site_ids()
        try:
            self._three_way_diffs = list(
                build_multi_site_three_way_diff(
                    project_root=self._project_root,
                    template_id=self._selected_baseline_template_id(),
                    target_site_ids=site_ids or None,
                )
            )
        except Exception as exc:
            self._report_action_error("生成三方对比", exc)
            return
        self._populate_three_way_table()
        self._populate_merge_detail_tables()
        self._refresh_detail_text()
        self._set_status(f"站点配置三方对比已生成：{len(self._three_way_diffs)} 个站点")
        ToastNotification.show_message(f"站点配置三方对比已生成：{len(self._three_way_diffs)} 个站点", level="OK")

    def _apply_three_way_merge(self) -> None:
        site_ids = self._selected_three_way_site_ids() or self._resolve_target_site_ids()
        if not site_ids:
            self._report_action_warning("请先选择要合并的站点")
            return
        try:
            records = apply_multi_site_three_way_merge(
                project_root=self._project_root,
                template_id=self._selected_baseline_template_id(),
                target_site_ids=site_ids,
                merge_default_model=self._merge_default_model_cb.isChecked() if hasattr(self, "_merge_default_model_cb") else True,
                selected_camera_ids=self._selected_checked_ids(self._camera_diff_table),
                selected_rule_ids=self._selected_checked_ids(self._rule_diff_table),
            )
        except Exception as exc:
            self._report_action_error("三方对比合并", exc)
            return
        if not records:
            self._set_status("当前没有需要合并的差异项", "StatusWarningLabel")
            ToastNotification.show_message("当前没有需要合并的差异项", level="INFO")
            return
        self._last_open_path = records[0].report_path
        self._refresh_page(select_site_id=records[0].target_site_id)
        ToastNotification.show_message(f"已按三方对比建议完成 {len(records)} 个站点的配置合并", level="OK")

    def _sync_selected_sites(self) -> None:
        site_ids = self._resolve_target_site_ids()
        if not site_ids:
            self._report_action_warning("请先选择要同步的站点")
            return
        try:
            records = sync_multi_site_configuration(
                project_root=self._project_root,
                target_site_ids=site_ids,
                sync_default_model=self._sync_default_model_cb.isChecked(),
                sync_camera_policies=self._sync_camera_policy_cb.isChecked(),
                sync_alert_rules=self._sync_alert_rule_cb.isChecked(),
                note="通过多站点注册表与同步中心同步到选中站点。",
            )
        except Exception as exc:
            self._report_action_error("同步多站点配置", exc)
            return
        if not records:
            self._set_status("当前没有可同步的已启用站点", "StatusWarningLabel")
            ToastNotification.show_message("当前没有可同步的已启用站点", level="INFO")
            return
        self._last_open_path = records[0].report_path
        self._refresh_page(select_site_id=records[0].target_site_id)
        ToastNotification.show_message(f"多站点同步已完成：{len(records)} 个站点", level="OK")

    def _sync_all_sites(self) -> None:
        try:
            records = sync_multi_site_configuration(
                project_root=self._project_root,
                sync_default_model=self._sync_default_model_cb.isChecked(),
                sync_camera_policies=self._sync_camera_policy_cb.isChecked(),
                sync_alert_rules=self._sync_alert_rule_cb.isChecked(),
                note="通过多站点注册表与同步中心同步到全部启用站点。",
            )
        except Exception as exc:
            self._report_action_error("同步全部站点配置", exc)
            return
        if not records:
            self._set_status("当前没有可同步的已启用站点", "StatusWarningLabel")
            ToastNotification.show_message("当前没有可同步的已启用站点", level="INFO")
            return
        self._last_open_path = records[0].report_path
        self._refresh_page(select_site_id=records[0].target_site_id)
        ToastNotification.show_message(f"全部启用站点同步完成：{len(records)} 个站点", level="OK")

    def _export_sync_report(self) -> None:
        try:
            bundle = export_multi_site_sync_report(
                project_root=self._project_root,
                target_site_ids=self._resolve_target_site_ids() or None,
                health_filter=self._current_health_filter(),
            )
        except Exception as exc:
            self._report_action_error("导出多站点筛选报告", exc)
            return
        self._last_open_path = bundle.markdown_path
        self._refresh_detail_text()
        self._set_status(f"多站点筛选报告已导出：{bundle.target_count} 个站点")
        ToastNotification.show_message(
            f"多站点筛选报告已导出：{bundle.target_count} 个站点",
            level="OK",
        )

    def _open_last_report(self) -> None:
        if not self._last_open_path:
            self._report_action_warning("暂无可打开的同步报告")
            return
        path = Path(self._last_open_path)
        if not path.exists():
            self._report_action_warning("最近同步报告不存在，请重新生成")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._set_status("已打开最近同步报告")
            ToastNotification.show_message("已打开最近同步报告", level="OK")
        else:
            message = "打开同步报告失败，请检查系统权限"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _refresh_page(self, *, select_site_id: str = "") -> None:
        try:
            self._sites = list_multi_site_registry_sites(project_root=self._project_root)
            overview_items = build_multi_site_ops_overview(project_root=self._project_root, persist=False)
            self._overview_map = {item.site_id: item for item in overview_items}
            self._previews = build_multi_site_sync_previews(project_root=self._project_root)
            self._sync_records = list_multi_site_sync_records(project_root=self._project_root, limit=20)
            self._baseline_templates = list(list_multi_site_baseline_templates(project_root=self._project_root, limit=50))
            self._three_way_diffs = list(list_multi_site_three_way_diffs(project_root=self._project_root, limit=50))
            self._refresh_baseline_template_combo()
            self._populate_registry_table(select_site_id=select_site_id)
            self._populate_preview_table()
            self._populate_three_way_table()
            self._populate_merge_detail_tables()
            if not self._apply_navigation_context():
                self._refresh_detail_text()
        except Exception as exc:
            self._report_action_error("刷新多站点中心", exc, reset_view=True)
            return
        self._set_status(
            f"多站点中心已刷新：{len(self._sites)} 个注册站点，{len(self._previews)} 个同步预览对象，"
            f"{len(self._three_way_diffs)} 条三方对比记录。"
        )






    def closeEvent(self, event) -> None:
        super().closeEvent(event)


install_multi_site_registry_page_sections(MultiSiteRegistryPage)
install_multi_site_registry_page_display(MultiSiteRegistryPage)

__all__ = ["MultiSiteRegistryPage"]
