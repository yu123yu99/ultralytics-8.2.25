from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import acceptance_report_center_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _make_report(tmp_path: Path, report_id: str, generated_at: str, **overrides):
    markdown_path = tmp_path / f"{report_id}.md"
    html_path = tmp_path / f"{report_id}.html"
    pdf_path = tmp_path / f"{report_id}.pdf"
    json_path = tmp_path / f"{report_id}.json"
    for path, content in (
        (markdown_path, "# 验收报告\n"),
        (html_path, "<html></html>"),
        (pdf_path, "pdf"),
        (json_path, "{}"),
    ):
        path.write_text(content, encoding="utf-8")
    data = {
        "report_id": report_id,
        "generated_at": generated_at,
        "markdown_path": str(markdown_path),
        "html_path": str(html_path),
        "pdf_path": str(pdf_path),
        "json_path": str(json_path),
        "summary": "现场交付完成",
        "signature_status": "待签字",
        "signed_by": "",
        "signed_at": "",
        "note": "",
        "archived": False,
        "archive_dir": "",
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_acceptance_report_center_page_can_manage_reports(qtbot, monkeypatch, tmp_path):
    state = [
        _make_report(tmp_path, "report_1", "2026-04-21 12:00:00"),
    ]
    notifications = []
    opened_dirs = []

    def _query(project_root=None, keyword="", signature_status="", archived=None):
        items = list(state)
        if signature_status:
            items = [item for item in items if item.signature_status == signature_status]
        if archived is not None:
            items = [item for item in items if bool(item.archived) == bool(archived)]
        if keyword:
            keyword_text = keyword.lower()
            items = [
                item
                for item in items
                if keyword_text in " ".join(
                    [
                        item.report_id.lower(),
                        item.summary.lower(),
                        item.signed_by.lower(),
                        item.note.lower(),
                    ]
                )
            ]
        return items

    def _preview(record):
        return f"验收报告中心\n签字状态：{record.signature_status}\n签字人：{record.signed_by or '-'}\n备注：{record.note or '-'}"

    def _export(project_root=None):
        record = _make_report(tmp_path, "report_2", "2026-04-21 13:00:00", summary="新增验收报告")
        state.insert(0, record)
        return record

    def _update(report_id, project_root=None, **kwargs):
        for index, item in enumerate(state):
            if item.report_id != report_id:
                continue
            payload = item.__dict__ | kwargs
            payload["signature_status"] = kwargs.get("signature_status", item.signature_status)
            payload["signed_by"] = kwargs.get("signed_by", item.signed_by)
            payload["note"] = kwargs.get("note", item.note)
            if payload["signed_by"] and not payload.get("signed_at"):
                payload["signed_at"] = "2026-04-21 12:30:00"
            updated = SimpleNamespace(**payload)
            state[index] = updated
            return updated
        raise AssertionError("missing report")

    def _archive(report_id, project_root=None):
        archive_dir = tmp_path / "archive" / report_id
        archive_dir.mkdir(parents=True, exist_ok=True)
        return _update(report_id, project_root=project_root, archived=True, archive_dir=str(archive_dir))

    def _bundle(report_ids, project_root=None):
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = bundle_dir / "manifest.md"
        manifest_path.write_text("# 验收报告批量导出\n", encoding="utf-8")
        zip_path = bundle_dir / "bundle.zip"
        zip_path.write_text("zip", encoding="utf-8")
        return SimpleNamespace(
            bundle_dir=str(bundle_dir),
            manifest_path=str(manifest_path),
            zip_path=str(zip_path),
            report_count=len(report_ids),
        )

    monkeypatch.setattr(page_module, "query_field_acceptance_reports", _query)
    monkeypatch.setattr(page_module, "build_field_acceptance_report_preview", _preview)
    monkeypatch.setattr(page_module, "export_field_acceptance_report", _export)
    monkeypatch.setattr(page_module, "update_field_acceptance_report", _update)
    monkeypatch.setattr(page_module, "archive_field_acceptance_report", _archive)
    monkeypatch.setattr(page_module, "export_field_acceptance_report_bundle", _bundle)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_dirs.append(url.toLocalFile()) or True),
    )

    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._generate_btn.text() == "生成新验收报告"
    assert page._bundle_btn.text() == "批量导出"
    assert page._table.rowCount() == 1
    assert page._table.property("empty") is False
    assert "验收报告中心" in page._detail_text.toPlainText()

    page._signature_combo.setCurrentIndex(page._signature_combo.findData("已签字"))
    page._signer_edit.setText("现场负责人")
    page._note_edit.setText("签字通过")
    page._on_save_meta()
    assert notifications[-1] == ("验收报告签字信息已保存", "OK")
    assert "现场负责人" in page._detail_text.toPlainText()

    page._signature_filter_combo.setCurrentIndex(page._signature_filter_combo.findData("已签字"))
    assert page._table.rowCount() == 1

    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)
    page._on_export_bundle()
    assert Path(opened_dirs[-1]) == tmp_path / "bundle"
    assert notifications[-1] == ("已批量导出 1 份验收报告", "OK")

    page._on_archive_report()
    assert notifications[-1] == ("验收报告已归档", "OK")

    page._archive_filter_combo.setCurrentIndex(page._archive_filter_combo.findData("archived"))
    assert page._table.rowCount() == 1

    page._on_generate_report()
    assert page._table.rowCount() == 1
    assert notifications[-1] == ("新的验收报告已生成", "OK")


def test_acceptance_report_center_page_registered_in_navigation_and_layout(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module, "query_field_acceptance_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_field_acceptance_report_preview", lambda record: "")
    monkeypatch.setattr(page_module, "export_field_acceptance_report", lambda **kwargs: _make_report(tmp_path, "report_1", "2026-04-21 12:00:00"))
    monkeypatch.setattr(page_module, "update_field_acceptance_report", lambda report_id, **kwargs: _make_report(tmp_path, report_id, "2026-04-21 12:00:00"))
    monkeypatch.setattr(page_module, "archive_field_acceptance_report", lambda report_id, **kwargs: _make_report(tmp_path, report_id, "2026-04-21 12:00:00", archived=True))
    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_report_bundle",
        lambda report_ids, **kwargs: SimpleNamespace(bundle_dir=str(tmp_path), manifest_path=str(tmp_path / "manifest.md"), zip_path=str(tmp_path / "bundle.zip"), report_count=len(report_ids)),
    )

    nav = NavBar()
    qtbot.addWidget(nav)
    assert "system_ops_center" in nav._buttons
    assert "acceptance_report_center" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "acceptance_report_center" not in manager._lazy_registry
    assert "system_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("acceptance_report_center") == (
        "system_ops_center",
        {"system_ops_tab": "acceptance_report_center"},
    )
    page = manager.acceptance_report_center_page
    assert page is not None
    assert page.__class__.__name__ == "AcceptanceReportCenterPage"
    assert page._table.property("empty") is True
    assert page._table.property("emptyTitle") == "暂无验收报告"
