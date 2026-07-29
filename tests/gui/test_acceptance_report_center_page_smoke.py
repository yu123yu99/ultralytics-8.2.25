import json
from pathlib import Path
import time
from types import SimpleNamespace

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import acceptance_report_center_page as page_module
from yolov8.gui.widgets.acceptance_report_lifecycle_worker import (
    AcceptanceReportLifecycleThread,
)
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.governance.field_acceptance_report_config import FieldAcceptanceReportSettings
from yolov8.governance.field_acceptance_report_repository import (
    FieldAcceptanceReportDraft,
    persist_field_acceptance_report,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.ops_feature_hub_records_core import FieldAcceptanceReport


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


def _install_acceptance_dependencies(monkeypatch, tmp_path, *, reports=None, bundle=None):
    reports = list(reports) if reports is not None else [_make_report(tmp_path, "report_1", "2026-04-21 12:00:00")]
    bundle = bundle or SimpleNamespace(
        bundle_dir=str(tmp_path / "bundle"),
        manifest_path=str(tmp_path / "bundle" / "manifest.md"),
        zip_path=str(tmp_path / "bundle" / "bundle.zip"),
        report_count=len(reports),
    )
    monkeypatch.setattr(page_module, "query_field_acceptance_reports", lambda **_kwargs: list(reports))
    monkeypatch.setattr(
        page_module,
        "build_field_acceptance_report_preview",
        lambda record: f"验收报告中心\n签字状态：{record.signature_status}\n备注：{record.note or '-'}",
    )
    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_report",
        lambda **_kwargs: reports[0] if reports else _make_report(tmp_path, "report_generated", "2026-04-21 13:00:00"),
    )
    monkeypatch.setattr(page_module, "update_field_acceptance_report", lambda report_id, **_kwargs: reports[0])
    monkeypatch.setattr(
        page_module,
        "archive_field_acceptance_report",
        lambda report_id, **_kwargs: SimpleNamespace(**(reports[0].__dict__ | {"archived": True})),
    )
    monkeypatch.setattr(page_module, "export_field_acceptance_report_bundle", lambda report_ids, **_kwargs: bundle)
    monkeypatch.setattr(page_module.QDesktopServices, "openUrl", staticmethod(lambda _url: True))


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

    def _bundle(report_ids, project_root=None, **_kwargs):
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
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)
    assert notifications[-1] == ("验收报告签字信息已保存", "OK")
    assert "现场负责人" in page._detail_text.toPlainText()

    page._signature_filter_combo.setCurrentIndex(page._signature_filter_combo.findData("已签字"))
    assert page._table.rowCount() == 1

    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)
    page._on_export_bundle()
    qtbot.waitUntil(lambda: page._bundle_thread is None, timeout=3000)
    assert Path(opened_dirs[-1]) == tmp_path / "bundle"
    assert notifications[-1] == ("已批量导出 1 份验收报告", "OK")

    page._on_archive_report()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)
    assert notifications[-1] == ("验收报告已归档", "OK")

    page._archive_filter_combo.setCurrentIndex(page._archive_filter_combo.findData("archived"))
    assert page._table.rowCount() == 1

    page._on_generate_report()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)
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


def test_acceptance_report_center_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    assert page._table.rowCount() == 1

    def _raise_refresh_error(**_kwargs):
        raise RuntimeError("acceptance index locked")

    monkeypatch.setattr(page_module, "query_field_acceptance_reports", _raise_refresh_error)

    page._refresh_reports()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "刷新验收报告台账失败" in page._status_lbl.text()
    assert "acceptance index locked" in page._status_lbl.text()
    assert page._table.rowCount() == 0
    assert "acceptance index locked" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_generate_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_generate_error(**_kwargs):
        raise RuntimeError("export worker failed")

    monkeypatch.setattr(page_module, "export_field_acceptance_report", _raise_generate_error)

    page._on_generate_report()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "生成验收报告失败" in page._status_lbl.text()
    assert "export worker failed" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_save_meta_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    def _raise_update_error(*_args, **_kwargs):
        raise RuntimeError("signature store locked")

    monkeypatch.setattr(page_module, "update_field_acceptance_report", _raise_update_error)

    page._on_save_meta()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "保存验收报告签字信息失败" in page._status_lbl.text()
    assert "signature store locked" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_archive_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    def _raise_archive_error(*_args, **_kwargs):
        raise RuntimeError("archive target readonly")

    monkeypatch.setattr(page_module, "archive_field_acceptance_report", _raise_archive_error)

    page._on_archive_report()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "归档验收报告失败" in page._status_lbl.text()
    assert "archive target readonly" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_open_pdf_failure_reports_status(qtbot, monkeypatch, tmp_path):
    report = _make_report(tmp_path, "report_1", "2026-04-21 12:00:00", pdf_path=str(tmp_path / "missing.pdf"))
    _install_acceptance_dependencies(monkeypatch, tmp_path, reports=[report])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    page._on_open_pdf_dir()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "当前报告尚未生成 PDF" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_open_archive_failure_reports_status(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    page._on_open_archive_dir()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "当前报告尚未归档" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_export_bundle_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)

    def _raise_bundle_error(*_args, **_kwargs):
        raise RuntimeError("bundle writer locked")

    monkeypatch.setattr(page_module, "export_field_acceptance_report_bundle", _raise_bundle_error)

    page._on_export_bundle()
    qtbot.waitUntil(lambda: page._bundle_thread is None, timeout=3000)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "批量导出验收报告失败" in page._status_lbl.text()
    assert "bundle writer locked" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_acceptance_report_center_without_selection_reports_warning(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path, reports=[])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._on_save_meta()
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先选择一份验收报告" in page._status_lbl.text()

    page._on_export_bundle()
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先勾选需要批量导出的报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_acceptance_report_center_navigation_miss_reports_warning(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page.apply_navigation_context({"report_id": "missing_report"})

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "未找到深链上下文对应的验收报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_acceptance_bundle_export_keeps_qt_event_loop_responsive(
    qtbot,
    monkeypatch,
    tmp_path,
):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    timer_fired = []

    def _slow_export(report_ids, *, should_cancel, progress, **_kwargs):
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            if should_cancel():
                raise InterruptedError("cancelled")
            time.sleep(0.01)
        progress(100, "done")
        return SimpleNamespace(
            bundle_dir=str(tmp_path / "bundle"),
            manifest_path=str(tmp_path / "manifest.md"),
            zip_path=str(tmp_path / "bundle.zip"),
            report_count=len(report_ids),
        )

    monkeypatch.setattr(page_module, "export_field_acceptance_report_bundle", _slow_export)
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)
    QTimer.singleShot(50, lambda: timer_fired.append(True))

    started = time.perf_counter()
    page._on_export_bundle()
    handler_elapsed = time.perf_counter() - started

    assert handler_elapsed < 0.2
    qtbot.waitUntil(lambda: bool(timer_fired), timeout=1000)
    assert page._bundle_thread is not None
    qtbot.waitUntil(lambda: page._bundle_thread is None, timeout=3000)
    assert page._bundle_progress.value() == 100


def test_acceptance_lifecycle_keeps_qt_event_loop_responsive(
    qtbot,
    monkeypatch,
    tmp_path,
):
    _install_acceptance_dependencies(monkeypatch, tmp_path)
    timer_fired = []
    record = _make_report(tmp_path, "report_slow", "2026-07-22 18:00:00")

    def _slow_generate(*, should_cancel, progress, **_kwargs):
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            if should_cancel():
                raise InterruptedError("cancelled")
            time.sleep(0.01)
        progress(100, "done")
        return record

    monkeypatch.setattr(page_module, "export_field_acceptance_report", _slow_generate)
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    QTimer.singleShot(50, lambda: timer_fired.append(True))

    started = time.perf_counter()
    page._on_generate_report()
    handler_elapsed = time.perf_counter() - started

    assert handler_elapsed < 0.2
    qtbot.waitUntil(lambda: bool(timer_fired), timeout=1000)
    assert page._lifecycle_thread is not None
    assert page._table.isEnabled() is False
    assert page._signer_edit.isEnabled() is False
    assert page._generate_btn.isEnabled() is True
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)
    assert page._bundle_progress.value() == 100
    assert page._table.isEnabled() is True
    assert page._signer_edit.isEnabled() is True


def test_acceptance_lifecycle_can_be_cancelled(qtbot, monkeypatch, tmp_path):
    _install_acceptance_dependencies(monkeypatch, tmp_path)

    def _cancellable_generate(*, should_cancel, **_kwargs):
        while not should_cancel():
            time.sleep(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_report",
        _cancellable_generate,
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._on_generate_report()
    qtbot.waitUntil(
        lambda: page._lifecycle_thread is not None and page._lifecycle_thread.isRunning(),
        timeout=1000,
    )

    page._on_generate_report()

    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=3000)
    assert "已取消" in page._status_lbl.text()
    assert page._generate_btn.text() == "生成新验收报告"
    assert page._generate_btn.isEnabled()


def test_acceptance_lifecycle_reports_normal_return_as_committed(qtbot):
    completed = []
    cancelled = []

    def _commit_after_cancel(*, should_cancel):
        while not should_cancel():
            time.sleep(0.01)
        return "committed"

    thread = AcceptanceReportLifecycleThread(_commit_after_cancel)
    thread.completed.connect(completed.append)
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=1000)
    thread.cancel()

    qtbot.waitUntil(lambda: bool(completed), timeout=3000)
    assert completed == ["committed"]
    assert cancelled == []
    assert thread.wait(1000)


def test_acceptance_report_center_shutdown_reaps_lifecycle_thread(
    qtbot,
    monkeypatch,
    tmp_path,
):
    _install_acceptance_dependencies(monkeypatch, tmp_path)

    def _cancellable_generate(*, should_cancel, **_kwargs):
        while not should_cancel():
            time.sleep(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_report",
        _cancellable_generate,
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._on_generate_report()
    qtbot.waitUntil(
        lambda: page._lifecycle_thread is not None and page._lifecycle_thread.isRunning(),
        timeout=1000,
    )

    assert page.shutdown_background_tasks() is True
    assert page._lifecycle_thread is None


def test_acceptance_report_center_runs_real_metadata_and_archive_transactions(
    qtbot,
    monkeypatch,
    tmp_path,
):
    settings = FieldAcceptanceReportSettings(
        output_dir=tmp_path / "runs" / "ops_center" / "field_acceptance_reports",
        archive_dir_name="archive",
        staging_dir_name=".field_acceptance_report_staging",
        lock_filename=".field-acceptance-report.lock",
        lock_timeout_ms=10_000,
        lock_poll_ms=10,
        max_records=100,
        io_chunk_bytes=16,
        retry=FilesystemRetrySettings(attempts=1, delay_seconds=0),
    )
    record = persist_field_acceptance_report(
        FieldAcceptanceReportDraft(
            generated_at="2026-07-22 18:30:00",
            summary="真实事务验收",
            health_failures=0,
            camera_count=1,
            alert_rule_count=1,
            backup_count=1,
            markdown_text="# 真实事务验收\n",
            html_text="<html><body>真实事务验收</body></html>",
            pdf_title="真实事务验收",
            pdf_lines=["真实事务验收"],
            json_extra={"source": "gui-test"},
        ),
        project_root=tmp_path,
        settings=settings,
    )
    monkeypatch.setattr(page_module.ToastNotification, "show_message", staticmethod(lambda *_args, **_kwargs: None))
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    assert page._select_report(record.report_id)
    page._signature_combo.setCurrentIndex(page._signature_combo.findData("已签字"))
    page._signer_edit.setText("现场负责人")
    page._note_edit.setText("真实链路通过")

    page._on_save_meta()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=5000)
    payload = json.loads(Path(record.json_path).read_text(encoding="utf-8"))
    assert payload["signed_by"] == "现场负责人"
    assert payload["note"] == "真实链路通过"

    page._on_archive_report()
    qtbot.waitUntil(lambda: page._lifecycle_thread is None, timeout=5000)
    archived = next(item for item in page._reports if item.report_id == record.report_id)
    assert archived.archived is True
    assert sorted(path.suffix for path in Path(archived.archive_dir).iterdir()) == [
        ".html",
        ".json",
        ".md",
        ".pdf",
    ]


def test_acceptance_bundle_export_can_be_cancelled(
    qtbot,
    monkeypatch,
    tmp_path,
):
    _install_acceptance_dependencies(monkeypatch, tmp_path)

    def _cancellable_export(*_args, should_cancel, **_kwargs):
        while not should_cancel():
            time.sleep(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_report_bundle",
        _cancellable_export,
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)
    page._on_export_bundle()
    qtbot.waitUntil(
        lambda: page._bundle_thread is not None and page._bundle_thread.isRunning(),
        timeout=1000,
    )

    page._on_export_bundle()

    qtbot.waitUntil(lambda: page._bundle_thread is None, timeout=3000)
    assert "已取消" in page._status_lbl.text()
    assert page._bundle_btn.text() == "批量导出"
    assert page._bundle_btn.isEnabled()


def test_acceptance_report_center_shutdown_reaps_export_thread(
    qtbot,
    monkeypatch,
    tmp_path,
):
    _install_acceptance_dependencies(monkeypatch, tmp_path)

    def _cancellable_export(*_args, should_cancel, **_kwargs):
        while not should_cancel():
            time.sleep(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_report_bundle",
        _cancellable_export,
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)
    page._on_export_bundle()
    qtbot.waitUntil(
        lambda: page._bundle_thread is not None and page._bundle_thread.isRunning(),
        timeout=1000,
    )

    assert page.shutdown_background_tasks() is True
    assert page._bundle_thread is None


def test_acceptance_report_center_runs_real_transactional_bundle_export(
    qtbot,
    monkeypatch,
    tmp_path,
):
    markdown = tmp_path / "acceptance.md"
    payload = tmp_path / "acceptance.json"
    markdown.write_text("# acceptance\n", encoding="utf-8")
    payload.write_text("{}", encoding="utf-8")
    report = FieldAcceptanceReport(
        report_id="report_real",
        generated_at="2026-07-22 16:00:00",
        markdown_path=str(markdown),
        json_path=str(payload),
        summary="real export",
    )
    monkeypatch.setattr(page_module, "query_field_acceptance_reports", lambda **_kwargs: [report])
    monkeypatch.setattr(
        page_module,
        "build_field_acceptance_report_preview",
        lambda _record: "preview",
    )
    monkeypatch.setattr(
        "yolov8.utils.ops_acceptance_gate_field.list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    opened_dirs = []
    monkeypatch.setattr(
        page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_dirs.append(url.toLocalFile()) or True),
    )
    page = page_module.AcceptanceReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.item(0, 0).setCheckState(page_module.Qt.CheckState.Checked)

    page._on_export_bundle()

    qtbot.waitUntil(lambda: page._bundle_thread is None, timeout=5000)
    assert len(opened_dirs) == 1
    bundle_dir = Path(opened_dirs[0])
    assert bundle_dir.is_dir()
    assert (bundle_dir.parent / f"{bundle_dir.name}.zip").is_file()
    assert (bundle_dir / "acceptance_bundle_manifest.json").is_file()
    assert page._bundle_progress.value() == 100
    assert not list(tmp_path.rglob(".field_acceptance_bundle_staging"))
