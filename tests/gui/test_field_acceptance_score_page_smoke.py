from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import field_acceptance_score_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _report(tmp_path, report_id: str, score: float, *, archived: bool = False):
    return SimpleNamespace(
        report_id=report_id,
        generated_at="2026-04-22 10:00:00",
        score=score,
        grade="合格" if score >= 75 else "需整改",
        health_status="通过",
        model_status="通过",
        schedule_status="通过",
        sla_status="通过",
        backup_status="通过",
        markdown_path=str(tmp_path / f"{report_id}.md"),
        html_path=str(tmp_path / f"{report_id}.html"),
        pdf_path=str(tmp_path / f"{report_id}.pdf"),
        json_path=str(tmp_path / f"{report_id}.json"),
        checks=[
            {
                "name": "健康检查",
                "status": "通过",
                "score_delta": 0,
                "detail": "站点状态正常",
                "suggestion": "保持采样",
            }
        ],
        suggestions=["验收评分良好，建议归档。"],
        archived=archived,
        archived_at="2026-04-22 11:00:00" if archived else "",
        archive_dir=str(tmp_path / "archive" / report_id) if archived else "",
    )


def test_field_acceptance_score_page_generates_history_archive_and_export(qtbot, monkeypatch, tmp_path):
    notifications = []
    history = [_report(tmp_path, "score_001", 88.5)]

    def _list_reports(**kwargs):
        return list(history)

    def _generate(**kwargs):
        report = _report(tmp_path, "score_002", 92.0)
        history.insert(0, report)
        return report

    def _archive(report_id, **kwargs):
        for index, report in enumerate(history):
            if report.report_id == report_id:
                history[index] = _report(tmp_path, report_id, report.score, archived=True)
                return history[index]
        raise AssertionError("missing report")

    monkeypatch.setattr(page_module, "list_field_acceptance_score_reports", _list_reports)
    monkeypatch.setattr(page_module, "generate_field_acceptance_score_report", _generate)
    monkeypatch.setattr(page_module, "archive_field_acceptance_score_report", _archive)
    monkeypatch.setattr(
        page_module,
        "export_field_acceptance_score_bundle",
        lambda report_ids, **kwargs: SimpleNamespace(
            bundle_dir=str(tmp_path / "bundle"),
            manifest_path=str(tmp_path / "bundle" / "manifest.md"),
            html_path=str(tmp_path / "bundle" / "manifest.html"),
            pdf_path=str(tmp_path / "bundle" / "manifest.pdf"),
            report_count=len(report_ids),
        ),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.FieldAcceptanceScorePage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._history_table.rowCount() == 1

    page._generate_report()
    assert page._score_card.value_label.text() == "92.0"
    assert page._history_table.rowCount() == 2
    assert "最近 2 次平均" in page._compare_lbl.text()

    page._archive_current_report()
    assert page._history_table.item(0, 6).text() == "已归档"

    page._export_history_bundle()
    assert page._status_lbl.text().startswith("验收评分历史台账已导出")
    assert any("验收评分历史台账已导出" in message for message, _level in notifications)


def test_field_acceptance_score_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "field_acceptance_score" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "field_acceptance_score" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("field_acceptance_score") == (
        "multi_site_ops_center",
        {"multi_site_tab": "field_acceptance_score"},
    )
