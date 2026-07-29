from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import camera_health_history_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _make_view():
    return {
        "summary": "周期统计 1 条，最新快照 2026-04-21 12:00:00；当前筛选摄像头：cam_a",
        "latest_checked_at": "2026-04-21 12:00:00",
        "bucket_rows": [
            SimpleNamespace(
                bucket_label="2026-04-21",
                camera_count=1,
                sample_count=2,
                average_score=78.5,
                average_fps=12.3,
                drop_count=3,
                offline_count=0,
                degrade_action_count=1,
            )
        ],
        "latest_records": [
            SimpleNamespace(
                camera_id="cam_a",
                camera_label="A门",
                status="需降级",
                score=62.5,
                fps=4.2,
                drop_count=3,
                degrade_action="建议临时提高置信度阈值",
                checked_at="2026-04-21 12:00:00",
            )
        ],
        "camera_options": [("cam_a", "A门")],
    }


def test_camera_health_history_page_refresh_generate_and_export(qtbot, monkeypatch, tmp_path):
    notifications = []
    opened_dirs = []
    build_calls = []
    monkeypatch.setattr(
        page_module,
        "list_camera_health_camera_options",
        lambda project_root=None: [("cam_a", "A门")],
    )
    monkeypatch.setattr(
        page_module,
        "build_camera_health_history_view",
        lambda **kwargs: build_calls.append(kwargs) or _make_view(),
    )
    monkeypatch.setattr(
        page_module,
        "generate_camera_health_period_report",
        lambda **kwargs: SimpleNamespace(markdown_path=str(tmp_path / "camera_health_daily.md")),
    )
    monkeypatch.setattr(
        page_module,
        "export_camera_health_history_view",
        lambda **kwargs: {
            "markdown_path": str(tmp_path / "exports" / "camera_history.md"),
            "csv_path": str(tmp_path / "exports" / "camera_history.csv"),
            "json_path": str(tmp_path / "exports" / "camera_history.json"),
        },
    )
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

    page = page_module.CameraHealthHistoryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._camera_combo.setCurrentIndex(page._camera_combo.findData("cam_a"))
    page._refresh_view()

    assert page._generate_btn.text() == "生成当前周期报告"
    assert page._export_btn.text() == "导出当前视图"
    assert page._camera_combo.currentData() == "cam_a"
    assert page._trend_table.rowCount() == 1
    assert page._latest_table.rowCount() == 1
    assert "周期统计 1 条" in page._summary_lbl.text()
    assert "A门" in page._detail_text.toPlainText()
    assert build_calls[-1]["camera_id"] == "cam_a"

    page._on_generate_report()
    assert notifications[-1] == ("摄像头健康周期报告已生成", "OK")

    page._on_export_view()
    assert Path(opened_dirs[-1]) == tmp_path / "exports"
    assert notifications[-1] == ("摄像头健康历史已导出", "OK")


def test_camera_health_history_page_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_camera_health_camera_options",
        lambda project_root=None: (_ for _ in ()).throw(OSError("camera options locked")),
    )
    monkeypatch.setattr(page_module, "build_camera_health_history_view", lambda **kwargs: _make_view())

    page = page_module.CameraHealthHistoryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "camera options locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "camera options locked" in page._detail_text.toPlainText()
    assert page._camera_combo.signalsBlocked() is False
    assert page._trend_table.rowCount() == 0
    assert page._latest_table.rowCount() == 0


def test_camera_health_history_page_generate_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module, "list_camera_health_camera_options", lambda project_root=None: [])
    monkeypatch.setattr(page_module, "build_camera_health_history_view", lambda **kwargs: _make_view())
    monkeypatch.setattr(
        page_module,
        "generate_camera_health_period_report",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("period report failed")),
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.CameraHealthHistoryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._on_generate_report()

    assert "period report failed" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "period report failed" in notifications[-1][0]


def test_camera_health_history_page_export_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module, "list_camera_health_camera_options", lambda project_root=None: [])
    monkeypatch.setattr(page_module, "build_camera_health_history_view", lambda **kwargs: _make_view())
    monkeypatch.setattr(
        page_module,
        "export_camera_health_history_view",
        lambda **kwargs: (_ for _ in ()).throw(OSError("export target locked")),
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.CameraHealthHistoryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._on_export_view()

    assert "export target locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "export target locked" in notifications[-1][0]


def test_camera_health_history_page_registered_in_navigation_and_layout(qtbot, monkeypatch):
    monkeypatch.setattr(page_module, "list_camera_health_camera_options", lambda project_root=None: [])
    monkeypatch.setattr(
        page_module,
        "build_camera_health_history_view",
        lambda **kwargs: {
            "summary": "暂无历史数据",
            "latest_checked_at": "",
            "bucket_rows": [],
            "latest_records": [],
            "camera_options": [],
        },
    )

    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "camera_health_history" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "camera_health_history" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("camera_health_history") == (
        "multi_site_ops_center",
        {"multi_site_tab": "camera_health_history"},
    )
    page = manager.camera_health_history_page
    assert page is not None
    assert page.__class__.__name__ == "CameraHealthHistoryPage"
