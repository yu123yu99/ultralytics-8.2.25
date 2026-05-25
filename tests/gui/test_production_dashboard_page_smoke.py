from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import production_dashboard_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _patch_multi_site(monkeypatch):
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda *args, **kwargs: [
            SimpleNamespace(
                site_name="一号站点",
                risk_level="中",
                risk_score=42.0,
                camera_policy_enabled=2,
                camera_total=3,
                open_ticket_total=1,
            )
        ],
    )


def test_production_dashboard_page_refreshes_snapshot(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    multi_site_calls = []
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda *args, **kwargs: multi_site_calls.append(kwargs)
        or [
            SimpleNamespace(
                site_name="一号站点",
                risk_level="中",
                risk_score=42.0,
                camera_policy_enabled=2,
                camera_total=3,
                open_ticket_total=1,
            )
        ],
    )
    monkeypatch.setattr(
        page_module,
        "build_camera_health_history_preview",
        lambda snapshot_limit=6: "摄像头健康历史中心\n- 2026-04-21 12:00:00 | 平均 FPS 18.5",
    )
    monkeypatch.setattr(
        page_module,
        "build_production_dashboard_snapshot",
        lambda: SimpleNamespace(
            generated_at="2026-04-21 12:00:00",
            camera_policy_enabled=2,
            camera_total=3,
            latest_model="yolov8/weights/site_best.pt",
            model_release_count=4,
            alert_ticket_open=1,
            alert_ticket_total=5,
            latest_validation_model="site_best.pt",
            latest_validation_map50=0.9123,
            best_dataset_name="factory",
            best_dataset_score=93.5,
            schedule_total=2,
            due_schedule_total=1,
            latest_stability_status="稳定",
            latest_backup_dir="runs/site_backups/site_backup_1",
            resource_queue_waiting=2,
            validation_trend=[{"model": "site_best.pt", "mAP50": 0.88}, {"model": "site_best.pt", "mAP50": 0.9123}],
            stability_trend=[{"fps": 18.5, "memory_mb": 512.0, "error_count": 0}],
            alert_top_categories=[{"category": "安全帽", "count": 3}],
            abnormal_cameras=[{"camera_id": "cam_a", "camera_label": "A门", "score": 5, "open_count": 1, "high_count": 1}],
            release_timeline=[
                {
                    "time": "2026-04-21 11:00:00",
                    "stage": "灰度发布",
                    "model": "site_best.pt",
                    "approved_by": "运维主管",
                }
            ],
        ),
    )
    monkeypatch.setattr(
        page_module,
        "evaluate_camera_health_and_degrade",
        lambda **kwargs: [
            SimpleNamespace(camera_label="A门", score=62.5, status="需降级", degrade_action="建议临时将置信度阈值提升到 0.40")
        ],
    )

    page = page_module.ProductionDashboardPage()
    qtbot.addWidget(page)
    page._refresh()

    assert page._camera_card.value_label.text() == "2/3"
    assert page._model_card.value_label.text() == "site_best.pt"
    assert page._ticket_card.value_label.text() == "1/5"
    assert page._validation_card.value_label.text() == "0.9123"
    assert "factory" in page._detail_text.toPlainText()
    assert "验证指标趋势折线" in page._detail_text.toPlainText()
    assert "今日高频告警类别" in page._detail_text.toPlainText()
    assert "异常摄像头榜" in page._detail_text.toPlainText()
    assert "摄像头健康评分" in page._detail_text.toPlainText()
    assert "摄像头健康历史中心" in page._detail_text.toPlainText()
    assert "模型发布状态时间线" in page._detail_text.toPlainText()
    assert "多站点运维总览" in page._detail_text.toPlainText()
    assert multi_site_calls[-1]["persist"] is False
    assert "生产驾驶舱已刷新" in page._status_lbl.text()


def test_production_dashboard_page_support_matrix_visible(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    _patch_multi_site(monkeypatch)
    monkeypatch.setattr(page_module, "build_camera_health_history_preview", lambda snapshot_limit=6: "摄像头健康历史中心")
    monkeypatch.setattr(
        page_module,
        "build_production_dashboard_snapshot",
        lambda: SimpleNamespace(
            generated_at="2026-04-21 12:00:00",
            camera_policy_enabled=1,
            camera_total=1,
            latest_model="yolov8/weights/site_best.pt",
            model_release_count=1,
            alert_ticket_open=0,
            alert_ticket_total=0,
            latest_validation_model="site_best.pt",
            latest_validation_map50=0.9,
            best_dataset_name="factory",
            best_dataset_score=90.0,
            schedule_total=0,
            due_schedule_total=0,
            latest_stability_status="稳定",
            latest_backup_dir="",
            resource_queue_waiting=0,
            validation_trend=[],
            stability_trend=[],
            alert_top_categories=[],
            abnormal_cameras=[],
            release_timeline=[],
        ),
    )
    monkeypatch.setattr(page_module, "evaluate_camera_health_and_degrade", lambda **kwargs: [])

    page = page_module.ProductionDashboardPage()
    qtbot.addWidget(page)
    page._refresh()

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_production_dashboard_can_run_stability_inspection(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    _patch_multi_site(monkeypatch)
    monkeypatch.setattr(page_module, "build_camera_health_history_preview", lambda snapshot_limit=6: "摄像头健康历史中心")
    monkeypatch.setattr(
        page_module,
        "build_production_dashboard_snapshot",
        lambda: SimpleNamespace(
            generated_at="2026-04-21 12:00:00",
            camera_policy_enabled=0,
            camera_total=0,
            latest_model="",
            model_release_count=0,
            alert_ticket_open=0,
            alert_ticket_total=0,
            latest_validation_model="",
            latest_validation_map50=0.0,
            best_dataset_name="",
            best_dataset_score=0.0,
            schedule_total=0,
            due_schedule_total=0,
            latest_stability_status="未巡检",
            latest_backup_dir="",
            resource_queue_waiting=0,
            validation_trend=[],
            stability_trend=[],
            alert_top_categories=[],
            abnormal_cameras=[],
            release_timeline=[],
        ),
    )
    inspections = []
    monkeypatch.setattr(
        page_module,
        "run_stability_inspection",
        lambda **kwargs: inspections.append(kwargs)
        or SimpleNamespace(report_path="runs/ops_center/stability_reports/stability.md"),
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.ProductionDashboardPage()
    qtbot.addWidget(page)
    page.feed_stats({"fps": 18.5})
    page._on_run_stability()

    assert inspections and inspections[-1]["fps"] == 18.5
    assert notifications[-1][1] == "OK"
    assert "稳定性巡检已完成" in notifications[-1][0]


def test_production_dashboard_can_generate_period_and_audit_reports(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    _patch_multi_site(monkeypatch)
    monkeypatch.setattr(page_module, "build_camera_health_history_preview", lambda snapshot_limit=6: "摄像头健康历史中心")
    monkeypatch.setattr(
        page_module,
        "build_production_dashboard_snapshot",
        lambda: SimpleNamespace(
            generated_at="2026-04-21 12:00:00",
            camera_policy_enabled=0,
            camera_total=0,
            latest_model="",
            model_release_count=0,
            alert_ticket_open=0,
            alert_ticket_total=0,
            latest_validation_model="",
            latest_validation_map50=0.0,
            best_dataset_name="",
            best_dataset_score=0.0,
            schedule_total=0,
            due_schedule_total=0,
            latest_stability_status="未巡检",
            latest_backup_dir="",
            resource_queue_waiting=0,
            validation_trend=[],
            stability_trend=[],
            alert_top_categories=[],
            abnormal_cameras=[],
            release_timeline=[],
        ),
    )
    samples = []
    periods = []
    monkeypatch.setattr(page_module, "record_stability_sample", lambda **kwargs: samples.append(kwargs))
    monkeypatch.setattr(
        page_module,
        "generate_stability_period_report",
        lambda period="daily": periods.append(period)
        or SimpleNamespace(report_path=f"runs/ops_center/stability_{period}.md"),
    )
    monkeypatch.setattr(
        page_module,
        "export_production_audit_report",
        lambda: SimpleNamespace(markdown_path="runs/ops_center/audit_reports/audit.md"),
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.ProductionDashboardPage()
    qtbot.addWidget(page)
    page._on_generate_stability_report()
    page._on_export_audit_report()

    assert samples
    assert periods == ["daily", "weekly"]
    assert notifications[-2][1] == "OK"
    assert "稳定性日报/周报已生成" in notifications[-2][0]
    assert notifications[-1] == ("生产审计报告已导出：runs/ops_center/audit_reports/audit.md", "OK")


def test_production_dashboard_can_apply_camera_health_degrade(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    _patch_multi_site(monkeypatch)
    monkeypatch.setattr(page_module, "build_camera_health_history_preview", lambda snapshot_limit=6: "摄像头健康历史中心")
    monkeypatch.setattr(
        page_module,
        "build_production_dashboard_snapshot",
        lambda: SimpleNamespace(
            generated_at="2026-04-21 12:00:00",
            camera_policy_enabled=1,
            camera_total=1,
            latest_model="",
            model_release_count=0,
            alert_ticket_open=0,
            alert_ticket_total=0,
            latest_validation_model="",
            latest_validation_map50=0.0,
            best_dataset_name="",
            best_dataset_score=0.0,
            schedule_total=0,
            due_schedule_total=0,
            latest_stability_status="未巡检",
            latest_backup_dir="",
            resource_queue_waiting=0,
            validation_trend=[],
            stability_trend=[],
            alert_top_categories=[],
            abnormal_cameras=[],
            release_timeline=[],
        ),
    )
    calls = []
    monkeypatch.setattr(
        page_module,
        "evaluate_camera_health_and_degrade",
        lambda **kwargs: calls.append(kwargs)
        or [SimpleNamespace(camera_label="A门", score=42.0, status="高风险", degrade_action="已暂停该摄像头策略")],
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.ProductionDashboardPage()
    qtbot.addWidget(page)
    page.feed_stats({"fps": 2.0, "drop_count": 3}, cam_id=0)
    page._on_camera_health_degrade()

    assert calls[-2]["apply_degrade"] is True
    assert notifications[-1] == ("摄像头健康降级已完成，1 路需要关注", "WARN")


def test_production_dashboard_can_open_camera_health_history(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    _patch_multi_site(monkeypatch)
    monkeypatch.setattr(page_module, "build_camera_health_history_preview", lambda snapshot_limit=6: "摄像头健康历史中心\n- 日报已生成")
    monkeypatch.setattr(
        page_module,
        "build_production_dashboard_snapshot",
        lambda: SimpleNamespace(
            generated_at="2026-04-21 12:00:00",
            camera_policy_enabled=0,
            camera_total=0,
            latest_model="",
            model_release_count=0,
            alert_ticket_open=0,
            alert_ticket_total=0,
            latest_validation_model="",
            latest_validation_map50=0.0,
            best_dataset_name="",
            best_dataset_score=0.0,
            schedule_total=0,
            due_schedule_total=0,
            latest_stability_status="未巡检",
            latest_backup_dir="",
            resource_queue_waiting=0,
            validation_trend=[],
            stability_trend=[],
            alert_top_categories=[],
            abnormal_cameras=[],
            release_timeline=[],
        ),
    )
    monkeypatch.setattr(page_module, "evaluate_camera_health_and_degrade", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "generate_camera_health_period_report",
        lambda period="daily": SimpleNamespace(markdown_path=f"runs/ops_center/camera_health_{period}.md"),
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.ProductionDashboardPage()
    qtbot.addWidget(page)
    page._on_open_camera_health_history()

    assert "摄像头健康历史中心" in page._detail_text.toPlainText()
    assert notifications[-1] == ("摄像头健康历史中心已打开", "OK")


def test_production_dashboard_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)

    assert "production_dashboard" in nav._buttons
    assert nav._buttons["production_dashboard"].toolTip() == "生产驾驶舱"

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "production_dashboard" in manager._lazy_registry
