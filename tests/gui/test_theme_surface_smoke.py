import types

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage, QPalette
from PySide6.QtWidgets import QFrame, QLabel, QGroupBox, QPushButton, QScrollArea, QTabWidget, QWidget

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.dialogs.dataset_factory_dialog import DatasetFactoryDialog
from yolov8.gui.dialogs.dataset_version_dialog import DataIngestVersionDialog
from yolov8.gui.dialogs.drift_tracker_dialog import DriftTrackerDialog
from yolov8.gui.dialogs.label_cleaner_dialog import LabelCleanerDialog
from yolov8.gui.dialogs.precision_align_dialog import PrecisionAlignDialog
from yolov8.gui.dialogs.pseudo_label_dialog import PseudoLabelDialog
from yolov8.gui.dialogs.remote_sync_dialog import RemoteSyncDialog
from yolov8.gui.widgets.api_server_page import ApiServerPage
from yolov8.gui.widgets import alert_rule_page as alert_rule_page_module
from yolov8.gui.widgets import audit_log_page as audit_log_page_module
from yolov8.gui.widgets.attention_page import AttentionPage
from yolov8.gui.widgets.automl_page import AutoMLPage
from yolov8.gui.widgets.calibration_page import CalibrationPage
from yolov8.gui.widgets.cluster_page import ClusterPage
from yolov8.gui.widgets.compression_page import CompressionPage
from yolov8.gui.widgets.dataset_mix_page import DatasetMixPage
from yolov8.gui.widgets.dataset_page import DatasetPage
from yolov8.gui.widgets import dataset_page_traffic_intersection_tab
from yolov8.gui.widgets import dataset_page_workers_synthesis
from yolov8.gui.widgets.distill_page import DistillPage
from yolov8.gui.widgets.incremental_train_page import IncrementalTrainPage
from yolov8.gui.widgets.manual_annotation_tab import ManualAnnotationTab
from yolov8.gui.widgets.model_library_page import ModelLibraryPage
from yolov8.gui.widgets.model_library_page_helpers import build_model_detail_html
from yolov8.gui.widgets.notification_hub_page import NotificationHubPage
from yolov8.gui.widgets.profiler_page import ProfilerPage
from yolov8.gui.widgets.prune_page import PrunePage
from yolov8.gui.widgets import project_health_page as project_health_page_module
from yolov8.gui.widgets.quantize_page import QuantizePage
from yolov8.gui.widgets import runtime_guard_page as runtime_guard_page_module
from yolov8.gui.widgets.security_hub_page import SecurityHubPage
from yolov8.gui.widgets.settings_page import SettingsPage
from yolov8.gui.widgets.settings_page_helpers import _make_group
from yolov8.gui.widgets.validate_page import ValidatePage
from yolov8.utils.model_artifacts import UnifiedModelRecord


def _dark_pixel_ratio(widget, *, threshold: float = 120.0) -> float:
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    dark_pixels = 0
    total_pixels = image.width() * image.height()
    for y in range(image.height()):
        for x in range(image.width()):
            color = QColor(image.pixel(x, y))
            luminance = 0.2126 * color.red() + 0.7152 * color.green() + 0.0722 * color.blue()
            dark_pixels += luminance < threshold
    return dark_pixels / max(total_pixels, 1)


def _show_dataset_tab(page: DatasetPage, tab_id: str, qapp) -> None:
    page._dataset_tabs.setCurrentIndex(page._dataset_tab_ids.index(tab_id))
    qapp.processEvents()


def test_dataset_tab_root_follows_dark_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center"))
    page = None
    try:
        page = DatasetPage()
        qtbot.addWidget(page)
        page.resize(900, 600)
        page.show()
        qapp.processEvents()

        tab_page = page._dataset_tabs.currentWidget()
        assert tab_page.property("datasetTabPage") is True
        assert _dark_pixel_ratio(tab_page) > 0.8
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_scroll_wrapped_page_roots_follow_dark_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center"))
    top_level_scroll = QScrollArea()
    top_level_scroll.setObjectName("TopLevelPageScrollArea")
    top_level_scroll.setWidgetResizable(True)
    top_level_page = QWidget()
    top_level_page.setProperty("topLevelPage", True)
    top_level_page.setMinimumSize(620, 340)
    top_level_scroll.setWidget(top_level_page)
    center_scroll = QScrollArea()
    center_scroll.setObjectName("CenterTabScrollArea")
    center_scroll.setWidgetResizable(True)
    center_page = QWidget()
    center_page.setProperty("centerTabPage", True)
    center_page.setMinimumSize(620, 340)
    center_scroll.setWidget(center_page)
    try:
        for scroll in (top_level_scroll, center_scroll):
            qtbot.addWidget(scroll)
            scroll.resize(640, 360)
            scroll.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(top_level_scroll.viewport()) > 0.9
        assert _dark_pixel_ratio(top_level_page) > 0.9
        assert _dark_pixel_ratio(center_scroll.viewport()) > 0.9
        assert _dark_pixel_ratio(center_page) > 0.9
    finally:
        top_level_scroll.close()
        center_scroll.close()
        qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


@pytest.mark.parametrize(
    ("page_type", "surface_name"),
    [
        (ApiServerPage, "_log_edit"),
        (DistillPage, "_log"),
        (IncrementalTrainPage, "_log_edit"),
    ],
)
def test_workflow_logs_follow_light_theme(qtbot, qapp, page_type, surface_name):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = page_type()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        surface = getattr(page, surface_name)
        assert _dark_pixel_ratio(surface.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_validate_page_scroll_surface_follows_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = ValidatePage()
        qtbot.addWidget(page)
        page.resize(1000, 720)
        page.show()
        qapp.processEvents()

        assert page._content_scroll.objectName() == "ValidatePageScrollArea"
        assert page._content_scroll.widget().objectName() == "ValidatePageScrollContent"
        assert _dark_pixel_ratio(page._content_scroll.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_validate_report_preview_surface_follows_active_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    page = None
    dialog = None
    try:
        qapp.setStyleSheet(load_stylesheet("command_center_light"))
        page = ValidatePage()
        qtbot.addWidget(page)
        dialog = page._create_report_center_dialog()
        qtbot.addWidget(dialog)
        page._report_preview.setPlainText("模型验证报告\n\nmAP50：0.9200")
        dialog.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._report_preview.viewport()) < 0.08
        assert page._report_preview.palette().color(QPalette.ColorRole.Text).lightness() < 120

        qapp.setStyleSheet(load_stylesheet("command_center"))
        qapp.processEvents()

        assert _dark_pixel_ratio(page._report_preview.viewport()) > 0.85
        assert page._report_preview.palette().color(QPalette.ColorRole.Text).lightness() > 180
    finally:
        if dialog is not None:
            dialog.close()
            qapp.processEvents()
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_alert_rule_surfaces_follow_light_theme(qtbot, qapp, monkeypatch):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        monkeypatch.setattr(
            alert_rule_page_module.AlertRulePage,
            "_init_engine",
            lambda self: None,
        )
        page = alert_rule_page_module.AlertRulePage()
        qtbot.addWidget(page)
        page.resize(1400, 900)
        page.show()
        qapp.processEvents()

        assert page.findChild(QLabel, "AlertRulePageTitle") is not None
        assert page._rule_table.objectName() == "AlertRuleTable"
        assert page._event_log.objectName() == "AlertRuleEventLog"
        assert page._status.objectName() == "MutedText"

        surfaces = [
            page.findChild(QScrollArea),
            page._rule_table.viewport(),
            page._test_class,
            page._test_conf,
            page._replay_start_edit,
            page._replay_end_edit,
            page._replay_camera_combo,
            page._replay_rule_combo,
            page._replay_ticket_edit,
            page._event_log.viewport(),
        ]
        for surface in surfaces:
            if surface is not None:
                assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


@pytest.mark.parametrize(
    ("save_result", "expected_object_name"),
    [(True, "StatusSuccessLabel"), (False, "StatusErrorLabel")],
)
def test_alert_rule_save_status_uses_theme_object_name(
    qtbot,
    monkeypatch,
    save_result,
    expected_object_name,
):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage,
        "_init_engine",
        lambda self: None,
    )
    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)
    page._engine = type("Engine", (), {"save_rules": lambda self: save_result})()

    page._on_save_rules()

    assert page._status.objectName() == expected_object_name
    assert not page._status.styleSheet()


def test_alert_rule_event_html_inherits_theme_text_color(qtbot, monkeypatch):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage,
        "_init_engine",
        lambda self: None,
    )
    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)
    event = types.SimpleNamespace(
        triggered_at=0.0,
        rule_name="未戴安全帽",
        matched_count=1,
        actions_executed=["webhook"],
    )

    html = page._format_event(event)

    assert "color:" not in html


def test_audit_log_surfaces_follow_light_theme(qtbot, qapp, monkeypatch):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        monkeypatch.setattr(
            audit_log_page_module.QTimer,
            "singleShot",
            lambda *_args, **_kwargs: None,
        )
        page = audit_log_page_module.AuditLogPage()
        qtbot.addWidget(page)
        page.resize(1400, 900)
        page.show()
        qapp.processEvents()

        assert page.objectName() == "AuditLogPage"
        assert page.findChild(QLabel, "AuditLogPageTitle") is not None
        assert page._tabs.objectName() == "AuditLogTabs"
        assert page._status_lbl.objectName() == "MutedText"
        assert page._tbl_alerts.objectName() == "AuditLogTable"
        assert page._tbl_dets.objectName() == "AuditLogTable"
        assert page._tbl_ops.objectName() == "AuditLogTable"
        assert page._tbl_tickets.objectName() == "AuditLogTable"

        for widget in [
            page,
            page._tabs,
            page._date_start,
            page._date_end,
            page._proto_combo,
            page._card_alerts,
            page._storage_bar,
            page._ret_log,
        ]:
            assert widget.styleSheet() == ""

        for surface in [
            page._card_alerts,
            page._tbl_alerts.viewport(),
            page._date_start,
            page._date_end,
            page._proto_combo,
            page._storage_bar,
            page._ret_maxdays,
            page._ret_mingb,
            page._ret_interval,
            page._ret_log,
        ]:
            assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_audit_log_query_status_uses_theme_object_name(qtbot, monkeypatch):
    monkeypatch.setattr(
        audit_log_page_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(audit_log_page_module, "list_alert_tickets", lambda: [])
    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)

    page._on_query_done(
        [
            [],
            [],
            [],
            {
                "alert_count": 0,
                "frame_count": 0,
                "avg_inference_ms": 0,
                "protocol_ops": 0,
            },
        ]
    )

    assert page._status_lbl.objectName() == "StatusSuccessLabel"
    assert page._status_lbl.styleSheet() == ""

    page._on_query_done([])

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.styleSheet() == ""


def test_calibration_page_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = CalibrationPage()
        qtbot.addWidget(page)
        page.resize(1200, 760)
        page.show()
        qapp.processEvents()

        assert page.objectName() == "CalibrationPage"
        assert page.findChild(QLabel, "CalibrationPageTitle") is not None
        assert page._preview_lbl.objectName() == "CalibrationPreviewLabel"
        assert page._preview_lbl.parentWidget().objectName() == "CalibrationPreviewPanel"
        assert page._progress_bar.objectName() == "CalibrationProgressBar"
        assert page._result_text.objectName() == "CalibrationResultText"
        assert page._status_lbl.objectName() == "MutedText"

        for widget in [
            page,
            page._preview_lbl,
            page._preview_lbl.parentWidget(),
            page._progress_bar,
            page._cam_idx,
            page._board_w_sb,
            page._board_h_sb,
            page._sq_size_sb,
            page._target_sb,
            page._result_text,
        ]:
            assert widget.styleSheet() == ""

        for surface in [
            page._preview_lbl.parentWidget(),
            page._progress_bar,
            page._cam_idx,
            page._board_w_sb,
            page._board_h_sb,
            page._sq_size_sb,
            page._target_sb,
            page._result_text.viewport(),
        ]:
            assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_calibration_status_uses_theme_object_names(qtbot):
    page = CalibrationPage()
    qtbot.addWidget(page)

    assert page._status_lbl.objectName() == "MutedText"

    page._image_size = (640, 480)
    page._obj_points = [np.zeros((1, 3), dtype=np.float32)]
    page._on_calib_done(
        0.1,
        np.eye(3, dtype=np.float32),
        np.array([[0.0]], dtype=np.float32),
        "标定完成",
    )

    assert page._status_lbl.objectName() == "StatusSuccessLabel"
    assert page._status_lbl.styleSheet() == ""

    page._on_calib_done(0.0, None, None, "标定失败")

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._status_lbl.styleSheet() == ""

    page._on_reset()

    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.styleSheet() == ""


def test_security_hub_content_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = SecurityHubPage()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._audit_table.viewport()) < 0.08

        page._tabs.setCurrentIndex(1)
        qapp.processEvents()
        assert _dark_pixel_ratio(page._scan_log.viewport()) < 0.08
        assert _dark_pixel_ratio(page._vuln_table.viewport()) < 0.08

        page._tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert _dark_pixel_ratio(page._report_display.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


@pytest.mark.parametrize("page_type", [QuantizePage, PrunePage])
def test_optimization_progress_bars_follow_light_theme(qtbot, qapp, page_type):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = page_type()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._progress) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_attention_controls_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = AttentionPage()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        checkbox_color = page._checkboxes["se"].palette().color(QPalette.ColorRole.WindowText)
        assert _dark_pixel_ratio(page._layer_edit) < 0.08
        assert page._modules_scroll.objectName() == "AttentionModulesScroll"
        assert page._modules_surface.objectName() == "AttentionModulesSurface"
        assert _dark_pixel_ratio(page._modules_scroll.viewport()) < 0.08
        assert checkbox_color.value() < 150
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_attention_module_surface_follows_dark_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center"))
    page = None
    try:
        page = AttentionPage()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._modules_scroll.viewport()) > 0.9
        assert _dark_pixel_ratio(page._modules_surface) > 0.9
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


@pytest.mark.parametrize(
    ("is_valid", "expected_object_name"),
    [
        (True, "StatusSuccessLabel"),
        (False, "StatusErrorLabel"),
    ],
)
def test_attention_validation_label_uses_theme_object_name(
    qtbot,
    monkeypatch,
    is_valid,
    expected_object_name,
):
    from yolov8.attention_modules import manager

    monkeypatch.setattr(
        manager,
        "validate_attention_config",
        lambda cfg: (is_valid, "" if is_valid else "invalid attention config"),
    )
    page = AttentionPage()
    qtbot.addWidget(page)
    try:
        page._checkboxes["se"].setChecked(True)
        page._on_validate()

        assert page._validate_lbl.objectName() == expected_object_name
        assert page._validate_lbl.styleSheet() == ""
    finally:
        page.close()


def test_compression_page_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = CompressionPage()
        qtbot.addWidget(page)
        page.resize(1100, 760)
        page.show()
        page._progress.setVisible(True)
        qapp.processEvents()

        checkbox_color = page._chk_quant.palette().color(QPalette.ColorRole.WindowText)
        assert _dark_pixel_ratio(page._progress) < 0.08
        assert _dark_pixel_ratio(page._log_edit.viewport()) < 0.08
        assert _dark_pixel_ratio(page._table.viewport()) < 0.08
        assert checkbox_color.value() < 150
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_profiler_page_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = ProfilerPage()
        qtbot.addWidget(page)
        page.resize(1100, 760)
        page.show()
        page._progress.setVisible(True)
        qapp.processEvents()

        assert _dark_pixel_ratio(page._progress) < 0.08
        assert _dark_pixel_ratio(page._table.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_cluster_page_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = ClusterPage()
        qtbot.addWidget(page)
        page.resize(1200, 820)
        page.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._node_table.viewport()) < 0.08
        assert _dark_pixel_ratio(page._target_ip_edit) < 0.08
        assert _dark_pixel_ratio(page._src_edit) < 0.08
        assert _dark_pixel_ratio(page._task_log.viewport()) < 0.08

        tabs = page.findChild(QTabWidget)
        assert tabs is not None

        tabs.setCurrentIndex(1)
        qapp.processEvents()
        assert _dark_pixel_ratio(page._worker_log.viewport()) < 0.08

        tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert _dark_pixel_ratio(page._key_edit) < 0.08
        assert _dark_pixel_ratio(page._token_edit) < 0.08
        assert _dark_pixel_ratio(page._wl_edit) < 0.08
        assert _dark_pixel_ratio(page._wl_list.viewport()) < 0.08
        assert _dark_pixel_ratio(page._audit_table.viewport()) < 0.08

        tabs.setCurrentIndex(3)
        qapp.processEvents()
        assert _dark_pixel_ratio(page._ha_task_table.viewport()) < 0.08
        assert _dark_pixel_ratio(page._thread_health_table.viewport()) < 0.08
        assert _dark_pixel_ratio(page._reset_thread_id_edit) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_viewer_and_analysis_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = DatasetPage()
        qtbot.addWidget(page)
        page.resize(1220, 840)
        page.show()
        qapp.processEvents()

        _show_dataset_tab(page, "viewer", qapp)
        assert _dark_pixel_ratio(page._vw_list.viewport()) < 0.08
        assert _dark_pixel_ratio(page._vw_img_lbl.parentWidget()) < 0.08

        _show_dataset_tab(page, "analysis", qapp)
        assert _dark_pixel_ratio(page._an_summary) < 0.08
        assert _dark_pixel_ratio(page._an_chart_lbls[0].parentWidget()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_curation_and_ops_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = DatasetPage()
        qtbot.addWidget(page)
        page.resize(1220, 840)
        page.show()
        qapp.processEvents()

        _show_dataset_tab(page, "reorder", qapp)
        assert _dark_pixel_ratio(page._ro_list.viewport()) < 0.08
        assert _dark_pixel_ratio(page._ro_log.viewport()) < 0.08

        _show_dataset_tab(page, "autolabel", qapp)
        assert _dark_pixel_ratio(page._al_progress) < 0.08
        assert _dark_pixel_ratio(page._al_log.viewport()) < 0.08

        _show_dataset_tab(page, "split_merge", qapp)
        assert _dark_pixel_ratio(page._sp_log.viewport()) < 0.08
        assert _dark_pixel_ratio(page._mg_log.viewport()) < 0.08

        _show_dataset_tab(page, "dedup", qapp)
        assert _dark_pixel_ratio(page._dd_progress) < 0.08
        assert _dark_pixel_ratio(page._dd_result.viewport()) < 0.08

        _show_dataset_tab(page, "cluster", qapp)
        assert _dark_pixel_ratio(page._cl_prog) < 0.08
        assert _dark_pixel_ratio(page._cl_img_lbl) < 0.08

        _show_dataset_tab(page, "poisson", qapp)
        assert _dark_pixel_ratio(page._po_prog) < 0.08
        assert _dark_pixel_ratio(page._po_log.viewport()) < 0.08

        _show_dataset_tab(page, "dataset_mix", qapp)
        blend_tab = page._dataset_tabs.currentWidget()
        assert _dark_pixel_ratio(blend_tab._blend_name_a_edit) < 0.08
        assert _dark_pixel_ratio(blend_tab._blend_progress) < 0.08
        assert _dark_pixel_ratio(blend_tab._blend_log.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_factory_list_follows_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = DatasetPage()
        qtbot.addWidget(page)
        page.resize(1220, 840)
        page.show()
        qapp.processEvents()

        _show_dataset_tab(page, "factory", qapp)
        assert _dark_pixel_ratio(page._factory_list.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_auto_matched_label_uses_theme_object_name(qtbot, qapp, monkeypatch, tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    monkeypatch.setattr(
        "yolov8.gui.widgets.dataset_page.QFileDialog.getExistingDirectory",
        lambda *args, **kwargs: str(images_dir),
    )

    page = DatasetPage()
    qtbot.addWidget(page)
    try:
        page._pick_images_dir(
            page._q_img_lbl,
            "_q_img_path",
            page._q_lbl_lbl,
            "_q_lbl_path",
        )

        assert page._q_lbl_lbl.text() == "labels [自动匹配]"
        assert page._q_lbl_lbl.objectName() == "StatusSuccessLabel"
        assert page._q_lbl_lbl.styleSheet() == ""
    finally:
        page.close()


def test_dataset_mix_page_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = DatasetMixPage()
        qtbot.addWidget(page)
        page.resize(1100, 820)
        page.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._rows[0]) < 0.08
        assert _dark_pixel_ratio(page._rows[0]._weight_spin) < 0.08
        assert _dark_pixel_ratio(page._progress) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_mix_output_label_uses_theme_object_name(qtbot, monkeypatch, tmp_path):
    output_dir = tmp_path / "mixed_output"
    output_dir.mkdir()
    monkeypatch.setattr(
        "yolov8.gui.widgets.dataset_mix_page.QFileDialog.getExistingDirectory",
        lambda *args, **kwargs: str(output_dir),
    )

    page = DatasetMixPage()
    qtbot.addWidget(page)
    try:
        page._on_pick_output()

        assert page._out_lbl.text() == output_dir.name
        assert page._out_lbl.toolTip() == str(output_dir)
        assert page._out_lbl.objectName() == "StatusSuccessLabel"
        assert page._out_lbl.styleSheet() == ""
    finally:
        page.close()


def test_manual_annotation_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    tab = None
    try:
        tab = ManualAnnotationTab()
        qtbot.addWidget(tab)
        tab.resize(1100, 760)
        tab.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(tab.list_images.viewport()) < 0.08
        assert _dark_pixel_ratio(tab.scroll_area.viewport()) < 0.08
    finally:
        if tab is not None:
            tab.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_advanced_and_traffic_labels_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = DatasetPage()
        qtbot.addWidget(page)
        page.resize(1220, 840)
        page.show()
        qapp.processEvents()

        _show_dataset_tab(page, "advanced_analytics", qapp)
        advanced_labels = page._dataset_tabs.currentWidget().findChildren(QLabel)
        assert advanced_labels[0].objectName() == "PageTitle"
        assert advanced_labels[1].objectName() == "SectionTitle"
        assert advanced_labels[2].objectName() == "MutedText"
        assert (
            advanced_labels[1].palette().color(QPalette.ColorRole.WindowText).name()
            == "#0066cc"
        )

        _show_dataset_tab(page, "traffic_intersection", qapp)
        source_name = page._traffic_sources_grid.itemAtPosition(1, 1).widget()
        assert source_name.objectName() == "FormLabel"
        assert source_name.palette().color(QPalette.ColorRole.WindowText).name() == "#4b5563"
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_dataset_factory_dialog_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    light_stylesheet = load_stylesheet("command_center_light")
    qapp.setStyleSheet(light_stylesheet)
    dialog = None
    try:
        dialog = DatasetFactoryDialog()
        qtbot.addWidget(dialog)
        dialog.resize(720, 640)
        dialog.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(dialog._cls_scroll.viewport()) < 0.08
        assert _dark_pixel_ratio(dialog._log.viewport()) < 0.08

        scroll_selector = "QScrollArea#FactoryScrollArea"
        block_start = light_stylesheet.index(scroll_selector)
        block_end = light_stylesheet.index("}", block_start)
        scroll_block = light_stylesheet[block_start : block_end + 1]
        assert "#0D1117" not in scroll_block
    finally:
        if dialog is not None:
            dialog.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_cluster_plot_palette_is_loaded_from_gui_defaults(monkeypatch):
    expected = {
        "series": ["series-color"],
        "figure_facecolor": "figure-color",
        "axes_facecolor": "axes-color",
        "axes_edgecolor": "edge-color",
        "text_color": "text-color",
        "label_color": "label-color",
        "tick_color": "tick-color",
        "grid_color": "grid-color",
    }
    requested = []

    def fake_get_gui_default(key):
        requested.append(key)
        return expected

    monkeypatch.setattr(
        dataset_page_workers_synthesis,
        "get_gui_default",
        fake_get_gui_default,
        raising=False,
    )

    assert hasattr(dataset_page_workers_synthesis, "_load_cluster_plot_palette")
    assert dataset_page_workers_synthesis._load_cluster_plot_palette("light") == expected
    assert requested == ["dataset_cluster_plot.light"]


def test_traffic_source_status_uses_theme_object_names(tmp_path):
    existing_source = tmp_path / "existing"
    existing_source.mkdir()
    config_path = tmp_path / "traffic.yaml"

    cases = [
        ("", True, "StatusWarningLabel"),
        (str(existing_source), True, "StatusSuccessLabel"),
        (str(existing_source), False, "MutedText"),
        (str(tmp_path / "missing"), True, "StatusErrorLabel"),
        (str(tmp_path / "missing"), False, "StatusWarningLabel"),
    ]
    for root_text, enabled, expected_object_name in cases:
        _text, object_name = dataset_page_traffic_intersection_tab._source_status(
            config_path,
            root_text,
            enabled,
        )
        assert object_name == expected_object_name


@pytest.mark.parametrize(
    ("dialog_type", "surface_names"),
    [
        (PseudoLabelDialog, ("_model_path", "log_txt")),
        (DriftTrackerDialog, ("src_edit", "log_txt")),
        (DataIngestVersionDialog, ("ing_src", "ing_log")),
        (LabelCleanerDialog, ("t_edit", "log_txt")),
        (PrecisionAlignDialog, ("pt_edit", "log_txt")),
        (RemoteSyncDialog, ("h_edit", "log_txt")),
    ],
)
def test_dataset_advanced_dialog_surfaces_follow_light_theme(
    qtbot,
    qapp,
    dialog_type,
    surface_names,
):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    dialog = None
    try:
        dialog = dialog_type()
        qtbot.addWidget(dialog)
        dialog.show()
        qapp.processEvents()

        for surface_name in surface_names:
            surface = getattr(dialog, surface_name)
            target = surface.viewport() if hasattr(surface, "viewport") else surface
            assert _dark_pixel_ratio(target) < 0.08
    finally:
        if dialog is not None:
            dialog.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


@pytest.mark.parametrize(
    ("theme_name", "expected_text", "expected_base"),
    [
        ("command_center_light", "#1f2937", "#f9fafb"),
        ("command_center", "#d1d5db", "#080b14"),
    ],
)
def test_label_cleaner_log_uses_readable_theme_colors(
    qtbot,
    qapp,
    theme_name,
    expected_text,
    expected_base,
):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet(theme_name))
    dialog = None
    try:
        dialog = LabelCleanerDialog()
        qtbot.addWidget(dialog)
        dialog.show()
        qapp.processEvents()

        palette = dialog.log_txt.palette()
        assert palette.color(QPalette.ColorRole.Text).name() == expected_text
        assert palette.color(QPalette.ColorRole.Base).name() == expected_base
    finally:
        if dialog is not None:
            dialog.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_model_library_surfaces_follow_light_theme(qtbot, qapp, tmp_path):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = ModelLibraryPage(project_root=tmp_path)
        qtbot.addWidget(page)
        page.resize(1280, 900)
        page.show()
        qapp.processEvents()

        scroll = page.findChild(QScrollArea)
        assert scroll is not None
        assert page._total_value_lbl.objectName() == "MetricValue"
        assert page._archived_value_lbl.objectName() == "MetricValueGreen"
        assert page._base_value_lbl.objectName() == "MetricValueWarn"
        assert page._manual_value_lbl.objectName() == "MetricValue"
        assert page._default_value_lbl.objectName() == "MetricValueError"
        assert _dark_pixel_ratio(scroll.viewport()) < 0.08
        assert _dark_pixel_ratio(page._keyword_edit) < 0.08
        assert _dark_pixel_ratio(page._model_table.viewport()) < 0.08
        assert _dark_pixel_ratio(page._detail_text.viewport()) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_model_library_detail_html_inherits_theme_text_color():
    record = UnifiedModelRecord(
        relative_path="weights/example.pt",
        absolute_path="D:/models/example.pt",
        name="example.pt",
        size_bytes=1024,
        modified_at=0.0,
        source_kind="manual",
        source_label="手动入库",
    )

    detail_html = build_model_detail_html(record)

    assert "#E5E7EB" not in detail_html.upper()


def test_settings_group_factory_uses_theme_object_name(qapp):
    group = _make_group("Settings")

    assert group.objectName() == "SettingsGroup"
    assert group.styleSheet() == ""


def test_settings_page_surfaces_follow_light_theme(qtbot, qapp, monkeypatch):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        monkeypatch.setattr(SettingsPage, "_load_backup_cfg", lambda self: None)
        monkeypatch.setattr(SettingsPage, "_refresh_backup_list", lambda self: None)

        page = SettingsPage()
        qtbot.addWidget(page)
        page.resize(1280, 900)
        page.show()
        qapp.processEvents()

        assert page.objectName() == "SettingsPage"
        assert page._tabs.objectName() == "SettingsTabs"
        assert page._yolo_support_table.objectName() == "SettingsTable"
        assert page._bak_table.objectName() == "SettingsTable"
        assert page._bak_status.objectName() == "MutedText"
        scroll_body = page.findChild(QWidget, "SettingsScrollBody")
        assert scroll_body is not None
        assert scroll_body.palette().color(QPalette.ColorRole.Window).lightness() > 180

        for group in page.findChildren(QGroupBox):
            assert group.objectName() == "SettingsGroup"
            assert group.styleSheet() == ""

        for button in page.findChildren(QPushButton):
            assert button.styleSheet() == ""

        for surface in [
            page._tabs,
            page._model_group,
            page._model_path_edit,
            page._device_combo,
            page._yolo_support_table.viewport(),
            page._bak_dir,
            page._bak_table.viewport(),
        ]:
            assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_runtime_guard_surfaces_follow_light_theme(qtbot, qapp, monkeypatch):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        monkeypatch.setattr(runtime_guard_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)

        page = runtime_guard_page_module.RuntimeGuardPage()
        qtbot.addWidget(page)
        page.resize(1280, 900)
        page._history_tabs.setCurrentWidget(page._alert_scroll)
        page.show()
        qapp.processEvents()

        assert page.objectName() == "RuntimeGuardPage"
        assert page.styleSheet() == ""
        assert page._support_refresh_btn.text() == "刷新支持矩阵"
        assert page._support_summary_lbl.text() == "正在读取运行守护链当前模型的家族与任务能力..."

        cards = page.findChildren(QFrame, "GuardCard")
        assert len(cards) == 7
        assert page._pressure_card in cards
        for card in cards:
            assert card.styleSheet() == ""
            for label in card.findChildren(QLabel):
                assert label.styleSheet() == ""

        for surface in [
            cards[0],
            page._alert_scroll.viewport(),
            page._sample_table.viewport(),
            page._detail_text.viewport(),
            page._support_table.viewport(),
        ]:
            assert _dark_pixel_ratio(surface) < 0.08

        qapp.setStyleSheet(load_stylesheet("command_center"))
        qapp.processEvents()
        assert _dark_pixel_ratio(page._alert_scroll.viewport()) > 0.85
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_project_health_surfaces_follow_light_theme(qtbot, qapp, monkeypatch):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        monkeypatch.setattr(project_health_page_module, "collect_project_health", lambda project_root=None: [])

        page = project_health_page_module.ProjectHealthPage()
        qtbot.addWidget(page)
        page.resize(1280, 900)
        page.show()
        qapp.processEvents()

        first_tab = page._diagnostic_tabs.widget(0)
        summary_card = page._total_value_lbl.parentWidget()
        assert page.objectName() == "ProjectHealthPage"
        assert page.styleSheet() == ""
        assert first_tab.objectName() == "HealthTabScroll"
        assert first_tab.widget().objectName() == "HealthTabContent"

        for surface in [
            summary_card,
            first_tab.viewport(),
            page._check_table.viewport(),
            page._detail_text.viewport(),
        ]:
            assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_automl_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = AutoMLPage()
        qtbot.addWidget(page)
        page.resize(1100, 760)
        page.show()
        qapp.processEvents()

        cards = page.findChildren(QFrame, "Card")
        assert len(cards) == 2
        assert page.objectName() == "AutoMLPage"

        for surface in [
            cards[0],
            cards[1],
            page._best_text.viewport(),
            page._log_edit.viewport(),
        ]:
            assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)


def test_notification_hub_surfaces_follow_light_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    page = None
    try:
        page = NotificationHubPage()
        qtbot.addWidget(page)
        page.resize(1000, 800)
        page.show()
        qapp.processEvents()

        scroll = page.findChild(QScrollArea, "NotificationScrollArea")
        assert scroll is not None
        assert page.objectName() == "NotificationHubPage"

        for surface in [
            scroll.viewport(),
            page._grp_wx,
            page._wx_url,
            page._template.viewport(),
        ]:
            assert _dark_pixel_ratio(surface) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)
