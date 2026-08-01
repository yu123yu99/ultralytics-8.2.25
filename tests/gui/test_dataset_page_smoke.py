from threading import Thread
from pathlib import Path
from types import SimpleNamespace

import yaml
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QScrollArea, QTabWidget, QWidget

from yolov8.gui.widgets import dataset_page as dataset_page_module
from yolov8.gui.widgets import dataset_page_advanced_tabs as advanced_tabs_module
from yolov8.gui.widgets import dataset_page_browse_tabs as browse_tabs_module
from yolov8.gui.widgets import dataset_page_curation_tabs as curation_tabs_module
from yolov8.gui.widgets import dataset_page_data_ops_tabs as data_ops_tabs_module
from yolov8.gui.widgets import dataset_page_generic_registry_tab as generic_tab_module
from yolov8.gui.widgets import dataset_page_industrial_experiment_tab as industrial_tab_module
from yolov8.gui.widgets import dataset_page_traffic_intersection_tab as traffic_tab_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default
from yolov8.utils.ops_feature_hub import DatasetQualityRecord, DatasetVersionSnapshot


class _FakeSignal:
    def connect(self, callback):
        self._callback = callback

    def emit(self, *args):
        self._callback(*args)


class _FakeDatasetWorker:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.log_msg = _FakeSignal()
        self.progress = _FakeSignal()
        self.status_msg = _FakeSignal()
        self.result_ready = _FakeSignal()
        self.finished_ok = _FakeSignal()
        self.cancelled = _FakeSignal()
        self.error_occurred = _FakeSignal()
        self.finished = _FakeSignal()

    def isRunning(self):
        return False

    def start(self):
        return None


class _RunningDatasetWorker:
    def __init__(self):
        self.interrupted = False

    def isRunning(self):
        return True

    def requestInterruption(self):
        self.interrupted = True


def test_dataset_page_uses_extracted_worker_threads(qtbot):
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page is not None
    assert dataset_page_module._RemapThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._QualityThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._AugThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._ConvertThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._AutoLabelThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._AnalysisThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._PoissonThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._BlendThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._ClusterThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._SplitMergeThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._DeduplicationThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._DedupRemovalThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._DedupRestoreThread.__module__.endswith("dataset_page_workers")
    assert page._build_ui.__module__.endswith("dataset_page_sections")
    assert page._build_quality_tab.__module__.endswith("dataset_page_sections")
    assert page._build_quality_rank_tab.__module__.endswith("dataset_page_sections")
    assert page._build_convert_tab.__module__.endswith("dataset_page_sections")
    assert page._build_factory_tab.__module__.endswith("dataset_page_sections")
    assert page._build_augment_tab.__func__.__module__.endswith("dataset_page_augment_tabs")
    assert page._on_augment_run.__func__.__module__.endswith("dataset_page_augment_tabs")
    assert page._build_cluster_tab.__func__.__module__.endswith("dataset_page_data_ops_tabs")
    assert page._build_poisson_tab.__func__.__module__.endswith("dataset_page_data_ops_tabs")
    assert page._build_blend_tab.__func__.__module__.endswith("dataset_page_data_ops_tabs")
    assert page._build_reorder_tab.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._build_autolabel_tab.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._build_analysis_tab.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._on_load_classes.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._on_al_start.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._on_an_start.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._build_viewer_tab.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._build_splitmerge_tab.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._build_dedup_tab.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._on_vw_mark_hard.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._build_advanced_analytics_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_pseudo_label_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_drift_tracker_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_remote_sync_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_generic_dataset_tab.__func__.__module__.endswith(
        "dataset_page_generic_registry_tab"
    )


def test_dataset_page_auto_label_uses_backend_policy_without_model_selection(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(curation_tabs_module, "_AutoLabelThread", _FakeDatasetWorker)
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._al_img_dir = str(tmp_path)

    page._on_al_start()

    assert page._thread.args[0] == str(tmp_path)
    assert page._thread.args[1] is None
    assert "生产后端策略" in page._al_mdl_lbl.text()
    assert page._build_traffic_intersection_tab.__func__.__module__.endswith(
        "dataset_page_traffic_intersection_tab"
    )
    assert page._build_industrial_experiment_tab.__func__.__module__.endswith(
        "dataset_page_industrial_experiment_tab"
    )
    assert page._al_conf.value() == get_gui_float_default("dataset_curation.autolabel_conf")

    tabs = page.findChild(QTabWidget, "DatasetPageTabs")
    assert tabs is not None
    assert tabs.count() == 25
    assert "generic_dataset" in page._dataset_tab_ids
    assert "industrial_experiment" in page._dataset_tab_ids
    assert "traffic_intersection" in page._dataset_tab_ids


def test_dataset_page_curation_logs_preserve_dynamic_text(
    qtbot, qapp, monkeypatch, tmp_path
):
    monkeypatch.setattr(curation_tabs_module, "_RemapThread", _FakeDatasetWorker)
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._ro_dir = str(tmp_path)
    page._ro_original_names = ["<b>old</b>", "safe"]
    page._ro_list.clear()
    for name in ["safe", "<b>old</b>"]:
        page._ro_list.addItem(name)
        page._ro_list.item(page._ro_list.count() - 1).setData(
            Qt.ItemDataRole.UserRole,
            name,
        )

    page._on_apply_reorder()
    worker = Thread(
        target=page._thread.log_msg.emit,
        args=("<u>worker</u>",),
    )
    worker.start()
    worker.join()
    qapp.processEvents()

    plain_text = page._ro_log.toPlainText()
    rich_text = page._ro_log.toHtml().lower()
    assert "<b>old</b>" in plain_text
    assert "<u>worker</u>" in plain_text
    assert "#9ca3af" not in rich_text
    assert "#00e5ff" not in rich_text
    assert "#d1d5db" not in rich_text


def test_dataset_page_async_operation_logs_preserve_dynamic_text(
    qtbot, qapp, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        browse_tabs_module,
        "_SplitMergeThread",
        _FakeDatasetWorker,
    )
    monkeypatch.setattr(
        curation_tabs_module,
        "_AutoLabelThread",
        _FakeDatasetWorker,
    )
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._sp_dir = str(tmp_path)
    page._on_sp_start()
    split_worker = Thread(
        target=page._thread.log_msg.emit,
        args=("<b>split</b>",),
    )
    split_worker.start()
    split_worker.join()
    qapp.processEvents()

    page._thread = None
    page._al_img_dir = str(tmp_path)
    page._al_model_path = str(tmp_path / "model.pt")
    page._on_al_start()
    label_worker = Thread(
        target=page._thread.log_msg.emit,
        args=("<i>label</i>",),
    )
    label_worker.start()
    label_worker.join()
    qapp.processEvents()

    assert "<b>split</b>" in page._sp_log.toPlainText()
    assert "<i>label</i>" in page._al_log.toPlainText()
    assert "#d1d5db" not in page._sp_log.toHtml().lower()
    assert "#d1d5db" not in page._al_log.toHtml().lower()


def test_dataset_page_browse_split_merge_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        browse_tabs_module,
        "_SplitMergeThread",
        _FakeDatasetWorker,
    )
    defaults = {
        "dataset_page_browse.toast_error_message_max_chars": 4,
        "dataset_page_browse.toast_error_duration_ms": 1400,
        "dataset_page_browse.toast_success_duration_ms": 1200,
        "dataset_page_browse.toast_warning_duration_ms": 1300,
    }
    monkeypatch.setattr(
        browse_tabs_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        browse_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._sp_dir = str(tmp_path)
    page._on_sp_start()
    page._thread.error_occurred.emit("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    page._thread.finished_ok.emit()
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    page._mg_dir_a = str(tmp_path / "a")
    page._mg_dir_b = str(tmp_path / "b")
    page._mg_out = str(tmp_path / "out")
    page._on_mg_start()
    page._thread.error_occurred.emit("klmnopqrst")
    assert notifications[-1][0].endswith("klmn...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_dataset_page_browse_dedup_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        browse_tabs_module,
        "_DeduplicationThread",
        _FakeDatasetWorker,
    )
    defaults = {
        "dataset_page_browse.toast_error_message_max_chars": 4,
        "dataset_page_browse.toast_error_duration_ms": 1400,
        "dataset_page_browse.toast_success_duration_ms": 1200,
        "dataset_page_browse.toast_warning_duration_ms": 1300,
    }
    monkeypatch.setattr(
        browse_tabs_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        browse_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._dd_dir = str(tmp_path)
    page._on_dd_scan()
    page._thread.error_occurred.emit("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    page._on_dd_done([])
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    page._on_dd_done([[tmp_path / "keep.jpg", tmp_path / "dup.jpg"]])
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300


def test_dataset_page_dedup_moves_checked_items_to_quarantine(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        browse_tabs_module,
        "_DedupRemovalThread",
        _FakeDatasetWorker,
    )
    notifications = []
    monkeypatch.setattr(
        browse_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    keep = tmp_path / "keep.jpg"
    duplicate = tmp_path / "duplicate.jpg"
    page._dd_dir = str(tmp_path)
    page._on_dd_done([[keep, duplicate]])

    page._on_dd_delete()

    assert page._thread.args[:2] == (str(tmp_path), [str(duplicate)])
    assert page._dd_btn_scan.isEnabled() is False
    assert page._dd_btn_del.text() == "隔离中…"
    quarantine = tmp_path / ".images_dedup_quarantine" / "transaction"
    page._thread.finished_ok.emit(
        {
            "quarantined_images": 1,
            "quarantined_labels": 1,
            "quarantine_dir": str(quarantine),
        }
    )
    page._thread.finished.emit()
    assert "1 张图片和 1 个标注" in page._dd_result.item(0).text()
    assert page._dd_btn_del.text() == "移至隔离区"
    assert page._dd_btn_del.isEnabled() is False
    assert notifications[-1][1] == "OK"


def test_dataset_page_prevents_overlapping_tasks_and_requests_cancellation(
    qtbot, monkeypatch, tmp_path
):
    notifications = []
    monkeypatch.setattr(
        browse_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    running = _RunningDatasetWorker()
    page._thread = running
    page._dd_dir = str(tmp_path)

    page._on_dd_scan()
    assert page._thread is running
    assert notifications[-1] == ("已有数据集任务正在运行", "WARN")

    page._dd_btn_cancel.setEnabled(True)
    page._on_dataset_operation_cancel()
    assert running.interrupted is True
    assert page._dd_btn_cancel.isEnabled() is False
    assert notifications[-1] == ("正在取消数据集任务…", "INFO")


def test_dataset_page_starts_and_reports_quarantine_restore(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        browse_tabs_module,
        "_DedupRestoreThread",
        _FakeDatasetWorker,
    )
    transaction = tmp_path / ".images_dedup_quarantine" / "transaction"
    transaction.mkdir(parents=True)
    monkeypatch.setattr(
        browse_tabs_module.QFileDialog,
        "getExistingDirectory",
        lambda *_args, **_kwargs: str(transaction),
    )
    notifications = []
    monkeypatch.setattr(
        browse_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._dd_dir = str(tmp_path / "images")

    page._on_dd_restore()

    assert page._thread.args[:2] == (str(tmp_path / "images"), str(transaction))
    assert page._dd_btn_restore.text() == "恢复中…"
    page._thread.finished_ok.emit(
        {"restored_images": 2, "restored_labels": 1}
    )
    page._thread.finished.emit()
    assert "2 张图片和 1 个标注" in page._dd_result.item(0).text()
    assert page._dd_btn_restore.text() == "恢复隔离"
    assert notifications[-1] == ("已恢复 2 张图片", "OK")


def test_dataset_page_browse_error_preview_has_no_inline_slice():
    source = Path(browse_tabs_module.__file__).read_text(encoding="utf-8")
    assert "message[:60]" not in source


def test_dataset_page_curation_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(curation_tabs_module, "_RemapThread", _FakeDatasetWorker)
    monkeypatch.setattr(curation_tabs_module, "_AutoLabelThread", _FakeDatasetWorker)
    monkeypatch.setattr(curation_tabs_module, "_AnalysisThread", _FakeDatasetWorker)
    defaults = {
        "dataset_page_curation.toast_error_message_max_chars": 4,
        "dataset_page_curation.toast_error_duration_ms": 1400,
        "dataset_page_curation.toast_success_duration_ms": 1200,
        "dataset_page_curation.toast_warning_duration_ms": 1300,
    }
    monkeypatch.setattr(
        curation_tabs_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        curation_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._ro_dir = str(tmp_path)
    page._ro_original_names = ["old", "new"]
    page._ro_list.clear()
    for name in ["new", "old"]:
        page._ro_list.addItem(name)
        page._ro_list.item(page._ro_list.count() - 1).setData(
            Qt.ItemDataRole.UserRole,
            name,
        )
    page._on_apply_reorder()
    page._thread.error_occurred.emit("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400
    page._thread.finished_ok.emit(3)
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    page._thread = None
    page._al_img_dir = str(tmp_path)
    page._al_model_path = str(tmp_path / "model.pt")
    page._on_al_start()
    page._thread.error_occurred.emit("klmnopqrst")
    assert notifications[-1][0].endswith("klmn...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400
    page._thread.finished_ok.emit(5)
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    page._thread = None
    page._an_dir = str(tmp_path)
    page._on_an_start()
    page._thread.error_occurred.emit("uvwxyzabcd")
    assert notifications[-1][0].endswith("uvwx...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400
    page._thread.finished_ok.emit({"summary": "ok", "charts": []})
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_dataset_page_auto_label_prevents_overlap_and_supports_cancel(
    qtbot, monkeypatch, tmp_path
):
    notifications = []
    monkeypatch.setattr(
        curation_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    running = _RunningDatasetWorker()
    page._thread = running
    page._al_img_dir = str(tmp_path)
    page._al_model_path = str(tmp_path / "model.pt")

    page._on_al_start()
    assert page._thread is running
    assert notifications[-1] == ("已有数据集任务正在运行", "WARN")

    page._al_cancel_btn.setEnabled(True)
    page._on_al_cancel()
    assert running.interrupted is True
    assert page._al_cancel_btn.isEnabled() is False
    assert notifications[-1] == ("正在取消自动标注…", "INFO")


def test_dataset_page_data_ops_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(data_ops_tabs_module, "_ClusterThread", _FakeDatasetWorker)
    monkeypatch.setattr(data_ops_tabs_module, "_PoissonThread", _FakeDatasetWorker)
    monkeypatch.setattr(data_ops_tabs_module, "_BlendThread", _FakeDatasetWorker)
    defaults = {
        "dataset_page_data_ops.toast_error_message_max_chars": 4,
        "dataset_page_data_ops.toast_error_duration_ms": 1400,
        "dataset_page_data_ops.toast_success_duration_ms": 1200,
        "dataset_page_data_ops.toast_warning_duration_ms": 1300,
    }
    monkeypatch.setattr(
        data_ops_tabs_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        data_ops_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._cl_dir = str(tmp_path)
    page._on_cl_start()
    page._thread.error_occurred.emit("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    page._thread = None
    page._po_src_dir = str(tmp_path / "src")
    page._po_bg_dir = str(tmp_path / "bg")
    page._on_po_start()
    page._thread.error_occurred.emit("klmnopqrst")
    assert notifications[-1][0].endswith("klmn...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400
    page._thread.finished_ok.emit(str(tmp_path / "poisson_out"))
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    blend_widget = page._build_blend_tab()
    qtbot.addWidget(blend_widget)
    blend_widget._blend_path_a = str(tmp_path / "a")
    blend_widget._blend_path_b = str(tmp_path / "b")
    blend_widget._blend_path_out = str(tmp_path / "out")
    blend_widget._blend_btn.click()
    blend_widget._blend_thread.error_occurred.emit("uvwxyzabcd")
    assert notifications[-1][0].endswith("uvwx...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400
    blend_widget._blend_thread.finished_ok.emit(str(tmp_path / "merged_data.yaml"))
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_dataset_page_curation_and_data_ops_error_previews_have_no_inline_slices():
    curation_source = Path(curation_tabs_module.__file__).read_text(encoding="utf-8")
    data_ops_source = Path(data_ops_tabs_module.__file__).read_text(encoding="utf-8")

    assert "message[:50]" not in curation_source
    assert "message[:60]" not in data_ops_source
    assert "error[:40]" not in data_ops_source


def test_dataset_page_core_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(dataset_page_module, "_QualityThread", _FakeDatasetWorker)
    monkeypatch.setattr(dataset_page_module, "_ConvertThread", _FakeDatasetWorker)
    defaults = {
        "dataset_page.factory_description_max_chars": 8,
        "dataset_page.toast_error_message_max_chars": 4,
        "dataset_page.toast_error_duration_ms": 1400,
        "dataset_page.toast_success_duration_ms": 1200,
        "dataset_page.toast_warning_duration_ms": 1300,
        "dataset_page.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        dataset_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._q_img_path = str(tmp_path / "images")
    page._q_lbl_path = str(tmp_path / "labels")
    page._on_quality_run()
    page._thread.error_occurred.emit("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    page._thread = None
    page._c_src_path = str(tmp_path / "ann.json")
    page._c_out_path = str(tmp_path / "out")
    page._on_convert_run()
    page._thread.error_occurred.emit("klmnopqrst")
    assert notifications[-1][0].endswith("klmn...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400
    page._thread.finished_ok.emit(None)
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200
    page._thread.cancelled.emit("格式转换已取消")
    assert notifications[-1] == ("格式转换已取消", "WARN", 1300)
    assert page._c_cancel_btn.isEnabled() is True

    running = _RunningDatasetWorker()
    page._thread = running
    page._on_convert_cancel()
    assert running.interrupted is True
    assert page._c_cancel_btn.isEnabled() is False
    assert notifications[-1][1:] == ("INFO", 1100)


def test_dataset_page_advanced_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch
):
    defaults = {
        "dataset_page_advanced.toast_error_message_max_chars": 4,
        "dataset_page_advanced.toast_error_duration_ms": 1400,
    }
    monkeypatch.setattr(
        advanced_tabs_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        advanced_tabs_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )
    monkeypatch.setattr(
        advanced_tabs_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(RuntimeError("abcdefghij")),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    tab = page._build_drift_tracker_tab()
    qtbot.addWidget(tab)
    button = tab.findChild(QPushButton)
    assert button is not None

    button.click()

    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_dataset_page_core_and_advanced_previews_have_no_inline_slices():
    dataset_source = Path(dataset_page_module.__file__).read_text(encoding="utf-8")
    advanced_source = Path(advanced_tabs_module.__file__).read_text(encoding="utf-8")

    assert "desc[:80]" not in dataset_source
    assert "message[:40]" not in dataset_source
    assert "启动失败: {exc}" not in advanced_source
    assert "加载插件面板失败: {exc}" not in advanced_source


def test_dataset_page_industrial_experiment_tab_uses_service(qtbot, tmp_path, monkeypatch):
    settings = SimpleNamespace(
        dataset_root=tmp_path / "datasets",
        reports_dir=tmp_path / "reports",
        iou_threshold=0.55,
    )
    init_result = SimpleNamespace(
        dataset_root=tmp_path / "datasets" / "industrial_defect_v1",
        data_yaml=tmp_path / "datasets" / "industrial_defect_v1" / "data.yaml",
        manifest=tmp_path / "datasets" / "industrial_defect_v1" / "manifest.yaml",
    )
    calls = []

    class _Service:
        def __init__(self):
            self.settings = settings

        def init_dataset(self, name):
            calls.append(("init", name))
            return init_result

    monkeypatch.setattr(industrial_tab_module, "_industrial_service", _Service)
    monkeypatch.setattr(industrial_tab_module, "_configured_dataset_name", lambda: "industrial_defect_v1")
    monkeypatch.setattr(industrial_tab_module.ToastNotification, "show_message", lambda *_args, **_kwargs: None)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_init_dataset()
    qtbot.waitUntil(lambda: calls == [("init", "industrial_defect_v1")], timeout=2000)

    assert calls == [("init", "industrial_defect_v1")]
    assert page._industrial_data_edit.text() == str(init_result.data_yaml)


def test_dataset_page_industrial_experiment_tab_exposes_workbench_controls(qtbot):
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._industrial_import_mvtec_button.text() == "导入 MVTec Smoke 数据"
    assert page._industrial_import_mvtec_button.width() >= 170
    assert page._industrial_send_train_button.text() == "发送到训练页"
    assert page._industrial_eval_button.text() == "执行评估"
    assert page._industrial_summarize_button.text() == "汇总实验"
    assert page._industrial_report_table.columnCount() == 8
    assert page._industrial_report_table.minimumHeight() >= 130
    assert page.findChild(QScrollArea, "IndustrialExperimentScrollArea") is not None


def test_dataset_page_industrial_experiment_actions_use_service(qtbot, tmp_path, monkeypatch):
    settings = SimpleNamespace(
        dataset_root=tmp_path / "datasets",
        reports_dir=tmp_path / "reports",
        iou_threshold=0.5,
    )
    data_yaml = tmp_path / "datasets" / "mvtec_gui" / "data.yaml"
    model_path = tmp_path / "weights" / "best.pt"
    labels_dir = tmp_path / "runs" / "predict" / "labels"
    data_yaml.parent.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    data_yaml.write_text("names: ['scratch']\n", encoding="utf-8")
    model_path.write_text("weights", encoding="utf-8")
    calls = []

    class _Validation:
        def to_dict(self):
            return {"usable": True, "total_images": 3}

    class _Record:
        def to_dict(self):
            return {"run_name": "run_a", "metrics": {"mAP50": 0.25}}

    class _Service:
        def __init__(self):
            self.settings = settings

        def init_dataset(self, name):
            calls.append(("init", name))
            return SimpleNamespace(data_yaml=data_yaml)

        def import_mvtec_dataset(self, *, dataset_name, source_root=None):
            calls.append(("import", dataset_name, source_root))
            return SimpleNamespace(to_dict=lambda: {"data_yaml": str(data_yaml)}, data_yaml=str(data_yaml))

        def validate_dataset(self, data_config):
            calls.append(("validate", data_config))
            return _Validation()

        def snapshot_dataset(self, data_config):
            calls.append(("snapshot", data_config))
            return {"version_id": "v1"}

        def evaluate_run(self, *, run_name, model_path, data_config, prediction_labels_dir=None):
            calls.append(("eval", run_name, model_path, data_config, prediction_labels_dir))
            return _Record()

        def summarize_runs(self, run_names, stem="industrial_summary"):
            calls.append(("summarize", tuple(run_names), stem))
            return SimpleNamespace(csv_path=str(settings.reports_dir / f"{stem}.csv"))

    monkeypatch.setattr(industrial_tab_module, "_industrial_service", _Service)
    monkeypatch.setattr(industrial_tab_module.ToastNotification, "show_message", lambda *_args, **_kwargs: None)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_dataset_name_edit.setText("mvtec_gui")
    page._industrial_source_root_edit.setText(str(tmp_path / "mvtec_source"))
    page._industrial_data_edit.setText(str(data_yaml))
    page._industrial_run_edit.setText("run_a")
    page._industrial_model_edit.setText(str(model_path))
    page._industrial_pred_labels_edit.setText(str(labels_dir))
    page._industrial_summary_runs_edit.setText("run_a run_b")
    page._industrial_summary_stem_edit.setText("summary_gui")

    actions = [
        (page._industrial_init_dataset, "init"),
        (page._industrial_import_mvtec_dataset, "import"),
        (page._industrial_validate_dataset, "validate"),
        (page._industrial_snapshot_dataset, "snapshot"),
        (page._industrial_eval_run, "eval"),
        (page._industrial_summarize_runs, "summarize"),
    ]
    for action, expected_name in actions:
        action()
        qtbot.waitUntil(
            lambda name=expected_name: any(call[0] == name for call in calls)
            and getattr(page, "_industrial_worker", None) is None,
            timeout=2000,
        )

    assert calls == [
        ("init", "mvtec_gui"),
        ("import", "mvtec_gui", str(tmp_path / "mvtec_source")),
        ("validate", str(data_yaml)),
        ("snapshot", str(data_yaml)),
        ("eval", "run_a", str(model_path), str(data_yaml), str(labels_dir)),
        ("summarize", ("run_a", "run_b"), "summary_gui"),
    ]


def test_dataset_page_industrial_experiment_can_send_to_train_page(qtbot, tmp_path, monkeypatch):
    data_yaml = tmp_path / "datasets" / "industrial" / "data.yaml"
    model_path = tmp_path / "weights" / "best.pt"
    data_yaml.parent.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    data_yaml.write_text("names: ['scratch']\n", encoding="utf-8")
    model_path.write_text("weights", encoding="utf-8")
    monkeypatch.setattr(industrial_tab_module.ToastNotification, "show_message", lambda *_args, **_kwargs: None)

    class _TrainPage:
        def __init__(self):
            self._data_yaml_path = ""
            self._model_pt_path = ""
            self._dataset_lbl = QLabel()
            self._model_lbl = QLabel()
            self.started = False

        def _start_train(self):
            self.started = True

    class _LayoutManager:
        def __init__(self, train_page):
            self.train_page = train_page
            self.switched = ""

        def _get_page(self, page_id):
            return self.train_page if page_id == "train" else None

        def switch_page(self, page_id):
            self.switched = page_id

    class _Nav:
        def __init__(self):
            self.current = ""

        def set_page(self, page_id):
            self.current = page_id

    train_page = _TrainPage()
    host = QWidget()
    qtbot.addWidget(host)
    host._layout_manager = _LayoutManager(train_page)
    host.nav_bar = _Nav()

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_data_edit.setText(str(data_yaml))
    page._industrial_model_edit.setText(str(model_path))

    page._industrial_send_to_train_page()

    assert train_page._data_yaml_path == str(data_yaml)
    assert train_page._model_pt_path == str(model_path)
    assert train_page._dataset_lbl.text() == "data.yaml"
    assert train_page._model_lbl.text() == "best.pt"
    assert host._layout_manager.switched == "train"
    assert host.nav_bar.current == "train"
    assert train_page.started is False


def test_dataset_page_industrial_experiment_previews_latest_summary(qtbot, tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    summary_csv = reports_dir / "industrial_summary.csv"
    summary_csv.write_text(
        "\n".join(
            [
                "run_name,Precision,Recall,mAP50,mAP50-95,false_positive,false_negative,fps",
                "baseline,0.1,0.2,0.3,0.4,5,6,7.8",
                "improved,0.2,0.3,0.4,0.5,3,4,9.1",
            ]
        ),
        encoding="utf-8",
    )

    settings = SimpleNamespace(
        dataset_root=tmp_path / "datasets",
        reports_dir=reports_dir,
        iou_threshold=0.5,
    )
    monkeypatch.setattr(industrial_tab_module, "_industrial_service", lambda: SimpleNamespace(settings=settings))

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._industrial_report_table.rowCount() == 2
    assert page._industrial_report_table.item(0, 0).text() == "baseline"
    assert page._industrial_report_table.item(1, 3).text() == "0.4"
    assert str(summary_csv) in page._industrial_report_status.text()


def test_dataset_page_generic_dataset_tab_registers_active_dataset(qtbot, tmp_path, monkeypatch):
    dataset_root = tmp_path / "factory"
    (dataset_root / "images" / "train").mkdir(parents=True)
    (dataset_root / "images" / "val").mkdir(parents=True)
    data_yaml = dataset_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": ["car"],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    registry = {"records": [], "active": ""}
    messages = []

    monkeypatch.setattr(generic_tab_module, "resolve_dataset_registry_path", lambda **kwargs: tmp_path / "registry.yaml")
    monkeypatch.setattr(generic_tab_module, "resolve_active_dataset_config", lambda **kwargs: registry["active"])
    monkeypatch.setattr(
        generic_tab_module,
        "list_dataset_registry",
        lambda **kwargs: list(registry["records"]),
    )

    def _register_dataset(**kwargs):
        record = generic_tab_module.DatasetRegistryRecord(
            name=kwargs["name"],
            data_config=str(data_yaml),
            task_type=kwargs["task_type"],
            valid=True,
            class_count=1,
        )
        registry["records"] = [record]
        if kwargs.get("set_active"):
            registry["active"] = str(data_yaml)
        return record

    monkeypatch.setattr(generic_tab_module, "register_dataset", _register_dataset)
    monkeypatch.setattr(
        generic_tab_module.ToastNotification,
        "show_message",
        lambda text, level="INFO", **_kwargs: messages.append((text, level)),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._generic_dataset_name_edit.setText("factory")
    page._generic_dataset_path_edit.setText(str(data_yaml))
    page._generic_dataset_register()

    assert registry["records"][0].name == "factory"
    assert registry["active"] == str(data_yaml)
    assert page._generic_dataset_table.rowCount() == 1
    assert messages[-1] == ("数据集已注册并设为默认：factory", "OK")


def test_dataset_page_traffic_intersection_tab_saves_source_config(qtbot, tmp_path, monkeypatch):
    config_path = tmp_path / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"
    source_root = tmp_path / "datasets" / "bdd100k_nuimages"
    source_root.mkdir(parents=True)
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "traffic_intersection_v1",
                "output_root": "datasets/traffic_intersection_v1",
                "target_classes": ["person", "car"],
                "sources": {
                    "bdd100k": {"enabled": False, "root": "datasets/bdd100k_nuimages"},
                    "dawn": {"enabled": False, "root": "../DAWN", "train_ratio": 0.85},
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    messages = []
    monkeypatch.setattr(traffic_tab_module, "resolve_traffic_config_path", lambda project_root=None: config_path)
    monkeypatch.setattr(
        traffic_tab_module.ToastNotification,
        "show_message",
        lambda text, level="INFO", **_kwargs: messages.append((text, level)),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    row = page._traffic_source_rows["bdd100k"]
    assert row["status"].text() == "可用未启用"
    row["enabled"].setChecked(True)
    page._traffic_save_config()

    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved["sources"]["bdd100k"]["enabled"] is True
    assert saved["sources"]["bdd100k"]["root"] == "datasets/bdd100k_nuimages"
    assert saved["sources"]["dawn"]["enabled"] is False
    assert messages[-1] == ("交通路口数据源配置已保存。", "OK")


def test_dataset_page_generic_registry_feedback_uses_configured_toast_duration(
    qtbot, tmp_path, monkeypatch
):
    defaults = {
        "dataset_page_generic_registry.toast_error_message_max_chars": 4,
        "dataset_page_generic_registry.toast_error_duration_ms": 1400,
        "dataset_page_generic_registry.toast_success_duration_ms": 1200,
        "dataset_page_generic_registry.toast_warning_duration_ms": 1300,
        "dataset_page_generic_registry.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        generic_tab_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        generic_tab_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames: [car]\n", encoding="utf-8")
    registry = {"records": [], "active": ""}
    monkeypatch.setattr(generic_tab_module, "resolve_dataset_registry_path", lambda **kwargs: tmp_path / "registry.yaml")
    monkeypatch.setattr(generic_tab_module, "resolve_active_dataset_config", lambda **kwargs: registry["active"])
    monkeypatch.setattr(generic_tab_module, "list_dataset_registry", lambda **kwargs: list(registry["records"]))
    monkeypatch.setattr(generic_tab_module, "validate_dataset_config", lambda *_args, **_kwargs: SimpleNamespace(usable=True))

    def _register_dataset(**kwargs):
        record = generic_tab_module.DatasetRegistryRecord(
            name=kwargs["name"],
            data_config=kwargs["data_config"],
            task_type=kwargs["task_type"],
            valid=True,
            class_count=1,
        )
        registry["records"] = [record]
        if kwargs.get("set_active"):
            registry["active"] = kwargs["data_config"]
        return record

    monkeypatch.setattr(generic_tab_module, "register_dataset", _register_dataset)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._generic_dataset_path_edit.setText("")
    page._generic_dataset_register()
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300

    page._generic_dataset_name_edit.setText("factory")
    page._generic_dataset_path_edit.setText(str(data_yaml))
    page._generic_dataset_register()
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_dataset_page_traffic_feedback_uses_configured_toast_duration(
    qtbot, tmp_path, monkeypatch
):
    defaults = {
        "dataset_page_traffic.toast_error_message_max_chars": 4,
        "dataset_page_traffic.toast_error_duration_ms": 1400,
        "dataset_page_traffic.toast_success_duration_ms": 1200,
        "dataset_page_traffic.toast_warning_duration_ms": 1300,
        "dataset_page_traffic.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        traffic_tab_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        traffic_tab_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    config_path = tmp_path / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"
    source_root = tmp_path / "datasets" / "bdd100k_nuimages"
    source_root.mkdir(parents=True)
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "traffic_intersection_v1",
                "output_root": "datasets/traffic_intersection_v1",
                "target_classes": ["person", "car"],
                "sources": {
                    "bdd100k": {"enabled": False, "root": "datasets/bdd100k_nuimages"},
                    "dawn": {"enabled": False, "root": "../DAWN"},
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(traffic_tab_module, "resolve_traffic_config_path", lambda project_root=None: config_path)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    for row in page._traffic_source_rows.values():
        row["enabled"].setChecked(False)
    page._traffic_save_config()
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300

    row = page._traffic_source_rows["bdd100k"]
    row["enabled"].setChecked(True)
    row["path"].setText(str(source_root))
    page._traffic_save_config()
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_dataset_page_industrial_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch
):
    defaults = {
        "dataset_page_industrial.toast_error_message_max_chars": 4,
        "dataset_page_industrial.toast_error_duration_ms": 1400,
        "dataset_page_industrial.toast_success_duration_ms": 1200,
        "dataset_page_industrial.toast_warning_duration_ms": 1300,
        "dataset_page_industrial.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        industrial_tab_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        industrial_tab_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    page._industrial_data_edit.setText("")
    page._industrial_send_to_train_page()
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300

    industrial_tab_module._industrial_action_succeeded(page, "导出", None, None)
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    industrial_tab_module._industrial_action_failed(page, "导出", "abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    page._industrial_data_edit.setText("D:/missing/data.yaml")
    page._industrial_send_to_train_page()
    assert notifications[-1][1] == "INFO"
    assert notifications[-1][2] == 1100


def test_dataset_page_registry_traffic_industrial_feedback_has_no_inline_error_slice():
    generic_source = Path(generic_tab_module.__file__).read_text(encoding="utf-8")
    traffic_source = Path(traffic_tab_module.__file__).read_text(encoding="utf-8")
    industrial_source = Path(industrial_tab_module.__file__).read_text(encoding="utf-8")

    assert "message[:40]" not in industrial_source
    assert "ToastNotification.show_message(str(exc)" not in traffic_source
    assert "ToastNotification.show_message(\"请先选择 data.yaml 或数据集目录。\"" not in generic_source


def test_dataset_page_factory_list_scans_dataset_meta(qtbot, tmp_path, monkeypatch):
    script = tmp_path / "synthetic_factory.py"
    script.write_text(
        "DATASET_META = {'display_name': 'Synthetic Factory', "
        "'description': 'generates small smoke datasets'}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_page_module, "_SCRIPTS_DIR", tmp_path)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._factory_list.count() == 1
    assert "Synthetic Factory" in page._factory_list.item(0).text()


def test_dataset_page_quality_done_updates_summary(qtbot, monkeypatch):
    messages = []
    recorded = []
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda text, level="INFO", **_kwargs: messages.append((text, level)),
    )
    monkeypatch.setattr(
        dataset_page_module,
        "record_dataset_quality_result",
        lambda image_dir, label_dir, result: recorded.append((image_dir, label_dir, result)),
    )
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [])
    monkeypatch.setattr(
        dataset_page_module,
        "build_dataset_quality_leaderboard_text",
        lambda records, limit=5: "质量排行榜暂无记录。",
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._on_quality_done(
        {
            "overall_score": 88.25,
            "errors": ["missing label"],
            "warnings": ["small image"],
            "recommendations": ["补齐标签"],
        }
    )

    assert "88.2/100" in page._q_score_lbl.text()
    assert "补齐标签" in page._q_log.toPlainText()
    assert "质量排行榜" in page._q_log.toPlainText()
    assert recorded
    assert messages[-1] == ("质量检查完成，评分 88.2/100", "OK")


def test_dataset_page_quality_leaderboard_tab_populates_records(qtbot, monkeypatch):
    records = [
        DatasetQualityRecord(
            dataset_key="abc",
            image_dir="D:/datasets/factory/images",
            label_dir="D:/datasets/factory/labels",
            checked_at="2026-04-20 19:30:00",
            score=92.5,
            sample_count=120,
            label_count=118,
            class_distribution={"person": 90, "helmet": 8},
            bad_images=1,
            empty_labels=2,
            out_of_bounds_labels=3,
            long_tail_classes=["helmet"],
            errors=1,
            warnings=2,
            recommendations=["补充 helmet 类别样本", "修复越界标签"],
            history=[
                {
                    "checked_at": "2026-04-20 19:30:00",
                    "score": 92.5,
                    "errors": 1,
                    "warnings": 2,
                }
            ],
        )
    ]
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: records)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._q_rank_table.rowCount() == 1
    assert page._q_rank_table.item(0, 1).text() == "images"
    assert page._q_rank_table.item(0, 2).text() == "92.5"
    assert "补充 helmet 类别样本" in page._q_rank_detail.toPlainText()
    assert "类别 helmet" in page._q_rank_detail.toPlainText()


def test_dataset_page_quality_done_records_snapshot(qtbot, monkeypatch):
    messages = []
    record = DatasetQualityRecord(
        dataset_key="factory",
        image_dir="D:/datasets/factory/images",
        label_dir="D:/datasets/factory/labels",
        checked_at="2026-04-21 09:00:00",
        score=88.2,
    )
    snapshot = DatasetVersionSnapshot(
        snapshot_id="snapshot_1",
        dataset_key="factory",
        dataset_name="factory",
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at="2026-04-21 09:01:00",
        score=88.2,
    )
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda text, level="INFO", **_kwargs: messages.append((text, level)),
    )
    monkeypatch.setattr(dataset_page_module, "record_dataset_quality_result", lambda *_args, **_kwargs: record)
    monkeypatch.setattr(dataset_page_module, "record_dataset_version_snapshot", lambda *_args, **_kwargs: snapshot)
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [record])
    monkeypatch.setattr(dataset_page_module, "build_dataset_quality_leaderboard_text", lambda *_args, **_kwargs: "排行榜预览")

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._q_img_path = record.image_dir
    page._q_lbl_path = record.label_dir

    page._on_quality_done({"overall_score": 88.2, "errors": [], "warnings": [], "recommendations": []})

    assert "factory" in page._q_snapshot_status.text()
    assert "排行榜预览" in page._q_log.toPlainText()
    assert messages[-1] == ("质量检查完成，评分 88.2/100", "OK")


def test_dataset_page_can_compare_latest_snapshots(qtbot, monkeypatch):
    record = DatasetQualityRecord(
        dataset_key="factory",
        image_dir="D:/datasets/factory/images",
        label_dir="D:/datasets/factory/labels",
        checked_at="2026-04-21 09:00:00",
        score=88.2,
    )
    current = DatasetVersionSnapshot(
        snapshot_id="snapshot_2",
        dataset_key="factory",
        dataset_name="factory",
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at="2026-04-21 10:00:00",
        score=92.0,
        sample_count=120,
        label_count=118,
        class_distribution={"person": 100},
        bad_images=1,
        empty_labels=0,
        out_of_bounds_labels=0,
        long_tail_classes=["helmet"],
    )
    previous = DatasetVersionSnapshot(
        snapshot_id="snapshot_1",
        dataset_key="factory",
        dataset_name="factory",
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at="2026-04-20 10:00:00",
        score=85.0,
        sample_count=100,
        label_count=98,
        class_distribution={"person": 90},
        bad_images=3,
        empty_labels=2,
        out_of_bounds_labels=1,
        long_tail_classes=["helmet", "vest"],
    )
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [record])
    monkeypatch.setattr(dataset_page_module, "list_dataset_version_snapshots", lambda dataset_key=None: [current, previous])

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._q_rank_table.selectRow(0)

    page._on_compare_latest_snapshot()

    assert "数据集版本快照对比" in page._q_rank_detail.toPlainText()
    assert "评分变化" in page._q_rank_detail.toPlainText()
    assert "factory" in page._q_snapshot_status.text()


def test_dataset_page_can_create_governance_tasks_from_quality_rank(qtbot, monkeypatch):
    record = DatasetQualityRecord(
        dataset_key="factory",
        image_dir="D:/datasets/factory/images",
        label_dir="D:/datasets/factory/labels",
        checked_at="2026-04-21 09:00:00",
        score=82.0,
        sample_count=120,
        bad_images=1,
        empty_labels=2,
        out_of_bounds_labels=1,
        long_tail_classes=["helmet"],
    )
    task = SimpleNamespace(
        task_id="governance_factory_001",
        dataset_key="factory",
        dataset_name="factory",
        priority="高",
        task_type="清理坏图",
        status="待处理",
        created_at="2026-04-21 09:10:00",
        updated_at="2026-04-21 09:10:00",
        suggestion="生成坏图清理清单并人工复核",
    )
    updated_task = SimpleNamespace(**{**task.__dict__, "status": "已完成", "updated_at": "2026-04-21 09:20:00"})
    notifications = []
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [record])
    monkeypatch.setattr(dataset_page_module, "create_dataset_governance_tasks", lambda selected: [task])
    monkeypatch.setattr(dataset_page_module, "list_dataset_governance_tasks", lambda dataset_key=None: [task])
    monkeypatch.setattr(
        dataset_page_module,
        "summarize_dataset_governance_tasks",
        lambda dataset_key=None: {"待处理": 1, "处理中": 0, "已完成": 0, "已忽略": 0},
    )
    monkeypatch.setattr(
        dataset_page_module,
        "update_dataset_governance_task",
        lambda task_id, status="待处理": updated_task,
    )
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda text, level="INFO", **_kwargs: notifications.append((text, level)),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._q_rank_table.selectRow(0)
    page._on_create_governance_tasks()

    detail = page._q_rank_detail.toPlainText()
    assert "数据闭环自动治理任务" in detail
    assert "清理坏图" in detail
    assert page._governance_table.rowCount() == 1
    assert page._governance_table.item(0, 2).text() == "清理坏图"
    assert notifications[-1] == ("已生成 1 条数据治理任务", "OK")
    page._governance_table.selectRow(0)
    page._governance_status_combo.setCurrentText("已完成")
    page._on_update_governance_status()
    assert notifications[-1] == ("治理任务状态已更新为：已完成", "OK")
