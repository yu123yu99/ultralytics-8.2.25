from types import SimpleNamespace

import pytest

from yolov8.gui.widgets import mlops_page as mlops_page_module
from yolov8.gui.widgets import mlops_page_helpers as mlops_helpers_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default


@pytest.fixture(autouse=True)
def _empty_resource_queue(monkeypatch):
    monkeypatch.setattr(mlops_page_module, "list_resource_queue_items", lambda: [])


def test_mlops_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)

    assert page is not None
    assert mlops_helpers_module._DriftGauge.__module__.endswith("mlops_page_helpers")
    assert page._build_ui.__module__.endswith("mlops_page_sections")
    assert page._drift_gauge is not None
    assert page._task_table.columnCount() == 6
    assert page._resource_queue_table.columnCount() == 7
    assert page._threshold_spin.value() == get_gui_float_default("mlops.drift_threshold_pct")
    assert page._idle_start_spin.value() == get_gui_int_default("mlops.idle_start_hour")
    assert page._idle_end_spin.value() == get_gui_int_default("mlops.idle_end_hour")
    assert page._max_auto_spin.value() == get_gui_int_default("mlops.max_auto_train_count")


def test_mlops_page_timer_interval_uses_gui_default(qtbot):
    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)

    assert page._timer.interval() == get_gui_int_default("mlops.refresh_interval_ms")


def test_mlops_page_support_matrix_visible(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_mlops_page_apply_config_updates_runtime(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )

    notifications = []
    monkeypatch.setattr(
        mlops_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    updated = {}

    class _FakeMLOps:
        def update_config(self, **kwargs):
            updated.update(kwargs)

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)
    page._mlops = _FakeMLOps()
    page._data_lbl.setText(r"D:\datasets\factory.yaml")
    page._threshold_spin.setValue(12.5)
    page._idle_start_spin.setValue(1)
    page._idle_end_spin.setValue(5)
    page._max_auto_spin.setValue(7)

    page._on_apply_config()

    assert updated["data_config"] == r"D:\datasets\factory.yaml"
    assert page._mlops._threshold_pct == 12.5
    assert page._mlops._idle_start == 1
    assert page._mlops._idle_end == 5
    assert page._mlops._max_auto == 7
    assert notifications[-1] == ("策略配置已应用", "OK")


def test_mlops_page_refresh_task_table_updates_rows(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )

    class _Status:
        def __init__(self, value):
            self.value = value

    tasks = [
        SimpleNamespace(
            task_id=1,
            trigger_reason="manual",
            status=_Status("pending"),
            triggered_at=1_700_000_000,
            duration_s=None,
            result=None,
            error=None,
        ),
        SimpleNamespace(
            task_id=2,
            trigger_reason="drift",
            status=_Status("done"),
            triggered_at=1_700_000_060,
            duration_s=32,
            result={"success": True},
            error=None,
        ),
    ]

    class _FakeMLOps:
        def get_tasks(self):
            return tasks

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)
    page._mlops = _FakeMLOps()

    page._refresh_task_table()

    assert page._task_table.rowCount() == 2
    assert page._task_table.item(0, 0).text() == "2"
    assert page._task_table.item(0, 2).text() == "已完成"
    assert page._task_table.item(0, 5).text() == "成功"
    assert page._task_table.item(1, 2).text() == "等待中"


def test_mlops_page_schedule_center_can_refresh_rows(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )

    records = [
        SimpleNamespace(
            dataset_path=r"D:\datasets\factory.yaml",
            task_type="train",
            next_run_at="2026-04-22 02:00:00",
            last_run_at="2026-04-21 02:00:00",
            last_status="已提交训练任务 #3",
            schedule_id="schedule_1",
        ),
        SimpleNamespace(
            dataset_path=r"D:\datasets\factory.yaml",
            task_type="validate",
            next_run_at="2026-04-22 06:00:00",
            last_run_at="",
            last_status="待执行",
            schedule_id="schedule_2",
        ),
    ]

    monkeypatch.setattr(mlops_page_module, "list_training_schedule_records", lambda: records)

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)
    page._refresh_schedule_table()

    assert page._schedule_table.rowCount() == 2
    assert page._schedule_table.item(0, 1).text() == "夜间训练"
    assert "factory" in page._schedule_table.item(0, 0).text()
    assert "当前共有 2 条" in page._schedule_status_lbl.text()


def test_mlops_page_scheduled_validate_can_write_report_center(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )

    called = []
    monkeypatch.setattr(
        mlops_page_module,
        "execute_scheduled_validation_job",
        lambda model_path, dataset_path, imgsz=640: called.append((model_path, dataset_path, imgsz))
        or {"model_path": model_path, "metrics": {"mAP50": 0.9123}},
    )
    monkeypatch.setattr(
        mlops_page_module,
        "check_training_resource_guard",
        lambda: SimpleNamespace(allowed=True, issues=[]),
    )

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)
    page._config.set("prediction.imgsz", 960)

    record = SimpleNamespace(
        model_path="yolov8/weights/factory_best.pt",
        dataset_path=r"D:\datasets\factory.yaml",
    )
    result = page._execute_scheduled_validate(record)

    assert called == [("yolov8/weights/factory_best.pt", r"D:\datasets\factory.yaml", 960)]
    assert "mAP50=0.9123" in result


def test_mlops_page_resource_guard_delays_scheduled_tasks(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )
    monkeypatch.setattr(
        mlops_page_module,
        "check_training_resource_guard",
        lambda: SimpleNamespace(allowed=False, issues=["磁盘空间不足"]),
    )
    queued = []
    monkeypatch.setattr(
        mlops_page_module,
        "enqueue_resource_guard_task",
        lambda task_type, payload, issue="": queued.append((task_type, payload, issue)),
    )

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)
    record = SimpleNamespace(
        model_path="yolov8/weights/factory_best.pt",
        dataset_path=r"D:\datasets\factory.yaml",
    )

    assert "资源不足，训练已进入排队中心" in page._execute_scheduled_train(record)
    assert "资源不足，验证已进入排队中心" in page._execute_scheduled_validate(record)
    assert queued[0][0] == "scheduled_train"
    assert queued[1][0] == "scheduled_validate"


def test_mlops_page_resource_queue_table_can_refresh(qtbot, monkeypatch):
    monkeypatch.setattr(
        mlops_page_module.MLOpsPage,
        "_setup_timer",
        lambda self: None,
    )
    queue_items = [
        SimpleNamespace(
            queue_id="queue_1",
            task_type="scheduled_validate",
            status="等待资源",
            attempts=1,
            last_issue="CUDA 显存不足",
            last_result="",
            next_retry_at="2026-04-21 23:00:00",
            payload={"dataset_path": r"D:\datasets\factory.yaml", "model_path": "yolov8/weights/site_best.pt"},
        )
    ]
    monkeypatch.setattr(mlops_page_module, "list_resource_queue_items", lambda: queue_items)

    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)
    page._refresh_resource_queue_table()

    assert page._resource_queue_table.rowCount() == 1
    assert page._resource_queue_table.item(0, 1).text() == "验证"
    assert page._resource_queue_table.item(0, 2).text() == "等待资源"
    assert page._resource_queue_table.item(0, 3).text() == "factory.yaml"


def test_mlops_page_feeds_live_confidences_to_drift_sentinel(qtbot, monkeypatch):
    monkeypatch.setattr(mlops_page_module.MLOpsPage, "_setup_timer", lambda self: None)
    page = mlops_page_module.MLOpsPage()
    qtbot.addWidget(page)

    class FakeMLOps:
        def __init__(self):
            self.batches = []

        def record_batch_conf(self, confidences):
            self.batches.append(confidences)

    page._mlops = FakeMLOps()
    page.feed_stats({"confidences": [0.91, 0.72]}, cam_id=3)
    page.feed_stats({"class_counts": {"person": 1}}, cam_id=3)

    assert page._mlops.batches == [[0.91, 0.72]]
