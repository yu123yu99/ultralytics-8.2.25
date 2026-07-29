import time

from yolov8.gui.widgets import flywheel_page as flywheel_page_module
from yolov8.gui.widgets.flywheel_page_helpers import _FlywheelWorker
from yolov8.gui.widgets.operation_status import STATUS_WARNING


def test_flywheel_page_uses_extracted_helpers_and_sections(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)

    assert page is not None
    assert flywheel_page_module._FlowDiagram.__module__.endswith(
        "flywheel_page_helpers"
    )
    assert flywheel_page_module._StatCard.__module__.endswith(
        "flywheel_page_helpers"
    )
    assert flywheel_page_module._FlywheelWorker.__module__.endswith(
        "flywheel_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("flywheel_page_sections")
    assert page._make_history_panel.__module__.endswith("flywheel_page_sections")


def test_flywheel_page_refresh_history_uses_extracted_sections(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)
    page._history = [
        {
            "started_at": "2026-04-15T12:00:00",
            "elapsed_sec": 42,
            "step1_mining": {"sampled_hard": 5},
            "step3_validation": {"passed": 3},
            "step4_finetune": {"triggered": True},
        }
    ]

    page._refresh_history()

    assert "1 次" in page._hist_title.text()


def test_flywheel_worker_reports_cooperative_cancellation():
    worker = _FlywheelWorker("candidates", "output", "uncertainty", None)
    cancelled: list[bool] = []
    completed: list[dict] = []
    errors: list[str] = []
    finished: list[bool] = []
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.completed.connect(completed.append)
    worker.error_occurred.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.request_stop()
    worker.run()

    assert cancelled == [True]
    assert completed == []
    assert errors == []
    assert finished == [True]


def test_flywheel_page_stop_requests_worker_cancellation(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)

    class WorkerStub:
        stop_requested = False

        def request_stop(self):
            self.stop_requested = True

    class ThreadStub:
        interruption_requested = False

        @staticmethod
        def isRunning():
            return True

        def requestInterruption(self):
            self.interruption_requested = True

    worker = WorkerStub()
    thread = ThreadStub()
    page._flywheel_worker = worker
    page._flywheel_thread = thread
    page._stop_btn.setEnabled(True)

    page._on_stop_flywheel()

    assert worker.stop_requested is True
    assert thread.interruption_requested is True
    assert page._stop_btn.isEnabled() is False
    assert page._status.objectName() == STATUS_WARNING
    assert "当前样本" in page._status.text()


def test_flywheel_page_cancelled_state_and_cleanup(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)
    page._flywheel_worker = object()
    page._flywheel_thread = object()

    page._on_flywheel_cancelled()
    page._on_flywheel_done()

    assert "已终止" in page._status.text()
    assert page._status.objectName() == STATUS_WARNING
    assert page._flywheel_worker is None
    assert page._flywheel_thread is None


def test_flywheel_page_shutdown_waits_for_cooperative_stop(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)

    class WorkerStub:
        stop_requested = False

        def request_stop(self):
            self.stop_requested = True

    class ThreadStub:
        running = True
        interruption_requested = False
        waited_ms: list[int] = []

        def isRunning(self):
            return self.running

        def requestInterruption(self):
            self.interruption_requested = True

        def wait(self, timeout_ms):
            self.waited_ms.append(timeout_ms)
            self.running = False
            return True

    worker = WorkerStub()
    thread = ThreadStub()
    page._flywheel_worker = worker
    page._flywheel_thread = thread

    assert page.shutdown_background_tasks(timeout_ms=37) is True
    assert worker.stop_requested is True
    assert thread.interruption_requested is True
    assert thread.waited_ms == [37]
    assert page._flywheel_worker is None
    assert page._flywheel_thread is None


def test_flywheel_page_shutdown_retains_running_thread_after_timeout(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)

    class WorkerStub:
        @staticmethod
        def request_stop():
            return None

    class ThreadStub:
        @staticmethod
        def isRunning():
            return True

        @staticmethod
        def requestInterruption():
            return None

        @staticmethod
        def wait(_timeout_ms):
            return False

    worker = WorkerStub()
    thread = ThreadStub()
    page._flywheel_worker = worker
    page._flywheel_thread = thread

    assert page.shutdown_background_tasks(timeout_ms=0) is False
    assert page._flywheel_worker is worker
    assert page._flywheel_thread is thread


def test_flywheel_page_real_thread_stops_cooperatively(
    qtbot,
    monkeypatch,
    tmp_path,
):
    from yolov8.data import data_flywheel as data_flywheel_module

    def run_until_cancelled(
        _self,
        candidate_images_dir,
        output_dataset_dir,
        labeled_images_dir=None,
        strategy="uncertainty",
        *,
        should_cancel=None,
        on_step=None,
    ):
        del (
            candidate_images_dir,
            output_dataset_dir,
            labeled_images_dir,
            strategy,
        )
        if on_step is not None:
            on_step(0)
        while should_cancel is None or not should_cancel():
            time.sleep(0.005)
        raise data_flywheel_module.FlywheelCancelledError(
            "数据飞轮已取消"
        )

    monkeypatch.setattr(
        data_flywheel_module.DataFlywheel,
        "run_cycle",
        run_until_cancelled,
    )
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)
    page._candidate_dir = str(tmp_path / "candidates")
    page._output_dir = str(tmp_path / "output")

    try:
        page._on_start_flywheel()
        qtbot.waitUntil(
            lambda: (
                page._flywheel_thread is not None
                and page._flywheel_thread.isRunning()
            ),
            timeout=2_000,
        )
        page._on_stop_flywheel()
        qtbot.waitUntil(
            lambda: page._flywheel_thread is None,
            timeout=2_000,
        )

        assert "已终止" in page._status.text()
        assert page._status.objectName() == STATUS_WARNING
        assert page._start_btn.isEnabled() is True
        assert page._stop_btn.isEnabled() is False
        assert page._flywheel_worker is None
    finally:
        assert page.shutdown_background_tasks(timeout_ms=2_000) is True
