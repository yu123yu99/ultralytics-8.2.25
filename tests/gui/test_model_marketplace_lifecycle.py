from __future__ import annotations

import time
from pathlib import Path
from threading import Event

import yaml

from yolov8.deployment import asset_hub as asset_hub_module
from yolov8.gui.dialogs import model_marketplace_dialog as dialog_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def test_asset_hub_returns_per_model_sync_outcomes(monkeypatch, tmp_path) -> None:
    def fake_yolo(model_name: str):
        destination = Path(model_name)
        if destination.name == "bad.pt":
            raise RuntimeError("download failed")
        destination.write_bytes(b"downloaded-model")
        return object()

    monkeypatch.setattr(asset_hub_module, "YOLO", fake_yolo)
    hub = asset_hub_module.AssetHub(target_path=str(tmp_path))

    outcomes = hub.hot_sync(["good.pt", "bad.pt"])

    assert outcomes == {"good.pt": True, "bad.pt": False}


def test_asset_worker_reports_failures_without_counting_them_as_success(
    qtbot,
    monkeypatch,
) -> None:
    class FakeHub:
        def __init__(self, target_path):
            assert target_path

        @staticmethod
        def hot_sync(models):
            model = models[0]
            return {model: model == "good.pt"}

    monkeypatch.setattr(asset_hub_module, "AssetHub", FakeHub)
    thread = dialog_module._AssetWorkerThread(["good.pt", "bad.pt"])
    results: list[dict] = []
    errors: list[str] = []
    thread.sync_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.start()
    assert thread.wait(2_000) is True
    qtbot.waitUntil(lambda: bool(results), timeout=2_000)

    assert results == [{"good.pt": True, "bad.pt": False}]
    assert errors == []


def test_asset_worker_cancels_between_models(qtbot, monkeypatch) -> None:
    first_started = Event()
    release_first = Event()
    calls: list[str] = []

    class FakeHub:
        def __init__(self, target_path):
            assert target_path

        @staticmethod
        def hot_sync(models):
            model = models[0]
            calls.append(model)
            first_started.set()
            release_first.wait(timeout=2)
            return {model: True}

    monkeypatch.setattr(asset_hub_module, "AssetHub", FakeHub)
    thread = dialog_module._AssetWorkerThread(["first.pt", "second.pt"])
    cancelled: list[bool] = []
    results: list[dict] = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.sync_ready.connect(results.append)

    try:
        thread.start()
        qtbot.waitUntil(first_started.is_set, timeout=2_000)
        thread.request_stop()
        release_first.set()
        assert thread.wait(2_000) is True
        qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)

        assert calls == ["first.pt"]
        assert results == []
    finally:
        release_first.set()
        if thread.isRunning():
            thread.request_stop()
            thread.wait(2_000)


def test_marketplace_dialog_recovers_after_check_error(qtbot, monkeypatch) -> None:
    class FakeHub:
        def __init__(self, target_path):
            assert target_path

        @staticmethod
        def check_for_updates():
            raise RuntimeError("manifest unavailable")

    monkeypatch.setattr(asset_hub_module, "AssetHub", FakeHub)
    dialog = dialog_module.ModelMarketplaceDialog()
    qtbot.addWidget(dialog)

    dialog._on_check_updates()
    qtbot.waitUntil(lambda: dialog._sync_thread is None, timeout=3_000)

    assert dialog._btn_check.isEnabled() is True
    assert dialog._btn_cancel.isEnabled() is False
    assert "manifest unavailable" in dialog._sync_status_lbl.text()


def test_marketplace_dialog_shutdown_retains_thread_after_timeout(qtbot) -> None:
    dialog = dialog_module.ModelMarketplaceDialog()
    qtbot.addWidget(dialog)

    class ThreadStub:
        stop_requested = False

        @staticmethod
        def isRunning() -> bool:
            return True

        def request_stop(self) -> None:
            self.stop_requested = True

        @staticmethod
        def wait(_timeout_ms: int) -> bool:
            return False

    thread = ThreadStub()
    dialog._sync_thread = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog._sync_thread is thread


def test_marketplace_dialog_shutdown_waits_for_real_thread(qtbot) -> None:
    dialog = dialog_module.ModelMarketplaceDialog()
    qtbot.addWidget(dialog)

    class BlockingWorker(dialog_module._AssetWorkerThread):
        def run(self) -> None:
            while not self.isInterruptionRequested():
                time.sleep(0.005)

    thread = BlockingWorker(None, parent=dialog)
    dialog._sync_thread = thread
    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=2_000)

    assert dialog.shutdown_background_tasks(timeout_ms=2_000) is True
    assert dialog._sync_thread is None


def test_marketplace_dialog_config_is_synchronized() -> None:
    values = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        values.append(
            document["gui"]["defaults"]["model_marketplace_dialog"][
                "background_thread_shutdown_timeout_ms"
            ]
        )

    assert values == [3000] * len(CONFIG_FILES)
