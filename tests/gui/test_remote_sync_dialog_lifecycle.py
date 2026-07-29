from __future__ import annotations

import sys
from pathlib import Path

import yaml

from yolov8.gui.dialogs import remote_sync_dialog as dialog_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


class _Config:
    def __init__(self, values: dict) -> None:
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def _thread(tmp_path, config, parent=None):
    return dialog_module._SyncThread(
        host="edge-a",
        port=22,
        username="operator",
        credential="secret",
        remote_path="/remote/data.zip",
        local_path=str(tmp_path),
        anonymize=False,
        anonymizer_model_path="",
        settings=dialog_module._SyncSettings(
            anonymizer_target_classes=(0,),
            anonymizer_confidence=0.5,
        ),
        config=config,
        parent=parent,
    )


def test_remote_sync_thread_cancels_mock_transfer(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setitem(sys.modules, "paramiko", None)
    config = _Config(
        {
            "remote_sync.allow_mock_fallback": True,
            "remote_sync.mock_total_size_bytes": 1000,
            "remote_sync.mock_chunk_size_bytes": 1,
            "remote_sync.mock_sleep_sec": 0.001,
        }
    )
    thread = _thread(tmp_path, config)
    progress: list[tuple[int, int]] = []
    cancelled: list[bool] = []
    results: list[dict] = []
    errors: list[str] = []
    thread.progress_update.connect(
        lambda transferred, total: progress.append((transferred, total))
    )
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    try:
        thread.start()
        qtbot.waitUntil(lambda: bool(progress), timeout=2_000)
        thread.request_stop()
        assert thread.wait(2_000) is True
        qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)

        assert len(progress) < 1000
        assert results == []
        assert errors == []
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(2_000)


def test_remote_sync_dialog_shutdown_retains_thread_after_timeout(qtbot) -> None:
    dialog = dialog_module.RemoteSyncDialog()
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
    dialog.t_sync = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog.t_sync is thread


def test_remote_sync_dialog_progress_handles_large_byte_counts(qtbot) -> None:
    dialog = dialog_module.RemoteSyncDialog()
    qtbot.addWidget(dialog)

    dialog._on_progress(3_000_000_000, 4_000_000_000)

    assert dialog.prog.value() == 750
    assert "75.0%" in dialog.prog.format()


def test_remote_sync_config_is_synchronized() -> None:
    gui_settings = []
    engine_settings = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        gui_settings.append(document["gui"]["defaults"]["remote_sync_dialog"])
        engine_settings.append(document["remote_sync"])

    assert all(value == gui_settings[0] for value in gui_settings)
    assert all(value == engine_settings[0] for value in engine_settings)
    assert gui_settings[0]["background_thread_shutdown_timeout_ms"] == 3000
    assert engine_settings[0]["allow_mock_fallback"] is False
