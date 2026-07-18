import time
from pathlib import Path
from types import SimpleNamespace

from yolov8.gui.widgets import toast_notification as toast_module
from yolov8.gui.widgets import train_page as train_page_module
from yolov8.gui.widgets import train_page_helpers as train_helpers_module
from yolov8.utils.training_amp_guard import prepare_amp_for_training
from yolov8.utils.training_resume_checkpoint import (
    inspect_checkpoint,
    preserve_resume_checkpoint,
    resolve_resume_checkpoint,
)
from yolov8.utils.yolo_legacy_runtime import LegacyRuntimeInfo, LegacyTrainResult


def test_train_page_uses_extracted_helpers_and_sections(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    assert page is not None
    assert train_page_module._CollapsibleSection.__module__.endswith("train_page_helpers")
    assert train_page_module._StdoutCapture.__module__.endswith("train_page_helpers")
    assert train_page_module._TrainWorker.__module__.endswith("train_page_helpers")
    assert train_page_module._AugParamPanel.__module__.endswith("train_page_helpers")
    assert page._build_ui.__module__.endswith("train_page_sections")
    assert page._aug_section.__class__.__module__.endswith("train_page_helpers")
    assert page._aug_panel.__class__.__module__.endswith("train_page_helpers")


def test_stdout_capture_ignores_deleted_qt_signal_source():
    class _DeletedSignal:
        def emit(self, *_args):
            raise RuntimeError("Signal source has been deleted")

    capture = train_helpers_module._StdoutCapture(_DeletedSignal(), _DeletedSignal())

    assert capture.write("hello\n") == len("hello\n")
    capture.flush()
    assert capture.write("still ignored\n") == len("still ignored\n")


def test_amp_guard_quarantines_corrupt_probe_weight(tmp_path):
    probe = tmp_path / "yolo26n.pt"
    probe.write_bytes(b"partial torch checkpoint")

    amp_enabled, warning = prepare_amp_for_training(True, project_root=tmp_path)

    assert amp_enabled is False
    assert not probe.exists()
    assert (tmp_path / "yolo26n.pt.broken").exists()
    assert "AMP" in warning


def test_amp_guard_ignores_stale_corrupt_probe_marker(tmp_path):
    (tmp_path / "yolo26n.pt.broken").write_bytes(b"previous corrupt checkpoint")

    amp_enabled, warning = prepare_amp_for_training(True, project_root=tmp_path)

    assert amp_enabled is True
    assert warning == ""


def test_resume_checkpoint_sidecar_is_preserved_before_strip(tmp_path):
    import torch

    save_dir = tmp_path / "runs" / "detect" / "train"
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True)
    torch.save(
        {
            "epoch": 12,
            "optimizer": {"state": {}, "param_groups": []},
            "scaler": {"scale": 1.0},
            "ema": object(),
            "train_args": {"epochs": 100},
        },
        weights_dir / "last.pt",
    )

    state = preserve_resume_checkpoint(save_dir)

    assert state.resumable
    assert state.path.name == "resume_last.pt"
    assert inspect_checkpoint(weights_dir / "resume_last.pt").epoch == 12


def test_resolve_resume_checkpoint_prefers_resumable_sidecar(tmp_path):
    import torch

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    torch.save(
        {"epoch": -1, "optimizer": None, "scaler": None, "ema": None, "train_args": {"epochs": 100}},
        weights_dir / "last.pt",
    )
    torch.save(
        {
            "epoch": 24,
            "optimizer": {"state": {}, "param_groups": []},
            "scaler": {"scale": 1.0},
            "ema": object(),
            "train_args": {"epochs": 100},
        },
        weights_dir / "resume_last.pt",
    )

    path, warning, state = resolve_resume_checkpoint(weights_dir / "last.pt")

    assert path.name == "resume_last.pt"
    assert state.resumable
    assert "自动切换" in warning


def test_train_page_support_matrix_visible(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert "训练链" in page._support_summary_lbl.text()


def test_train_page_epoch_progress_updates_controls(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    page._epochs_total = 4
    page._progress_bar.setRange(0, page._epochs_total * 1000)
    page._on_epoch_done(2, 1.25, 0.75)

    assert page._progress_bar.value() == 2000
    assert "2 / 4" in page._progress_label.text()
    assert "(50%)" in page._progress_label.text()
    assert page._loss_detail_lbl.text() == "Loss: 1.2500"


def test_train_page_error_status_is_not_overwritten_by_finished(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    cleanup_calls = []
    page._cleanup_thread = lambda: cleanup_calls.append(True)

    page._on_train_error("boom")
    page._on_train_finished()

    assert page._last_train_failed is True
    assert page._status_lbl.objectName() == "StatusError"
    assert cleanup_calls == [True]


def test_train_page_model_artifacts_ready_updates_config_and_label(qtbot, monkeypatch):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    saved = {}
    synced = []
    notifications = []
    monkeypatch.setattr(page._config, "set", lambda key, value: saved.__setitem__(key, value))
    monkeypatch.setattr(page._config, "save", lambda: saved.__setitem__("_saved", True))
    monkeypatch.setattr(
        toast_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page.trained_model_synced.connect(synced.append)

    page._on_model_artifacts_ready(
        {
            "primary_rel_path": "yolov8/weights/shape3_best.pt",
            "copied_rel_paths": [
                "yolov8/weights/shape3_best.pt",
                "yolov8/weights/shape3_last.pt",
            ],
        }
    )

    assert saved == {
        "training.model_path": "yolov8/weights/shape3_best.pt",
        "_saved": True,
    }
    assert page._model_pt_path == "yolov8/weights/shape3_best.pt"
    assert page._model_lbl.text() == "shape3_best.pt"
    assert synced == ["yolov8/weights/shape3_best.pt"]
    assert notifications[-1][1] == "OK"
    assert "shape3_best.pt" in notifications[-1][0]


def test_train_page_resource_guard_blocks_start(qtbot, monkeypatch, tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")
    notifications = []
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.check_training_resource_guard",
        lambda: SimpleNamespace(allowed=False, issues=["磁盘空间不足"]),
    )
    monkeypatch.setattr(
        toast_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = str(data_yaml)
    page._model_pt_path = ""

    page._start_train()

    assert page._thread is None
    assert page._status_lbl.objectName() == "StatusWarn"
    assert notifications[-1][1] == "WARN"


def test_train_page_missing_dataset_reports_status_warning(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        toast_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = ""
    page._model_pt_path = ""

    page._start_train()

    assert page._thread is None
    assert page._status_lbl.objectName() == "StatusWarn"
    assert "请先选择数据集" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_train_page_missing_dataset_file_reports_status_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(
        toast_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = str(tmp_path / "missing_data.yaml")
    page._model_pt_path = ""

    page._start_train()

    assert page._thread is None
    assert page._status_lbl.objectName() == "StatusError"
    assert "数据集路径不存在" in page._status_lbl.text()
    assert "missing_data.yaml" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_train_page_missing_model_file_reports_status_error(qtbot, monkeypatch, tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")
    notifications = []
    monkeypatch.setattr(
        toast_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = str(data_yaml)
    page._model_pt_path = str(tmp_path / "missing_model.pt")

    page._start_train()

    assert page._thread is None
    assert page._status_lbl.objectName() == "StatusError"
    assert "权重文件不存在" in page._status_lbl.text()
    assert "missing_model.pt" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_train_page_feedback_uses_configured_preview_and_toast_duration(
    qtbot, monkeypatch, tmp_path
):
    defaults = {
        "train_page.toast_error_message_max_chars": 4,
        "train_page.toast_error_duration_ms": 1400,
        "train_page.toast_success_duration_ms": 1200,
        "train_page.toast_warning_duration_ms": 1300,
        "train_page.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        train_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        toast_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
                (message, level, duration_ms)
            )
        ),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    page._data_yaml_path = ""
    page._model_pt_path = ""
    page._start_train()
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300

    page._data_yaml_path = str(tmp_path / "missing_data.yaml")
    page._start_train()
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    saved = {}
    monkeypatch.setattr(page._config, "set", lambda key, value: saved.__setitem__(key, value))
    monkeypatch.setattr(page._config, "save", lambda: saved.__setitem__("_saved", True))
    page._on_model_artifacts_ready({"primary_rel_path": "yolov8/weights/best.pt"})
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200

    page._on_train_error("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_train_page_feedback_has_no_inline_toast_or_error_slice():
    source = Path(train_page_module.__file__).read_text(encoding="utf-8")

    assert "msg[:40]" not in source
    assert "message[:40]" not in source
    assert 'ToastNotification.show_message("请先选择数据集 YAML 文件。"' not in source


def test_train_page_classification_dataset_uses_directory_picker(qtbot, monkeypatch, tmp_path):
    class_dir = tmp_path / "classify_dataset"
    class_dir.mkdir()

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._model_pt_path = "yolov8/weights/yolov8n-cls.pt"
    page._refresh_model_capability_state()

    monkeypatch.setattr(
        train_page_module.QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(class_dir)),
    )

    page._on_select_dataset()

    assert page._data_yaml_path == str(class_dir)
    assert page._dataset_lbl.text() == "classify_dataset"


def test_train_page_disables_start_for_sam_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return ""
            return default

        def get_training_model_path(self, default=""):
            return "yolov8/weights/mobile_sam.pt"

    monkeypatch.setattr(train_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    assert page._btn_start.isEnabled() is False
    assert "SAM" in page._btn_start.toolTip()


def test_train_worker_supports_legacy_classification_bridge(monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            mapping = {
                "legacy_runtime.yolov5.root": "D:/legacy/yolov5",
                "training.epochs": 1,
                "training.batch_size": 2,
                "training.imgsz": 224,
                "training.device": "cpu",
                "training.workers": 0,
                "training.name": "legacy-cls",
            }
            return mapping.get(key, default)

    runtime = LegacyRuntimeInfo(
        family="yolov5",
        display_name="YOLOv5",
        root_dir="D:/legacy/yolov5",
        train_script="classify/train.py",
        val_script="classify/val.py",
        available=True,
    )
    synced_payloads = []
    finished = []
    errors = []
    monkeypatch.setattr(train_helpers_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(train_helpers_module, "discover_legacy_runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(train_helpers_module, "legacy_task_bridge_ready", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        train_helpers_module,
        "run_legacy_training",
        lambda *args, **kwargs: LegacyTrainResult(
            save_dir="runs/classify/legacy-cls",
            stdout="",
            command=[],
        ),
    )
    monkeypatch.setattr(
        train_helpers_module,
        "sync_training_run_models",
        lambda save_dir: SimpleNamespace(
            has_models=True,
            save_dir=save_dir,
            primary_rel_path="yolov8/weights/yolov5n-cls_best.pt",
            copied_rel_paths=["yolov8/weights/yolov5n-cls_best.pt"],
        ),
    )

    worker = train_helpers_module._TrainWorker(
        data_yaml="data/classify",
        model_pt="weights/yolov5n-cls.pt",
        resume=False,
    )
    worker.artifacts_ready.connect(synced_payloads.append)
    worker.finished.connect(lambda: finished.append(True))
    worker.error.connect(errors.append)
    worker.run()

    assert not errors
    assert finished == [True]
    assert synced_payloads
    assert synced_payloads[0]["primary_rel_path"] == "yolov8/weights/yolov5n-cls_best.pt"


def test_train_worker_clamps_windows_workers_to_zero_for_gui_stability(monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            mapping = {
                "legacy_runtime.yolov5.root": "D:/legacy/yolov5",
                "training.epochs": 1,
                "training.batch_size": 2,
                "training.imgsz": 224,
                "training.device": "cpu",
                "training.workers": 8,
                "training.max_workers_windows": 0,
                "training.name": "legacy-cls",
            }
            return mapping.get(key, default)

    runtime = LegacyRuntimeInfo(
        family="yolov5",
        display_name="YOLOv5",
        root_dir="D:/legacy/yolov5",
        train_script="classify/train.py",
        val_script="classify/val.py",
        available=True,
    )
    captured = {}
    monkeypatch.setattr(train_helpers_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(train_helpers_module, "discover_legacy_runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(train_helpers_module, "legacy_task_bridge_ready", lambda *args, **kwargs: True)
    monkeypatch.setattr(train_helpers_module, "_is_windows_platform", lambda: True)

    def _fake_legacy_train(*args, **kwargs):
        captured["workers"] = kwargs["workers"]
        return LegacyTrainResult(
            save_dir="runs/classify/legacy-cls",
            stdout="",
            command=[],
        )

    monkeypatch.setattr(train_helpers_module, "run_legacy_training", _fake_legacy_train)
    monkeypatch.setattr(
        train_helpers_module,
        "sync_training_run_models",
        lambda save_dir: SimpleNamespace(
            has_models=False,
            save_dir=save_dir,
            primary_rel_path="",
            copied_rel_paths=[],
        ),
    )

    worker = train_helpers_module._TrainWorker(
        data_yaml="data/classify",
        model_pt="weights/yolov5n-cls.pt",
        resume=False,
    )
    worker.run()

    assert captured["workers"] == 0


def test_train_page_prefers_subprocess_for_windows_modern_training_by_default(qtbot, monkeypatch, tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")
    model_path = tmp_path / "yolov8m.pt"
    model_path.write_bytes(b"stub")

    monkeypatch.setattr(train_page_module.sys, "platform", "win32")
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.check_training_resource_guard",
        lambda: SimpleNamespace(allowed=True, issues=[]),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = str(data_yaml)
    page._model_pt_path = str(model_path)
    page._refresh_model_capability_state()

    called = {"process": 0, "thread": 0}
    monkeypatch.setattr(page, "_start_train_process", lambda: called.__setitem__("process", called["process"] + 1))
    monkeypatch.setattr(page, "_start_train_thread", lambda: called.__setitem__("thread", called["thread"] + 1))

    page._start_train()

    assert called["process"] == 1
    assert called["thread"] == 0


def test_train_page_prefers_subprocess_for_generic_trained_weights_on_windows(qtbot, monkeypatch, tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\n", encoding="utf-8")
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"stub")

    monkeypatch.setattr(train_page_module.sys, "platform", "win32")
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.check_training_resource_guard",
        lambda: SimpleNamespace(allowed=True, issues=[]),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = str(data_yaml)
    page._model_pt_path = str(model_path)
    page._refresh_model_capability_state()

    called = {"process": 0, "thread": 0}
    monkeypatch.setattr(page, "_start_train_process", lambda: called.__setitem__("process", called["process"] + 1))
    monkeypatch.setattr(page, "_start_train_thread", lambda: called.__setitem__("thread", called["thread"] + 1))

    page._start_train()

    assert called["process"] == 1
    assert called["thread"] == 0


def test_train_page_parses_subprocess_markers(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._epochs_total = 10
    page._progress_bar.setRange(0, page._epochs_total * 1000)

    page._handle_process_output_line("__CODEX_EPOCH__|3|1.25|0.75\n")

    assert page._progress_bar.value() == 3000
    assert "3 / 10" in page._progress_label.text()

    page._handle_process_output_line(
        '__CODEX_ARTIFACTS__|{"primary_rel_path":"yolov8/weights/demo_best.pt","copied_rel_paths":["yolov8/weights/demo_best.pt"]}\n'
    )

    assert page._last_synced_model_path == "yolov8/weights/demo_best.pt"


def test_train_page_parses_batch_progress_marker(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._epochs_total = 10
    page._progress_bar.setRange(0, page._epochs_total * 1000)

    page._handle_process_output_line("__CODEX_BATCH__|1|10|25|100|1.2345|0.005000|train\n")

    assert "1 / 10" in page._progress_label.text()
    assert "Batch 25/100" in page._progress_label.text()
    assert page._stage_detail_lbl.text() == "阶段: 训练中"
    assert page._epoch_detail_lbl.text() == "轮次: 1/10"
    assert page._batch_detail_lbl.text() == "Batch: 25/100"
    assert page._loss_detail_lbl.text() == "Loss: 1.2345"
    assert page._lr_detail_lbl.text() == "LR: 0.005000"


def test_train_page_batch_progress_updates_eta_and_speed(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._epochs_total = 10
    page._progress_bar.setRange(0, page._epochs_total * 1000)
    page._train_started_at = time.monotonic() - 120
    page._last_progress_snapshot = (time.monotonic() - 10, 10, 100)

    page._on_batch_progress(1, 10, 30, 100, 1.1111, 0.0025, "train")

    assert page._elapsed_detail_lbl.text().startswith("已耗时: ")
    assert page._eta_detail_lbl.text().startswith("ETA: ")
    assert "batch/s" in page._speed_detail_lbl.text()
    assert "img/s" in page._speed_detail_lbl.text()


def test_train_page_parses_runtime_marker(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    page._handle_process_output_line("__CODEX_RUNTIME__|2|disk\n")

    assert page._runtime_workers_detail_lbl.text() == "Workers: 2"
    assert page._runtime_cache_detail_lbl.text() == "Cache: disk"


def test_train_page_reports_graceful_stop_instead_of_completion(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._stop_requested = True

    page._on_train_finished()

    assert page._status_lbl.objectName() == "StatusWarn"
    assert "已停止" in page._status_lbl.text()
    assert "已停止" in page._stage_detail_lbl.text()
    assert page._stop_requested is False


def test_train_page_parses_subprocess_stopped_marker(qtbot):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    page._handle_process_output_line("__CODEX_STOPPED__\n")

    assert page._stop_requested is True


def test_train_page_stop_all_requests_graceful_process_stop_by_default(qtbot):
    class _FakeProcess:
        class _State:
            NotRunning = 0
            Running = 2

        def __init__(self):
            self._state = self._State.Running
            self.terminated = False
            self.killed = False
            self.deleted = False

        def state(self):
            return self._state

        def terminate(self):
            self.terminated = True

        def waitForFinished(self, _timeout):
            self._state = self._State.NotRunning
            return True

        def kill(self):
            self.killed = True
            self._state = self._State.NotRunning

        def deleteLater(self):
            self.deleted = True

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    process = _FakeProcess()
    page._process = process

    page.stop_all()

    assert process.terminated is False
    assert process.killed is False
    assert process.deleted is False
    assert page._process is process


def test_train_page_stop_all_force_shuts_down_running_process(qtbot):
    class _FakeProcess:
        class _State:
            NotRunning = 0
            Running = 2

        def __init__(self):
            self._state = self._State.Running
            self.terminated = False
            self.killed = False
            self.deleted = False

        def state(self):
            return self._state

        def terminate(self):
            self.terminated = True

        def waitForFinished(self, _timeout):
            self._state = self._State.NotRunning
            return True

        def kill(self):
            self.killed = True
            self._state = self._State.NotRunning

        def deleteLater(self):
            self.deleted = True

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    process = _FakeProcess()
    page._process = process

    page.stop_all(force=True)

    assert process.terminated is True
    assert process.killed is False
    assert process.deleted is True
    assert page._process is None


def test_train_page_forwards_partial_subprocess_stream_immediately(qtbot, monkeypatch):
    page = train_page_module.TrainPage()
    qtbot.addWidget(page)

    captured = []
    monkeypatch.setattr(page._log, "write_stream", lambda text: captured.append(text))
    monkeypatch.setattr(page._log, "flush_now", lambda: captured.append("__flush__"))

    page._process_stdout_buffer = "epoch 1/100 progress..."
    page._drain_process_buffer(stdout=True)

    assert captured == ["epoch 1/100 progress...", "__flush__"]
    assert page._process_stdout_buffer == ""
