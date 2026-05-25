import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QMessageBox, QWidget

from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import model_library_page as model_library_page_module
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.utils.model_artifacts import (
    HistoricalTrainingArchiveResult,
    record_model_validation_result,
)


class _DummyConfig:
    def __init__(self, data: dict | None = None):
        self._data = data or {}
        self.saved = False

    def get(self, key: str, default=None):
        value = self._data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value

    def set(self, key: str, value):
        current = self._data
        parts = key.split(".")
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value

    def save(self):
        self.saved = True

    def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
        return self.get("prediction.model_path", default) or default

    def set_model_path(self, model_path: str):
        self.set("prediction.model_path", model_path)


class _SupportProfileStub:
    def __init__(self, version: str, task_label: str, enabled: set[str], reason: str = "", notes=None):
        self.version = version
        self.task_label = task_label
        self._enabled = set(enabled)
        self._reason = reason
        self.notes = list(notes or [])

    def capability_enabled(self, capability: str) -> bool:
        return capability in self._enabled

    def capability_reason(self, capability: str) -> str:
        return "" if capability in self._enabled else self._reason


def _prepare_weights(tmp_path: Path) -> None:
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "yolov8n.pt").write_bytes(b"base")
    (weights_dir / "shape3_best.pt").write_bytes(b"trained")
    (weights_dir / "manual_custom.pt").write_bytes(b"manual")


def _select_row(page, model_name: str) -> None:
    for row in range(page._model_table.rowCount()):
        if page._model_table.item(row, 0).text() == model_name:
            page._model_table.selectRow(row)
            return
    raise AssertionError(f"未找到模型行: {model_name}")


def test_model_library_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "training": {"model_path": "yolov8/weights/shape3_best.pt"},
            "gui": {
                "defaults": {
                    "model_library": {
                        "cleanup_keep_groups": 7,
                        "ab_candidate_ratio_pct": 41,
                        "ab_metric_step": 0.25,
                        "ab_stop_loss_step": 2.5,
                        "ab_stop_loss_alert_pct": 21.0,
                        "ab_stop_loss_fps_pct": 16.0,
                        "ab_stop_loss_hit_pct": 11.0,
                    },
                },
            },
        }
    )
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(gui_defaults_module, "get_config_manager", lambda: config)

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._build_ui.__module__.endswith("model_library_page_sections")
    assert page._model_table.rowCount() == 3
    assert page._cleanup_keep_spin.value() == 7
    assert page._ab_ratio_spin.value() == 41
    assert page._ab_baseline_fps_spin.singleStep() == 0.25
    assert page._ab_candidate_hit_spin.singleStep() == 0.25
    assert page._ab_stop_loss_alert_spin.singleStep() == 2.5
    assert page._ab_stop_loss_alert_spin.value() == 21.0
    assert page._ab_stop_loss_fps_spin.value() == 16.0
    assert page._ab_stop_loss_hit_spin.value() == 11.0

    row_texts = {
        page._model_table.item(row, 0).text(): (
            page._model_table.item(row, 1).text(),
            page._model_table.item(row, 2).text(),
            page._model_table.item(row, 5).text(),
        )
        for row in range(page._model_table.rowCount())
    }
    assert row_texts["yolov8n.pt"][0] == "基础模型"
    assert row_texts["yolov8n.pt"][1] == "目标检测"
    assert "推理默认" in row_texts["yolov8n.pt"][2]
    assert row_texts["shape3_best.pt"][0] == "训练归档"
    assert "训练默认" in row_texts["shape3_best.pt"][2]
    assert row_texts["manual_custom.pt"][0] == "手动入库"
    assert row_texts["manual_custom.pt"][1] == "未设置"


def test_model_library_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({})
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module,
        "build_yolo_support_matrix",
        lambda config=None: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
            ),
            _SupportProfileStub(
                "YOLOX",
                "目标检测",
                {"train", "validate", "report", "leaderboard"},
                reason="当前运行时尚未接入统一推理/导出入口。",
            ),
        ],
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() == 2
    assert page._support_table.columnCount() == 12
    assert page._support_table.item(0, 0).text() == "YOLO26"
    assert page._support_table.item(0, 2).text() == "支持"
    assert page._support_table.item(1, 4).text() == "灰置"
    assert "2 个家族/任务条目" in page._support_summary_lbl.text()


def test_model_library_page_ecosystem_capability_smoke_visible(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({})
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._on_ecosystem_capability_smoke_done(
        [
            SimpleNamespace(
                display_name="YOLOX",
                predict_enabled=True,
                predict_count=3,
                predict_reason="",
                track_enabled=True,
                track_ids=[1, 2],
                track_reason="",
                export_enabled=True,
                export_format="onnx",
                export_output_path="D:/tmp/yolox.onnx",
                export_reason="",
            ),
            SimpleNamespace(
                display_name="PP-YOLOE",
                predict_enabled=True,
                predict_count=2,
                predict_reason="",
                track_enabled=True,
                track_ids=[],
                track_reason="",
                export_enabled=False,
                export_format="onnx",
                export_output_path="",
                export_reason="paddle2onnx ABI 不兼容",
            ),
        ]
    )

    assert page._support_smoke_table.rowCount() == 2
    assert page._support_smoke_table.columnCount() == 5
    assert page._support_smoke_table.item(0, 0).text() == "YOLOX"
    assert page._support_smoke_table.item(0, 1).text() == "通过(3)"
    assert page._support_smoke_table.item(0, 2).text() == "通过(2)"
    assert page._support_smoke_table.item(1, 3).text() == "灰置"
    assert "已完成 2 个外部生态家族的能力 Smoke" in page._support_smoke_summary_lbl.text()


def test_model_library_page_action_buttons_follow_capability_matrix(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)

    def _build_profile(model_path, config=None):
        path_text = str(model_path)
        if path_text.endswith("manual_custom.pt"):
            return _SupportProfileStub(
                "YOLOv4/Darknet",
                "鐩爣妫€娴?",
                {"train", "validate", "report", "leaderboard"},
                reason="当前模型暂未接入统一推理 / A/B / 发布链路。",
            )
        return _SupportProfileStub(
            "YOLO26",
            "鐩爣妫€娴?",
            {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
        )

    monkeypatch.setattr(model_library_page_module, "build_model_profile", _build_profile)

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    _select_row(page, "manual_custom.pt")

    assert page._set_prediction_btn.isEnabled() is False
    assert page._ab_experiment_btn.isEnabled() is False
    assert page._publish_release_btn.isEnabled() is False
    assert "统一推理" in page._set_prediction_btn.toolTip()


def test_model_library_page_legacy_non_detect_candidate_enables_ab_and_release(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type("Gate", (), {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"})(),
    )

    def _build_profile(model_path, config=None):
        path_text = str(model_path)
        if path_text.endswith("manual_custom.pt"):
            return _SupportProfileStub(
                "YOLOv5",
                "图像分类",
                {"train", "validate", "predict", "export", "report", "leaderboard", "ab_test", "release"},
            )
        return _SupportProfileStub(
            "YOLO26",
            "目标检测",
            {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
        )

    monkeypatch.setattr(model_library_page_module, "build_model_profile", _build_profile)

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    _select_row(page, "manual_custom.pt")

    assert page._set_prediction_btn.isEnabled() is True
    assert page._set_training_btn.isEnabled() is True
    assert page._ab_experiment_btn.isEnabled() is True
    assert page._publish_release_btn.isEnabled() is True
    assert page._ab_experiment_btn.toolTip() == ""
    assert page._publish_release_btn.toolTip() == ""


def test_model_library_page_shows_validation_leaderboard_and_compare(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    record_model_validation_result(
        "yolov8/weights/shape3_best.pt",
        "data/shape.yaml",
        {"mAP50": 0.91, "mAP50-95": 0.62, "Precision": 0.87, "Recall": 0.84},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 0, 0),
    )
    record_model_validation_result(
        "yolov8/weights/manual_custom.pt",
        "data/manual.yaml",
        {"mAP50": 0.82, "mAP50-95": 0.50, "Precision": 0.78, "Recall": 0.75},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )

    config = _DummyConfig({})
    notifications = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type("Gate", (), {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"})(),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    _select_row(page, "shape3_best.pt")
    selected_row = page._model_table.currentRow()
    assert page._model_table.item(selected_row, 3).text() == "mAP50: 0.9100"
    assert page._model_table.item(selected_row, 4).text() == "1"
    assert page._compare_best_btn.isEnabled() is True

    page._on_compare_with_best()

    assert "模型验证一键对比" in page._detail_text.toPlainText()
    assert "排行榜最佳: shape3_best.pt" in page._detail_text.toPlainText()
    assert notifications[-1] == ("当前模型已是验证排行榜最佳模型", "OK")


def test_model_library_page_can_recommend_prediction_default(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    record_model_validation_result(
        "yolov8/weights/shape3_best.pt",
        "data/shape.yaml",
        {"mAP50": 0.93, "mAP50-95": 0.64, "Precision": 0.90, "Recall": 0.88},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 0, 0),
    )
    config = _DummyConfig({"paths": {"data_config": "data/shape.yaml"}})
    notifications = []
    prediction_updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type("Gate", (), {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"})(),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.prediction_default_changed.connect(prediction_updates.append)

    page._on_recommend_default_model()

    assert config.get("prediction.model_path") == "yolov8/weights/shape3_best.pt"
    assert prediction_updates == ["yolov8/weights/shape3_best.pt"]
    assert "模型智能推荐结果" in page._detail_text.toPlainText()
    assert notifications[-1] == ("已将智能推荐模型设为推理默认：shape3_best.pt", "OK")


def test_model_library_page_can_set_prediction_and_training_default(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "training": {"model_path": "yolov8/weights/shape3_best.pt"},
        }
    )
    notifications = []
    prediction_updates = []
    training_updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type("Gate", (), {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"})(),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.prediction_default_changed.connect(prediction_updates.append)
    page.training_default_changed.connect(training_updates.append)

    _select_row(page, "manual_custom.pt")
    page._on_set_prediction_default()

    assert config.get("prediction.model_path") == "yolov8/weights/manual_custom.pt"
    assert prediction_updates == ["yolov8/weights/manual_custom.pt"]
    assert notifications[-1] == ("已将 manual_custom.pt 设为当前推理默认模型", "OK")

    page._on_set_training_default()

    assert config.get("training.model_path") == "yolov8/weights/manual_custom.pt"
    assert training_updates == ["yolov8/weights/manual_custom.pt"]
    assert notifications[-1] == ("已将 manual_custom.pt 设为当前训练默认模型", "OK")
    assert config.saved is True


def test_model_library_page_can_create_and_apply_ab_experiment(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    record_model_validation_result(
        "yolov8/weights/yolov8n.pt",
        "data/factory.yaml",
        {"mAP50": 0.80, "mAP50-95": 0.50, "Precision": 0.79, "Recall": 0.77},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 21, 9, 0, 0),
    )
    record_model_validation_result(
        "yolov8/weights/manual_custom.pt",
        "data/factory.yaml",
        {"mAP50": 0.86, "mAP50-95": 0.58, "Precision": 0.84, "Recall": 0.82},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 21, 10, 0, 0),
    )
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    notifications = []
    experiments = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type("Gate", (), {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"})(),
    )

    def _create_ab(model_path, **kwargs):
        record = SimpleNamespace(
            experiment_id="ab_001",
            created_at="2026-04-21 10:30:00",
            baseline_model_path=kwargs.get("baseline_model_path", "yolov8/weights/yolov8n.pt"),
            baseline_model_name="yolov8n.pt",
            candidate_model_path=model_path,
            candidate_model_name="manual_custom.pt",
            site_name=kwargs.get("site_name", "一号站点"),
            camera_name=kwargs.get("camera_name", "cam_01"),
            traffic_ratio=kwargs.get("traffic_ratio", 30),
            recommendation="建议优先灰度",
            summary="候选模型指标更优，建议先做小流量灰度。",
            applied_as_default=False,
        )
        experiments[:] = [record]
        return record

    def _list_ab(**kwargs):
        return list(experiments)

    def _mark_applied(experiment_id, **kwargs):
        experiments[:] = [
            SimpleNamespace(**{**item.__dict__, "applied_as_default": True}) if item.experiment_id == experiment_id else item
            for item in experiments
        ]
        return experiments[0]

    monkeypatch.setattr(model_library_page_module, "create_model_ab_experiment", _create_ab)
    monkeypatch.setattr(model_library_page_module, "list_model_ab_experiments", _list_ab)
    monkeypatch.setattr(model_library_page_module, "mark_model_ab_experiment_applied", _mark_applied)

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    _select_row(page, "manual_custom.pt")
    page._ab_site_edit.setText("一号站点")
    page._ab_camera_edit.setText("cam_01")
    page._ab_ratio_spin.setValue(35)
    page._on_create_ab_experiment()

    assert page._ab_table.rowCount() == 1
    assert page._ab_table.item(0, 4).text() == "建议优先灰度"
    assert "模型 A/B 灰度实验" in page._detail_text.toPlainText()
    assert notifications[-1] == ("已生成 A/B 灰度方案：manual_custom.pt", "OK")

    page._ab_table.selectRow(0)
    page._on_apply_ab_candidate()

    assert config.get("prediction.model_path") == "yolov8/weights/manual_custom.pt"
    assert page._ab_table.item(0, 5).text() == "已采纳"


def test_model_library_page_sorting_and_import_history(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "training": {"model_path": "yolov8/weights/shape3_best.pt"},
        }
    )
    notifications = []
    updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    def fake_archive(project_root=None):
        imported = tmp_path / "yolov8" / "weights" / "shape9_best.pt"
        imported.write_bytes(b"imported-history")
        return HistoricalTrainingArchiveResult(
            discovered_runs=2,
            archived_runs=1,
            archived_rel_paths=["yolov8/weights/shape9_best.pt"],
            primary_rel_paths=["yolov8/weights/shape9_best.pt"],
            skipped_runs=1,
        )

    monkeypatch.setattr(model_library_page_module, "archive_historical_training_models", fake_archive)

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.model_assets_updated.connect(updates.append)

    page._sort_combo.setCurrentIndex(page._sort_combo.findData("name_desc"))
    row_names = [
        page._model_table.item(row, 0).text()
        for row in range(page._model_table.rowCount())
    ]
    assert row_names == ["yolov8n.pt", "shape3_best.pt", "manual_custom.pt"]

    page._on_import_historical_models()
    qtbot.waitUntil(
        lambda: page._archive_thread is None and bool(notifications),
        timeout=5000,
    )

    row_names = [
        page._model_table.item(row, 0).text()
        for row in range(page._model_table.rowCount())
    ]
    assert "shape9_best.pt" in row_names
    assert page._manual_value_lbl.text() == "1"
    assert page._archived_value_lbl.text() == "2"
    assert notifications[-1] == ("历史训练模型导入完成，共新增 1 个模型文件", "OK")
    assert updates == [["yolov8/weights/shape9_best.pt"]]


def test_model_library_page_gray_release_and_rollback(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "paths": {"data_config": "data/factory.yaml"},
        }
    )
    notifications = []
    prediction_updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type(
            "Gate",
            (),
            {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"},
        )(),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.prediction_default_changed.connect(prediction_updates.append)

    _select_row(page, "manual_custom.pt")
    page._release_approver_edit.setText("运维主管")
    page._release_note_edit.setText("夜班产线灰度")
    page._on_publish_gray_release()

    assert config.get("prediction.model_path") == "yolov8/weights/manual_custom.pt"
    assert "manual_custom.pt" in page._release_status_lbl.text()
    assert "审批" in page._release_status_lbl.text()
    assert "签名" in page._release_status_lbl.text()
    assert "审批人: 运维主管" in page._detail_text.toPlainText()
    assert prediction_updates[-1] == "yolov8/weights/manual_custom.pt"

    page._rollback_reason_edit.setText("验证回退")
    page._on_rollback_gray_release()

    assert config.get("prediction.model_path") == "yolov8/weights/yolov8n.pt"
    assert prediction_updates[-1] == "yolov8/weights/yolov8n.pt"
    assert "回滚原因: 验证回退" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "OK"


def test_model_library_page_blocks_publish_when_gate_fails(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "paths": {"data_config": "data/factory.yaml"},
        }
    )
    notifications = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type(
            "Gate",
            (),
            {
                "allowed": False,
                "issues": ["未找到该模型的验证报告"],
                "suggestions": ["请先完成验证"],
                "report_path": "runs/ops_center/gate/model_publish.md",
            },
        )(),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    _select_row(page, "manual_custom.pt")
    page._release_approver_edit.setText("运维主管")
    page._on_publish_gray_release()

    assert config.get("prediction.model_path") == "yolov8/weights/yolov8n.pt"
    assert "模型发布门禁未通过" in page._detail_text.toPlainText()
    assert notifications[-1] == ("模型发布门禁未通过，请先完成健康修复、备份或验证", "WARN")


def test_model_library_page_delete_selected_model_updates_table(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    notifications = []
    updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type(
            "Gate",
            (),
            {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"},
        )(),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.model_assets_updated.connect(updates.append)

    _select_row(page, "manual_custom.pt")
    page._on_delete_selected()

    assert not (tmp_path / "yolov8" / "weights" / "manual_custom.pt").exists()
    assert page._model_table.rowCount() == 2
    assert notifications[-1] == ("已删除模型 manual_custom.pt", "OK")
    assert updates == [["yolov8/weights/manual_custom.pt"]]


def test_model_library_page_cleanup_old_archives_preserves_default_group(qtbot, monkeypatch, tmp_path):
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    for name, payload in {
        "yolov8n.pt": b"base",
        "shape5_best.pt": b"keep-best",
        "shape5_last.pt": b"keep-last",
        "shape4_best.pt": b"delete-me",
        "shape3_best.pt": b"protected",
    }.items():
        (weights_dir / name).write_bytes(payload)
    now = time.time()
    os.utime(weights_dir / "shape5_best.pt", (now, now))
    os.utime(weights_dir / "shape5_last.pt", (now - 1, now - 1))
    os.utime(weights_dir / "shape4_best.pt", (now - 100, now - 100))
    os.utime(weights_dir / "shape3_best.pt", (now - 200, now - 200))

    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "training": {"model_path": "yolov8/weights/shape3_best.pt"},
        }
    )
    notifications = []
    updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        model_library_page_module.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.model_assets_updated.connect(updates.append)
    page._cleanup_keep_spin.setValue(1)

    page._on_cleanup_old_archives()

    assert (weights_dir / "shape5_best.pt").exists()
    assert (weights_dir / "shape5_last.pt").exists()
    assert (weights_dir / "shape3_best.pt").exists()
    assert not (weights_dir / "shape4_best.pt").exists()
    assert notifications[-1] == ("旧归档模型清理完成，共删除 1 个模型文件", "OK")
    assert updates == [["yolov8/weights/shape4_best.pt"]]


def test_model_library_page_can_save_metadata_and_filter_by_task_type(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "training": {"model_path": "yolov8/weights/shape3_best.pt"},
        }
    )
    notifications = []
    updates = []
    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        model_library_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.model_assets_updated.connect(updates.append)

    _select_row(page, "manual_custom.pt")
    page._task_type_edit_combo.setCurrentIndex(page._task_type_edit_combo.findData("segment"))
    page._tags_edit.setText("夜间, 产线")
    page._note_edit.setPlainText("用于夜班产线巡检")

    page._on_save_metadata()

    assert notifications[-1] == ("模型标签与备注已保存", "OK")
    assert updates == [["yolov8/weights/manual_custom.pt"]]
    assert "任务类型: 实例分割" in page._detail_text.toPlainText()
    assert "模型标签: 夜间、产线" in page._detail_text.toPlainText()
    assert "备注说明: 用于夜班产线巡检" in page._detail_text.toPlainText()

    page._task_filter_combo.setCurrentIndex(page._task_filter_combo.findData("segment"))
    row_names = [
        page._model_table.item(row, 0).text()
        for row in range(page._model_table.rowCount())
    ]
    assert row_names == ["manual_custom.pt"]

    page._task_filter_combo.setCurrentIndex(page._task_filter_combo.findData("all"))
    assert page._tag_filter_combo.findData("夜间") >= 0
    page._tag_filter_combo.setCurrentIndex(page._tag_filter_combo.findData("夜间"))
    row_names = [
        page._model_table.item(row, 0).text()
        for row in range(page._model_table.rowCount())
    ]
    assert row_names == ["manual_custom.pt"]

    page._keyword_edit.setText("夜间")
    assert "夜间" in page._detail_text.toPlainText()
    assert "background-color" in page._detail_text.toHtml()


def test_model_library_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)

    assert "model_library" in nav._buttons
    assert nav._buttons["model_library"].toolTip() == "模型库"

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "model_library" in manager._lazy_registry
    page = manager.model_library_page
    assert page is not None
    assert page.__class__.__name__ == "ModelLibraryPage"
