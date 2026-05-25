from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QMessageBox

from yolov8.gui.widgets import model_library_page as model_library_page_module
from yolov8.utils.model_artifacts import record_model_validation_result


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


def _prepare_weights(tmp_path: Path) -> None:
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / "yolov8n.pt").write_bytes(b"base")
    (weights_dir / "shape3_best.pt").write_bytes(b"trained")
    (weights_dir / "manual_custom.pt").write_bytes(b"manual")


def _select_row(page, model_name: str) -> None:
    for row in range(page._model_table.rowCount()):
        if page._model_table.item(row, 0).text() == model_name:
            page._model_table.selectRow(row)
            return
    raise AssertionError(model_name)


def test_model_library_page_phase2_blocks_default_switch_and_delete(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    record_model_validation_result(
        "yolov8/weights/shape3_best.pt",
        "data/shape.yaml",
        {"mAP50": 0.91, "Precision": 0.88, "Recall": 0.86},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 21, 11, 0, 0),
    )
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    notifications = []

    def _gate(action_type, **kwargs):
        if action_type == "model_default_switch":
            return type(
                "Gate",
                (),
                {
                    "allowed": False,
                    "issues": ["该模型尚未通过默认切换门禁检查"],
                    "suggestions": ["请先确认发布条件"],
                    "report_path": "runs/ops_center/gate/model_default_switch.md",
                },
            )()
        if action_type == "model_delete":
            return type(
                "Gate",
                (),
                {
                    "allowed": False,
                    "issues": ["删除前必须先完成站点备份"],
                    "suggestions": ["请先创建站点备份"],
                    "report_path": "runs/ops_center/gate/model_delete.md",
                },
            )()
        raise AssertionError(action_type)

    monkeypatch.setattr(model_library_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(model_library_page_module, "run_operation_gate_check", _gate)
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

    _select_row(page, "manual_custom.pt")
    page._on_set_prediction_default()
    assert config.get("prediction.model_path") == "yolov8/weights/yolov8n.pt"
    assert "门禁未通过" in page._detail_text.toPlainText()
    assert notifications[-1] == ("推理默认模型门禁未通过", "WARN")

    page._on_delete_selected()
    assert (tmp_path / "yolov8" / "weights" / "manual_custom.pt").exists()
    assert "删除前必须先完成站点备份" in page._detail_text.toPlainText()
    assert notifications[-1] == ("模型删除门禁未通过", "WARN")


def test_model_library_page_phase2_can_update_metrics_and_promote_ab(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    notifications = []
    prediction_updates = []
    experiment = SimpleNamespace(
        experiment_id="ab_phase2_001",
        created_at="2026-04-25 18:10:00",
        baseline_model_path="yolov8/weights/yolov8n.pt",
        baseline_model_name="yolov8n.pt",
        candidate_model_path="yolov8/weights/manual_custom.pt",
        candidate_model_name="manual_custom.pt",
        site_name="一号站点",
        camera_name="cam_01",
        traffic_ratio=35,
        recommendation="建议先灰度",
        summary="候选模型指标更优，建议小流量上线。",
        applied_as_default=False,
        baseline_online_fps=0.0,
        candidate_online_fps=0.0,
        baseline_online_alert_rate=0.0,
        candidate_online_alert_rate=0.0,
        baseline_online_hit_rate=0.0,
        candidate_online_hit_rate=0.0,
        last_metrics_at="",
        stop_loss_alert_increase_pct=20.0,
        stop_loss_fps_drop_pct=15.0,
        stop_loss_hit_rate_drop_pct=10.0,
        runtime_status="待采集线上指标",
        stop_loss_triggered=False,
        stop_loss_reason="",
        promote_ready=False,
        promoted_release_id="",
        promoted_at="",
    )
    state = {"experiments": [experiment]}

    def _clone(**updates):
        state["experiments"][0] = SimpleNamespace(**{**state["experiments"][0].__dict__, **updates})
        return state["experiments"][0]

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
    monkeypatch.setattr(model_library_page_module, "list_model_ab_experiments", lambda **kwargs: list(state["experiments"]))
    monkeypatch.setattr(
        model_library_page_module,
        "update_model_ab_runtime_metrics",
        lambda experiment_id, **kwargs: _clone(
            baseline_online_fps=kwargs["baseline_fps"],
            candidate_online_fps=kwargs["candidate_fps"],
            baseline_online_alert_rate=kwargs["baseline_alert_rate"],
            candidate_online_alert_rate=kwargs["candidate_alert_rate"],
            baseline_online_hit_rate=kwargs["baseline_hit_rate"],
            candidate_online_hit_rate=kwargs["candidate_hit_rate"],
            stop_loss_alert_increase_pct=kwargs["stop_loss_alert_increase_pct"],
            stop_loss_fps_drop_pct=kwargs["stop_loss_fps_drop_pct"],
            stop_loss_hit_rate_drop_pct=kwargs["stop_loss_hit_rate_drop_pct"],
            runtime_status="已采集线上指标",
            last_metrics_at="2026-04-25 18:12:00",
        ),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "evaluate_model_ab_experiment",
        lambda experiment_id, **kwargs: _clone(runtime_status="可转正式发布", promote_ready=True),
    )
    monkeypatch.setattr(
        model_library_page_module,
        "promote_model_ab_experiment",
        lambda experiment_id, **kwargs: _clone(
            runtime_status="已转正式发布",
            promote_ready=True,
            promoted_release_id="release_ab_phase2_001",
            promoted_at="2026-04-25 18:15:00",
            applied_as_default=True,
        ),
    )

    page = model_library_page_module.ModelLibraryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.prediction_default_changed.connect(prediction_updates.append)

    _select_row(page, "manual_custom.pt")
    page._ab_table.selectRow(0)
    page._ab_baseline_fps_spin.setValue(25.0)
    page._ab_candidate_fps_spin.setValue(24.2)
    page._ab_baseline_alert_spin.setValue(3.0)
    page._ab_candidate_alert_spin.setValue(3.1)
    page._ab_baseline_hit_spin.setValue(91.0)
    page._ab_candidate_hit_spin.setValue(92.5)
    page._on_update_ab_metrics()

    assert page._ab_table.rowCount() == 1
    assert page._ab_table.columnCount() == 9
    assert page._ab_table.item(0, 5).text() == "已采集线上指标"

    page._on_evaluate_ab_experiment()
    assert page._ab_table.item(0, 7).text() == "可转正式"

    page._release_approver_edit.setText("运维主管")
    page._release_note_edit.setText("A/B 达标转正式发布")
    page._on_promote_ab_experiment()

    assert prediction_updates == ["yolov8/weights/manual_custom.pt"]
    assert page._ab_table.item(0, 7).text() == "已转正式"
    assert "A/B 灰度实验转正式发布已完成" in page._detail_text.toPlainText()
    assert notifications[-1] == ("已将 manual_custom.pt 转为正式发布模型", "OK")
