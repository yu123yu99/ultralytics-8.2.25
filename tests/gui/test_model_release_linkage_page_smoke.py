from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import model_release_linkage_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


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
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / "yolov8n.pt").write_bytes(b"base")
    (weights_dir / "manual_custom.pt").write_bytes(b"candidate")


def test_model_release_linkage_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({})
    monkeypatch.setattr(page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(page_module, "list_model_ab_experiments", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_records", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_rollback_approvals", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_effect_review_v2_reports", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "build_yolo_support_matrix",
        lambda config=None: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
            ),
            _SupportProfileStub(
                "YOLOv4/Darknet",
                "目标检测",
                {"train", "validate", "report", "leaderboard"},
                reason="当前运行时尚未接入统一推理/导出入口。",
            ),
        ],
    )

    page = page_module.ModelReleaseLinkagePage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() == 2
    assert page._support_table.columnCount() == 12
    assert page._support_table.item(0, 0).text() == "YOLO26"
    assert page._support_table.item(0, 2).text() == "支持"
    assert page._support_table.item(1, 4).text() == "灰置"
    assert "2 个家族/任务条目" in page._support_summary_lbl.text()


def test_model_release_linkage_page_action_buttons_follow_capability_matrix(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    monkeypatch.setattr(page_module, "GUIConfigManager", lambda: config)

    ab_record = SimpleNamespace(
        experiment_id="ab_link_001",
        created_at="2026-04-25 18:30:00",
        baseline_model_path="yolov8/weights/yolov8n.pt",
        baseline_model_name="yolov8n.pt",
        candidate_model_path="yolov8/weights/manual_custom.pt",
        candidate_model_name="manual_custom.pt",
        site_name="站点A",
        camera_name="cam_01",
        traffic_ratio=30,
        runtime_status="待采集线上指标",
        promote_ready=False,
        promoted_release_id="",
        stop_loss_triggered=False,
        stop_loss_reason="",
    )

    monkeypatch.setattr(page_module, "list_model_ab_experiments", lambda **kwargs: [ab_record])
    monkeypatch.setattr(page_module, "list_model_release_records", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_rollback_approvals", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_effect_review_v2_reports", lambda **kwargs: [])

    def _build_profile(model_path, config=None):
        path_text = str(model_path)
        if path_text.endswith("manual_custom.pt"):
            return _SupportProfileStub(
                "YOLOv4/Darknet",
                "鐩爣妫€娴?",
                {"train", "validate", "report", "leaderboard"},
                reason="当前模型暂未接入统一推理 / 发布链路。",
            )
        return _SupportProfileStub(
            "YOLO26",
            "鐩爣妫€娴?",
            {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
        )

    monkeypatch.setattr(page_module, "build_model_profile", _build_profile)

    page = page_module.ModelReleaseLinkagePage(project_root=tmp_path)
    qtbot.addWidget(page)
    index = page._model_combo.findData("yolov8/weights/manual_custom.pt")
    page._model_combo.setCurrentIndex(index)

    assert page._publish_selected_btn.isEnabled() is False
    assert page._evaluate_selected_ab_btn.isEnabled() is False
    assert page._promote_selected_ab_btn.isEnabled() is False
    assert "统一推理" in page._publish_selected_btn.toolTip() or "发布链路" in page._publish_selected_btn.toolTip()


def test_model_release_linkage_page_legacy_non_detect_candidate_enables_release_actions(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})
    monkeypatch.setattr(page_module, "GUIConfigManager", lambda: config)

    ab_record = SimpleNamespace(
        experiment_id="ab_link_legacy_001",
        created_at="2026-04-25 18:30:00",
        baseline_model_path="yolov8/weights/yolov8n.pt",
        baseline_model_name="yolov8n.pt",
        candidate_model_path="yolov8/weights/manual_custom.pt",
        candidate_model_name="manual_custom.pt",
        site_name="站点A",
        camera_name="cam_01",
        traffic_ratio=30,
        runtime_status="待采集线上指标",
        promote_ready=True,
        promoted_release_id="",
        stop_loss_triggered=False,
        stop_loss_reason="",
    )

    monkeypatch.setattr(page_module, "list_model_ab_experiments", lambda **kwargs: [ab_record])
    monkeypatch.setattr(page_module, "list_model_release_records", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_rollback_approvals", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_effect_review_v2_reports", lambda **kwargs: [])

    def _build_profile(model_path, config=None):
        path_text = str(model_path)
        if path_text.endswith("manual_custom.pt"):
            return _SupportProfileStub(
                "YOLOv9",
                "实例分割",
                {"train", "validate", "predict", "export", "report", "leaderboard", "ab_test", "release"},
            )
        return _SupportProfileStub(
            "YOLO26",
            "目标检测",
            {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
        )

    monkeypatch.setattr(page_module, "build_model_profile", _build_profile)

    page = page_module.ModelReleaseLinkagePage(project_root=tmp_path)
    qtbot.addWidget(page)
    index = page._model_combo.findData("yolov8/weights/manual_custom.pt")
    page._model_combo.setCurrentIndex(index)
    page._ab_table.selectRow(0)

    assert page._publish_selected_btn.isEnabled() is True
    assert page._evaluate_selected_ab_btn.isEnabled() is True
    assert page._promote_selected_ab_btn.isEnabled() is True
    assert page._publish_selected_btn.toolTip() == ""
    assert page._promote_selected_ab_btn.toolTip() == ""


def test_model_release_linkage_page_runs_full_release_chain(qtbot, monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    config = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}, "paths": {"data_config": "data/factory.yaml"}})
    notifications = []
    prediction_updates = []

    ab_record = SimpleNamespace(
        experiment_id="ab_link_001",
        created_at="2026-04-25 18:30:00",
        baseline_model_path="yolov8/weights/yolov8n.pt",
        baseline_model_name="yolov8n.pt",
        candidate_model_path="yolov8/weights/manual_custom.pt",
        candidate_model_name="manual_custom.pt",
        site_name="一号站点",
        camera_name="cam_01",
        traffic_ratio=30,
        runtime_status="待采集线上指标",
        promote_ready=False,
        promoted_release_id="",
        stop_loss_triggered=False,
        stop_loss_reason="",
    )
    rollback_record = SimpleNamespace(
        approval_id="rollback_001",
        created_at="2026-04-25 18:35:00",
        status="待审批",
        source_model_path="yolov8/weights/manual_custom.pt",
        rollback_target_model="yolov8/weights/yolov8n.pt",
        risk_verdict="建议回滚",
        current_approvers=["运维主管"],
        release_id="release_gray_001",
    )
    state = {
        "abs": [ab_record],
        "releases": [],
        "observations": [],
        "approvals": [rollback_record],
        "reviews": [],
    }

    def _latest_model(records):
        return next(item for item in records if item.relative_path == "yolov8/weights/manual_custom.pt")

    def _replace_ab(**updates):
        state["abs"][0] = SimpleNamespace(**{**state["abs"][0].__dict__, **updates})
        return state["abs"][0]

    def _replace_approval(**updates):
        state["approvals"][0] = SimpleNamespace(**{**state["approvals"][0].__dict__, **updates})
        return state["approvals"][0]

    def _publish(model_path, **kwargs):
        release = SimpleNamespace(
            release_id="release_gray_001",
            released_at="2026-04-25 18:40:00",
            model_path=model_path,
            stage="灰度",
            approved_by=kwargs.get("approved_by", ""),
            approval_status="已审批",
            rolled_back=False,
            note=kwargs.get("note", ""),
        )
        state["releases"] = [release]
        return release

    def _evaluate_observations(**kwargs):
        state["observations"] = [
            SimpleNamespace(
                release_id="release_gray_001",
                window_label="30 分钟",
                status="已完成",
                verdict="建议保留",
                after_fps=24.0,
                before_fps=25.0,
                after_alerts=2,
                before_alerts=3,
                rollback_status="继续观察",
            )
        ]
        return list(state["observations"])

    def _build_review(**kwargs):
        review = SimpleNamespace(
            verdict="建议保留",
            keep_recommendation="保留当前模型",
            fps_delta=-1.0,
            alert_delta=-1,
            risk_score=32.0,
        )
        state["reviews"] = [review]
        return review

    monkeypatch.setattr(page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(page_module, "list_model_ab_experiments", lambda **kwargs: list(state["abs"]))
    monkeypatch.setattr(page_module, "list_model_release_records", lambda **kwargs: list(state["releases"]))
    monkeypatch.setattr(page_module, "list_model_release_observations", lambda **kwargs: list(state["observations"]))
    monkeypatch.setattr(page_module, "list_model_rollback_approvals", lambda **kwargs: list(state["approvals"]))
    monkeypatch.setattr(page_module, "list_model_release_effect_review_v2_reports", lambda **kwargs: list(state["reviews"]))
    monkeypatch.setattr(
        page_module,
        "recommend_model_for_dataset",
        lambda dataset_path, task_type, config, project_root, records: SimpleNamespace(
            record=_latest_model(records),
            reasons=["验证排行榜更优", "最近验证时间更近"],
        ),
    )
    monkeypatch.setattr(
        page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: type("Gate", (), {"allowed": True, "issues": [], "suggestions": [], "report_path": "runs/gate.md"})(),
    )
    monkeypatch.setattr(page_module, "publish_model_gray_release", _publish)
    monkeypatch.setattr(page_module, "evaluate_model_release_observation_windows", _evaluate_observations)
    monkeypatch.setattr(page_module, "build_model_release_effect_review_v2", _build_review)
    monkeypatch.setattr(
        page_module,
        "evaluate_model_ab_experiment",
        lambda experiment_id, **kwargs: _replace_ab(runtime_status="可转正式发布", promote_ready=True),
    )
    monkeypatch.setattr(
        page_module,
        "promote_model_ab_experiment",
        lambda experiment_id, **kwargs: _replace_ab(
            runtime_status="已转正式发布",
            promote_ready=True,
            promoted_release_id="release_formal_001",
        ),
    )
    monkeypatch.setattr(
        page_module,
        "approve_model_rollback_approval",
        lambda approval_id, **kwargs: _replace_approval(status="已执行"),
    )
    monkeypatch.setattr(
        page_module,
        "reject_model_rollback_approval",
        lambda approval_id, **kwargs: _replace_approval(status="已驳回"),
    )

    page = page_module.ModelReleaseLinkagePage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.prediction_default_changed.connect(prediction_updates.append)

    page.apply_navigation_context({"model_path": "yolov8/weights/manual_custom.pt", "site_name": "一号站点", "camera_name": "cam_01"})
    model_index = page._model_combo.findData("yolov8/weights/manual_custom.pt")
    page._model_combo.setCurrentIndex(model_index)
    page._approver_edit.setText("运维主管")
    page._note_edit.setText("夜班灰度发布")

    page._on_generate_recommendation()
    assert "推荐模型" in page._detail_text.toPlainText()

    page._on_publish_selected_model()
    assert page._release_table.rowCount() == 1
    assert prediction_updates == ["yolov8/weights/manual_custom.pt"]

    page._ab_table.selectRow(0)
    page._on_evaluate_selected_ab()
    assert page._ab_table.item(0, 5).text() == "可转正式"

    page._on_promote_selected_ab()
    assert prediction_updates[-1] == "yolov8/weights/manual_custom.pt"
    assert page._ab_table.item(0, 5).text() == "已转正式"

    page._on_evaluate_observations()
    assert page._observation_table.rowCount() == 1
    assert "最新效果复盘" in page._detail_text.toPlainText()

    page._approval_table.selectRow(0)
    page._on_approve_selected_rollback()
    assert prediction_updates[-1] == "yolov8/weights/yolov8n.pt"
    assert page._approval_table.item(0, 1).text() == "已执行"

    assert notifications[0] == ("已生成推荐模型：manual_custom.pt", "OK")
    assert notifications[-1] == ("回滚审批状态已更新：已执行", "OK")


def test_model_release_linkage_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "model_release_linkage" in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "model_release_linkage" in manager._lazy_registry
