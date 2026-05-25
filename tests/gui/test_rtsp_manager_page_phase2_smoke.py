from types import SimpleNamespace

from yolov8.gui.widgets import rtsp_manager_page as rtsp_manager_page_module


def test_rtsp_manager_page_phase2_batch_policy_actions(qtbot, monkeypatch):
    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )
    saved = []
    gate_calls = []

    monkeypatch.setattr(
        rtsp_manager_page_module,
        "get_camera_inference_policy",
        lambda camera_id, **kwargs: SimpleNamespace(
            camera_id=camera_id,
            camera_label="A门" if camera_id == "cam_a" else "B门",
            source=f"rtsp://{camera_id}",
            model_path="yolov8/weights/site_best.pt",
            confidence=0.35,
            roi="0,0,1280,720",
            alert_rule="安全帽",
            enabled=True,
        ),
    )
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "run_operation_gate_check",
        lambda action_type, **kwargs: gate_calls.append((action_type, kwargs))
        or SimpleNamespace(
            allowed=True,
            issues=["批量停用前请确认现场替代策略"] if action_type == "camera_batch_disable" else [],
            suggestions=[],
            report_path="runs/gate.md",
        ),
    )
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "save_camera_inference_policy_batch",
        lambda camera_items, enabled, project_root=None: saved.append((camera_items, enabled))
        or [SimpleNamespace(camera_id=item["camera_id"], enabled=enabled) for item in camera_items],
    )

    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(
        page,
        "_selected_channel_contexts",
        lambda: [
            {"channel_id": "cam_a", "label": "A门", "source": "rtsp://cam-a"},
            {"channel_id": "cam_b", "label": "B门", "source": "rtsp://cam-b"},
        ],
    )

    assert page._policy_batch_enable_btn.text() == "批量启用策略"
    assert page._policy_batch_disable_btn.text() == "批量停用策略"

    page._on_batch_enable_camera_policies()
    assert gate_calls[-1][0] == "camera_batch_enable"
    assert saved[-1][1] is True
    assert "2" in page._status.text()

    page._on_batch_disable_camera_policies()
    assert gate_calls[-1][0] == "camera_batch_disable"
    assert saved[-1][1] is False
    assert "批量停用提示" in page._policy_summary_lbl.text()
