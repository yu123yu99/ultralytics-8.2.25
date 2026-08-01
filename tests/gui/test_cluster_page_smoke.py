from yolov8.gui.widgets import cluster_page as cluster_page_module
from yolov8.gui.widgets import cluster_page_helpers as cluster_helpers_module
from yolov8.gui.widgets import cluster_page_sections as cluster_sections_module


def test_cluster_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(cluster_sections_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = cluster_page_module.ClusterPage()
    qtbot.addWidget(page)

    assert page is not None
    assert cluster_page_module._DiscoveryQThread.__module__.endswith(
        "cluster_page_helpers"
    )
    assert cluster_page_module._SendTaskThread.__module__.endswith(
        "cluster_page_helpers"
    )
    assert cluster_page_module._WorkerThread.__module__.endswith(
        "cluster_page_helpers"
    )
    assert page._build_ui.__module__.endswith("cluster_page_sections")
    assert page._build_nodes_tab.__module__.endswith("cluster_page_sections")
    assert page._build_security_tab.__module__.endswith("cluster_page_sections")


def test_cluster_page_ping_log_preserves_dynamic_text_and_inherits_theme(
    qtbot, monkeypatch
):
    from yolov8.core import cluster_task_engine

    monkeypatch.setattr(
        cluster_sections_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        cluster_task_engine.ClusterMasterClient,
        "ping",
        staticmethod(lambda _ip: "<b>ok</b>"),
    )
    page = cluster_page_module.ClusterPage()
    qtbot.addWidget(page)
    page._target_ip_edit.setText("edge-<i>1</i>")

    page._on_ping()

    plain_text = page._task_log.toPlainText()
    rich_text = page._task_log.toHtml().lower()
    assert "edge-<i>1</i>" in plain_text
    assert "<b>ok</b>" in plain_text
    assert "#10b981" not in rich_text
    assert "#ef4444" not in rich_text


def test_cluster_page_default_task_uses_backend_policy(qtbot, monkeypatch):
    captured = {}

    class FakeSignal:
        def connect(self, callback):
            return callback

    class FakeSendTaskThread:
        def __init__(self, ip, spec, parent=None):
            captured["ip"] = ip
            captured["spec"] = spec
            captured["parent"] = parent
            self.log_line = FakeSignal()
            self.finished_ok = FakeSignal()

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(
        cluster_sections_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        cluster_page_module,
        "_SendTaskThread",
        FakeSendTaskThread,
    )
    monkeypatch.setattr(
        cluster_page_module.ToastNotification,
        "show_message",
        lambda *_args, **_kwargs: None,
    )
    page = cluster_page_module.ClusterPage()
    qtbot.addWidget(page)
    page._target_ip_edit.setText("127.0.0.1")
    page._src_edit.setText("camera:0")

    page._on_send_task()

    assert captured["started"] is True
    assert captured["spec"]["model_path"] is None
    assert captured["spec"]["device"] is None


def test_cluster_backend_transition_log_reports_degradation_and_recovery():
    degraded = {
        "backend": "openvino",
        "acceptance": "failed",
        "degraded": True,
        "recovery": {"state": "scheduled"},
    }
    recovered = {
        "backend": "pytorch",
        "acceptance": "passed",
        "degraded": False,
        "recovery": {"state": "recovered"},
    }

    warning = cluster_helpers_module._backend_transition_log_line(
        degraded,
        None,
    )
    duplicate = cluster_helpers_module._backend_transition_log_line(
        degraded,
        degraded,
    )
    recovery = cluster_helpers_module._backend_transition_log_line(
        recovered,
        degraded,
    )

    assert warning is not None and "openvino" in warning
    assert duplicate is None
    assert recovery is not None and "pytorch" in recovery
