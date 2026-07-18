from yolov8.gui.widgets import cluster_page as cluster_page_module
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
