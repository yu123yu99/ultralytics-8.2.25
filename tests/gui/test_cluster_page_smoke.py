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
