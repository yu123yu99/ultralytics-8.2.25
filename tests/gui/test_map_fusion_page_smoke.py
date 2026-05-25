from yolov8.gui.widgets import map_fusion_page as map_fusion_page_module


def test_map_fusion_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        map_fusion_page_module.MapFusionPage,
        "_setup_timer",
        lambda self: None,
    )

    page = map_fusion_page_module.MapFusionPage()
    qtbot.addWidget(page)

    assert page is not None
    assert map_fusion_page_module._MapCanvas.__module__.endswith(
        "map_fusion_page_helpers"
    )
    assert page._build_ui.__module__.endswith("map_fusion_page_sections")
    assert page._place_btn.text() == "在地图上放置摄像头"
    assert page._cam_list_lbl.text() == "尚未配置摄像头"


def test_map_fusion_page_camera_placement_updates_list(qtbot, monkeypatch):
    monkeypatch.setattr(
        map_fusion_page_module.MapFusionPage,
        "_setup_timer",
        lambda self: None,
    )

    notifications = []
    monkeypatch.setattr(
        map_fusion_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = map_fusion_page_module.MapFusionPage()
    qtbot.addWidget(page)
    page._cam_id_spin.setValue(2)
    page._heading_spin.setValue(45)
    page._fov_spin.setValue(80)

    page._on_camera_placed(0.25, 0.75)

    assert "C2: (0.25, 0.75)" in page._cam_list_lbl.text()
    assert page._cam_id_spin.value() == 3
    assert notifications[-1] == ("摄像头 2 已放置在 (0.25, 0.75)", "OK")


def test_map_fusion_page_feed_detections_refreshes_status(qtbot, monkeypatch):
    monkeypatch.setattr(
        map_fusion_page_module.MapFusionPage,
        "_setup_timer",
        lambda self: None,
    )

    page = map_fusion_page_module.MapFusionPage()
    qtbot.addWidget(page)
    page._on_camera_placed(0.50, 0.50)

    page.feed_detections(
        0,
        [{"class_name": "person", "conf": 0.9, "bbox": [0.4, 0.4, 0.6, 0.8]}],
    )
    page._refresh_targets()

    assert "活跃目标: 1" in page._status_lbl.text()
    assert "摄像头: 1" in page._status_lbl.text()
