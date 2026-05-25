from yolov8.gui.widgets import radar_3d_page as radar_3d_page_module


def test_radar_3d_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        radar_3d_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )
    page = radar_3d_page_module.Radar3DPage()
    qtbot.addWidget(page)

    assert page is not None
    assert radar_3d_page_module._Depth3DThread.__module__.endswith(
        "radar_3d_page_helpers"
    )
    assert radar_3d_page_module._SimThread.__module__.endswith(
        "radar_3d_page_helpers"
    )
    assert radar_3d_page_module._VideoPlaybackThread.__module__.endswith(
        "radar_3d_page_helpers"
    )
    assert radar_3d_page_module._ImageCanvas.__module__.endswith(
        "radar_3d_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("radar_3d_page_sections")
    assert page._make_header.__module__.endswith("radar_3d_page_sections")
    assert page._make_param_panel.__module__.endswith("radar_3d_page_sections")
    assert page._depth_canvas is not None
    assert page._radar_canvas is not None


def test_radar_3d_page_toggle_back_to_sim_stops_sources_first(qtbot, monkeypatch):
    monkeypatch.setattr(
        radar_3d_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )
    page = radar_3d_page_module.Radar3DPage()
    qtbot.addWidget(page)

    calls = []

    def _fake_stop():
        calls.append("stop")

    def _fake_start():
        calls.append("start")

    page._sim_mode = False
    page._stop_sources = _fake_stop
    page._start_sim = _fake_start

    page._on_toggle_mode()

    assert page._sim_mode is True
    assert calls == ["stop", "start"]
