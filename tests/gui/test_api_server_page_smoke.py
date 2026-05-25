import urllib.error

from yolov8.gui.widgets import api_server_page as api_server_page_module
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default


def test_api_server_page_uses_extracted_helpers_and_sections(qtbot):
    page = api_server_page_module.ApiServerPage()
    qtbot.addWidget(page)

    assert page is not None
    assert api_server_page_module._UvicornThread.__module__.endswith(
        "api_server_page_helpers"
    )
    assert api_server_page_module._GrpcThread.__module__.endswith(
        "api_server_page_helpers"
    )
    assert page._build_ui.__module__.endswith("api_server_page_sections")
    assert page._build_config_panel.__module__.endswith(
        "api_server_page_sections"
    )
    assert page._build_log_panel.__module__.endswith(
        "api_server_page_sections"
    )
    assert page._btn_start.text() == "启动服务"
    assert page._host_lbl.text() == str(get_gui_default("api_server.host"))
    assert page._health_timer.interval() == get_gui_int_default(
        "api_server.health_check_interval_ms"
    )
    assert page._port_spin.value() == int(
        page._config.get("api.port", get_gui_int_default("api_server.port"))
    )


def test_api_server_page_started_and_stopped_update_status(qtbot, monkeypatch):
    page = api_server_page_module.ApiServerPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        api_server_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_started(8123)
    assert page._status_lbl.text() == "运行中"
    assert "8123" in page._url_lbl.text()
    assert page._health_timer.isActive() is True
    assert notifications[-1][1] == "OK"

    page._on_stopped()
    assert page._status_lbl.text() == "已停止"
    assert page._btn_start.isEnabled() is True
    assert page._btn_stop.isEnabled() is False
    assert page._health_timer.isActive() is False
    assert notifications[-1][1] == "INFO"


def test_api_server_page_health_check_updates_label(qtbot, monkeypatch):
    page = api_server_page_module.ApiServerPage()
    qtbot.addWidget(page)
    page._port_spin.setValue(8123)

    class _Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: _Response(),
    )
    page._check_health()
    assert page._health_lbl.text() == "健康检查通过: /health 可用"

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(urllib.error.URLError("boom")),
    )
    page._check_health()
    assert page._health_lbl.text() == "健康检查超时。"
