import urllib.error
from types import SimpleNamespace

from yolov8.gui.widgets import api_server_page as api_server_page_module
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
from yolov8.utils.system.runtime_defaults import resolve_api_port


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
    assert page._build_config_panel.__module__.endswith("api_server_page_sections")
    assert page._build_log_panel.__module__.endswith("api_server_page_sections")
    assert page._btn_start.text() == "启动服务"
    assert page._host_lbl.text() == str(get_gui_default("api_server.host"))
    assert page._health_timer.interval() == get_gui_int_default(
        "api_server.health_check_interval_ms"
    )
    assert page._port_spin.value() == resolve_api_port(page._config)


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


def test_api_server_page_exposes_ephemeral_key_without_logging_secret(
    qtbot,
    monkeypatch,
):
    page = api_server_page_module.ApiServerPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        api_server_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    api_key = "ephemeral-bootstrap-secret-0123456789"

    page._on_bootstrap_key(api_key)

    assert page._bootstrap_key_panel.isHidden() is False
    assert page._bootstrap_key_edit.text() == api_key
    assert page._bootstrap_key_edit.echoMode().name == "Password"
    assert api_key not in page._log_edit.toPlainText()
    page._bootstrap_key_visibility_btn.click()
    assert page._bootstrap_key_edit.echoMode().name == "Normal"
    page._copy_bootstrap_key()
    assert notifications[-1] == ("临时 API 密钥已复制。", "OK")

    page._on_stopped()
    assert page._bootstrap_key_edit.text() == ""
    assert page._bootstrap_key_panel.isHidden() is True


def test_api_server_page_start_failure_recovers_controls_and_reports_error(
    qtbot, monkeypatch
):
    page = api_server_page_module.ApiServerPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        api_server_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._btn_start.setEnabled(False)
    page._btn_stop.setEnabled(True)
    page._port_spin.setEnabled(False)
    page._grpc_chk.setEnabled(False)
    page._health_timer.start()
    page._on_bootstrap_key("ephemeral-bootstrap-secret-0123456789")

    page._on_start_error("address already in use")
    page._on_stopped()

    assert page._status_lbl.text() == "启动失败"
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._health_lbl.objectName() == "StatusErrorLabel"
    assert "address already in use" in page._health_lbl.text()
    assert "address already in use" in page._log_edit.toPlainText()
    assert page._btn_start.isEnabled() is True
    assert page._btn_stop.isEnabled() is False
    assert page._port_spin.isEnabled() is True
    assert page._grpc_chk.isEnabled() is True
    assert page._health_timer.isActive() is False
    assert page._bootstrap_key_edit.text() == ""
    assert page._bootstrap_key_panel.isHidden() is True
    assert notifications[-1][1] == "ERROR"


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


def test_uvicorn_thread_creates_api_app_when_module_global_is_uninitialized(
    monkeypatch,
):
    import uvicorn
    from yolov8.api import server as api_server_module

    captured = {}
    runtime = SimpleNamespace(
        consume_bootstrap_api_key=lambda: "ephemeral-bootstrap-secret-0123456789"
    )
    created_app = SimpleNamespace(
        name="created-api-app",
        state=SimpleNamespace(runtime=runtime),
    )

    class _FakeConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class _FakeServer:
        def __init__(self, config):
            captured["server_config"] = config
            self.should_exit = False

        def run(self):
            captured["server_ran"] = True

    monkeypatch.setattr(api_server_module, "app", None)
    monkeypatch.setattr(api_server_module, "create_app", lambda: created_app)
    monkeypatch.setattr(uvicorn, "Config", _FakeConfig)
    monkeypatch.setattr(uvicorn, "Server", _FakeServer)

    thread = api_server_page_module._UvicornThread("127.0.0.1", 8123)
    bootstrap_keys = []
    thread.bootstrap_key_ready.connect(bootstrap_keys.append)
    thread.run()

    assert captured["config"]["app"] is created_app
    assert captured["server_ran"] is True
    assert bootstrap_keys == ["ephemeral-bootstrap-secret-0123456789"]


def test_uvicorn_thread_emits_start_error_when_api_app_unavailable(monkeypatch):
    from yolov8.api import server as api_server_module

    monkeypatch.setattr(api_server_module, "app", None)
    monkeypatch.setattr(api_server_module, "create_app", lambda: None)

    thread = api_server_page_module._UvicornThread("127.0.0.1", 8123)
    errors = []
    logs = []
    stopped = []
    thread.error_occurred.connect(errors.append)
    thread.log_line.connect(logs.append)
    thread.stopped.connect(lambda: stopped.append(True))

    thread.run()

    assert errors == ["API application is not available"]
    assert "[错误] API application is not available" in logs
    assert stopped == [True]
