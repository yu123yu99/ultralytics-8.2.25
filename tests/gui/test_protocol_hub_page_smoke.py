from threading import Thread

from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtWidgets import QLabel, QTabWidget, QWidget

from yolov8.gui.widgets import protocol_hub_page as protocol_hub_page_module
from yolov8.gui.widgets import (
    protocol_hub_page_helpers as protocol_hub_helpers_module,
)
from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)


def test_protocol_hub_page_uses_extracted_helpers_tabs_and_sections(qtbot):
    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)

    tabs = page.findChild(QTabWidget, "PageTab")
    assert tabs is not None
    assert tabs.count() == 2
    assert page._mb_host.text() == str(get_gui_default("protocol_hub.modbus_host"))
    assert page._mb_port.value() == get_gui_int_default("protocol_hub.modbus_port")
    assert page._mb_unit.value() == get_gui_int_default("protocol_hub.modbus_unit_id")
    assert page._mb_timeout.value() == get_gui_float_default("protocol_hub.modbus_timeout_sec")
    assert page._mb_read_cnt.value() == get_gui_int_default("protocol_hub.modbus_read_count")
    assert page._poll_interval.value() == get_gui_int_default("protocol_hub.modbus_poll_interval_ms")
    assert page._mb_write_val.text() == str(get_gui_default("protocol_hub.modbus_write_value"))
    assert page._mq_host.text() == str(get_gui_default("protocol_hub.mqtt_host"))
    assert page._mq_port.value() == get_gui_int_default("protocol_hub.mqtt_port")
    assert page._mq_client_id.text() == str(get_gui_default("protocol_hub.mqtt_client_id"))
    assert page._mq_pub_topic.text() == str(get_gui_default("protocol_hub.mqtt_publish_topic"))
    assert page._mq_sub_topic.text() == str(get_gui_default("protocol_hub.mqtt_subscribe_topic"))
    assert tabs.tabText(0) == "Modbus-TCP"
    assert tabs.tabText(1) == "MQTT 总线"
    assert page._mb_status_lbl.text() == "● 未连接"
    assert page._mq_status_lbl.text() == "● 未连接"

    assert protocol_hub_page_module._ModbusOpThread.__module__.endswith(
        "protocol_hub_page_helpers"
    )
    assert protocol_hub_page_module._MQTTConnectThread.__module__.endswith(
        "protocol_hub_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("protocol_hub_page_sections")
    assert page._make_header.__module__.endswith("protocol_hub_page_sections")
    assert page._make_modbus_tab.__func__.__module__.endswith("protocol_hub_page_tabs")
    assert page._make_mqtt_tab.__func__.__module__.endswith("protocol_hub_page_tabs")


def test_protocol_hub_page_stylesheets_parse_without_qt_warnings(qtbot, qapp):
    messages = []

    def _capture_message(mode, context, message):
        messages.append(message)

    previous_handler = qInstallMessageHandler(_capture_message)
    try:
        page = protocol_hub_page_module.ProtocolHubPage()
        qtbot.addWidget(page)
        page.resize(1280, 860)
        page.show()
        qtbot.wait(50)
        qapp.processEvents()
    finally:
        qInstallMessageHandler(previous_handler)

    parse_warnings = [
        message for message in messages if "Could not parse stylesheet" in message
    ]
    assert parse_warnings == []


def test_protocol_hub_page_modbus_read_uses_selected_function_code(qtbot, monkeypatch):
    captured_ops = []

    class FakeSignal:
        def connect(self, callback):
            self.callback = callback

    class FakeThread:
        def __init__(self, client, op, address, count, write_vals=None, parent=None):
            captured_ops.append(op)
            self.result_ready = FakeSignal()
            self.error_occurred = FakeSignal()

        def start(self):
            self.started = True

    monkeypatch.setattr(protocol_hub_page_module, "_ModbusOpThread", FakeThread)

    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)
    page._modbus = object()

    expected = {
        0: "read_hr",
        1: "read_ir",
        2: "read_coils",
        3: "read_di",
    }
    for index, op in expected.items():
        page._mb_fc_sel.setCurrentIndex(index)
        page._on_modbus_read()
        assert captured_ops[-1] == op


def test_protocol_hub_page_modbus_result_populates_table(qtbot):
    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)

    page._mb_read_addr.setValue(10)
    page._on_modbus_result([1, 2, True], "demo")

    assert page._mb_reg_table.rowCount() == 3
    assert page._mb_reg_table.item(0, 0).text() == "10"
    assert page._mb_reg_table.item(2, 1).text() == "True"
    assert page._mb_reg_table.item(2, 2).text() == "0x0001"


def test_protocol_hub_page_modbus_connect_reports_connect_exception(qtbot, monkeypatch):
    from yolov8.core.protocols import modbus_client as modbus_client_module

    class FailingModbusClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def register_status_callback(self, callback):
            self.callback = callback

        def connect(self):
            raise RuntimeError("modbus offline")

    monkeypatch.setattr(modbus_client_module, "ModbusTCPClient", FailingModbusClient)

    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)

    page._on_modbus_connect()

    assert protocol_hub_helpers_module._ERROR in page._mb_status_lbl.styleSheet()
    assert "modbus offline" in page._mb_log.toPlainText()


def test_protocol_hub_page_mqtt_connect_uses_configured_default_client_id(
    qtbot, monkeypatch
):
    from yolov8.core.protocols import mqtt_client as mqtt_client_module

    captured = {}

    class FakeSignal:
        def connect(self, callback):
            self.callback = callback

    class FakeMQTTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeMQTTClient:
        def __init__(self, config):
            self.config = config

    class FakeMQTTConnectThread:
        def __init__(self, client, parent=None):
            self.connected_ok = FakeSignal()
            self.log_line = FakeSignal()

        def start(self):
            self.started = True

    monkeypatch.setattr(mqtt_client_module, "MQTTConfig", FakeMQTTConfig)
    monkeypatch.setattr(mqtt_client_module, "MQTTClient", FakeMQTTClient)
    monkeypatch.setattr(protocol_hub_page_module, "_MQTTConnectThread", FakeMQTTConnectThread)
    monkeypatch.setattr(
        protocol_hub_page_module,
        "get_gui_default",
        lambda key: "configured-client" if key == "protocol_hub.mqtt_client_id" else "",
        raising=False,
    )

    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)
    page._mq_client_id.setText("")

    page._on_mqtt_connect()

    assert captured["client_id"] == "configured-client"


def test_protocol_hub_mqtt_reconnect_closes_previous_and_passes_tls(
    qtbot,
    monkeypatch,
):
    from yolov8.core.protocols import mqtt_client as mqtt_client_module

    captured = {}

    class OldClient:
        def __init__(self):
            self.disconnected = False

        def disconnect(self):
            self.disconnected = True

    class FakeSignal:
        def connect(self, callback):
            self.callback = callback

    class FakeMQTTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeMQTTClient:
        def __init__(self, config):
            self.config = config

    class FakeMQTTConnectThread:
        def __init__(self, client, parent=None):
            self.connected_ok = FakeSignal()
            self.log_line = FakeSignal()

        def start(self):
            return None

    monkeypatch.setattr(mqtt_client_module, "MQTTConfig", FakeMQTTConfig)
    monkeypatch.setattr(mqtt_client_module, "MQTTClient", FakeMQTTClient)
    monkeypatch.setattr(
        protocol_hub_page_module,
        "_MQTTConnectThread",
        FakeMQTTConnectThread,
    )
    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)
    previous = OldClient()
    page._mqtt = previous
    page._mq_tls.setChecked(True)

    page._on_mqtt_connect()

    assert previous.disconnected is True
    assert captured["use_tls"] is True


def test_protocol_hub_mqtt_connection_fields_wrap_as_label_input_units(
    qtbot,
):
    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)
    page.resize(900, 700)
    page.show()
    qtbot.wait(20)

    fields = page.findChildren(
        QWidget,
        "MQTTConnectionField",
    )

    assert len(fields) == 5
    for field in fields:
        labels = field.findChildren(QLabel)
        assert len(labels) == 1
        assert field.layout().count() == 2


def test_protocol_hub_page_mqtt_publish_reports_publish_exception(qtbot):
    class FailingMQTTClient:
        def publish(self, topic, payload, qos=0):
            raise RuntimeError("publish offline")

    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)
    page._mqtt = FailingMQTTClient()
    page._mq_pub_topic.setText("factory/test")
    page._mq_pub_payload.setPlainText("{}")

    page._on_mqtt_publish()

    assert "publish offline" in page._mq_pub_log.toPlainText()


def test_protocol_hub_mqtt_subscription_updates_ui_only_after_success(qtbot):
    class FakeMQTTClient:
        def __init__(self):
            self.subscribe_ok = False
            self.unsubscribe_ok = False
            self.calls = []

        def subscribe(self, topic):
            self.calls.append(("subscribe", topic))
            return self.subscribe_ok

        def unsubscribe(self, topic):
            self.calls.append(("unsubscribe", topic))
            return self.unsubscribe_ok

    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)
    client = FakeMQTTClient()
    page._mqtt = client
    page._mq_sub_topic.setText("factory/#")

    page._on_mqtt_subscribe()
    assert page._mq_sub_table.rowCount() == 0
    assert "订阅失败" in page._mq_pub_log.toPlainText()

    client.subscribe_ok = True
    page._on_mqtt_subscribe()
    page._on_mqtt_subscribe()
    assert page._mq_sub_table.rowCount() == 1
    assert "已更新订阅" in page._mq_pub_log.toPlainText()

    page._mq_sub_table.selectRow(0)
    page._on_mqtt_unsubscribe()
    assert page._mq_sub_table.rowCount() == 1
    assert "取消订阅失败" in page._mq_pub_log.toPlainText()

    client.unsubscribe_ok = True
    page._on_mqtt_unsubscribe()
    assert page._mq_sub_table.rowCount() == 0
    assert client.calls[-1] == ("unsubscribe", "factory/#")


def test_protocol_hub_mqtt_message_preserves_text_and_inherits_theme(
    qtbot, qapp
):
    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)

    worker = Thread(
        target=page._on_mqtt_message,
        args=("factory/<b>line</b>", {"payload": "<i>value</i>"}),
    )
    worker.start()
    worker.join()
    qapp.processEvents()

    plain_text = page._mq_recv_log.toPlainText()
    rich_text = page._mq_recv_log.toHtml().lower()
    assert "factory/<b>line</b>" in plain_text
    assert '"payload": "<i>value</i>"' in plain_text
    for color in (
        protocol_hub_helpers_module._TEXT_DIM,
        protocol_hub_helpers_module._CYAN,
        protocol_hub_helpers_module._TEXT_PRIMARY,
    ):
        assert color.lower() not in rich_text


def test_protocol_hub_mqtt_error_is_queued_to_log(qtbot, qapp):
    page = protocol_hub_page_module.ProtocolHubPage()
    qtbot.addWidget(page)

    worker = Thread(
        target=page._on_mqtt_error,
        args=("TLS certificate rejected",),
    )
    worker.start()
    worker.join()
    qapp.processEvents()

    assert "TLS certificate rejected" in page._mq_pub_log.toPlainText()


def test_protocol_hub_mqtt_connect_thread_reports_connect_exception(qtbot):
    class FailingClient:
        def connect(self):
            raise RuntimeError("broker offline")

    thread = protocol_hub_page_module._MQTTConnectThread(FailingClient())
    results = []
    logs = []
    thread.connected_ok.connect(results.append)
    thread.log_line.connect(logs.append)

    thread.run()

    assert results == [False]
    assert any("broker offline" in line for line in logs)
