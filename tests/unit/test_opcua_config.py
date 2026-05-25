from yolov8.core.protocols.opcua_client import OPCUAConfig


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_opcua_config_reads_supplied_config():
    cfg = _Config(
        {
            "opcua.endpoint": "opc.tcp://plc.local:4840",
            "opcua.namespace": "urn:test:plc",
            "opcua.timeout_sec": 12.5,
            "opcua.reconnect_sec": 3,
            "opcua.security_mode": "Sign",
            "opcua.username": "operator",
            "opcua.password": "secret",
        }
    )

    result = OPCUAConfig.from_config(cfg)

    assert result.endpoint == "opc.tcp://plc.local:4840"
    assert result.namespace == "urn:test:plc"
    assert result.timeout_sec == 12.5
    assert result.reconnect_sec == 3.0
    assert result.security_mode == "Sign"
    assert result.username == "operator"
    assert result.password == "secret"


def test_opcua_config_env_overrides_config(monkeypatch):
    monkeypatch.setenv("YOLOV8_OPCUA_ENDPOINT", "opc.tcp://env.local:4840")
    monkeypatch.setenv("YOLOV8_OPCUA_TIMEOUT_SEC", "6.5")

    result = OPCUAConfig.from_config(
        _Config(
            {
                "opcua.endpoint": "opc.tcp://plc.local:4840",
                "opcua.timeout_sec": 12.5,
            }
        )
    )

    assert result.endpoint == "opc.tcp://env.local:4840"
    assert result.timeout_sec == 6.5


def test_opcua_config_uses_unified_defaults_when_config_is_omitted(monkeypatch):
    for name in (
        "YOLOV8_OPCUA_ENDPOINT",
        "YOLOV8_OPCUA_NAMESPACE",
        "YOLOV8_OPCUA_TIMEOUT_SEC",
        "YOLOV8_OPCUA_RECONNECT_SEC",
        "YOLOV8_OPCUA_SECURITY_MODE",
        "YOLOV8_OPCUA_USERNAME",
        "YOLOV8_OPCUA_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)

    result = OPCUAConfig.from_config()

    assert result.endpoint == "opc.tcp://127.0.0.1:4840"
    assert result.namespace == "urn:factory:plc"
    assert result.timeout_sec == 10.0
    assert result.reconnect_sec == 30.0
    assert result.security_mode == "None"
    assert result.username is None
    assert result.password is None
