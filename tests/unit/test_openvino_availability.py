from types import SimpleNamespace

from yolov8.utils import openvino_availability as openvino_module


def test_openvino_status_reports_missing_runtime(monkeypatch):
    monkeypatch.setattr(openvino_module, "find_spec", lambda name: None)

    status = openvino_module.get_openvino_status()

    assert status.available is False
    assert status.version == ""
    assert "OpenVINO" in status.reason
    assert openvino_module.is_openvino_available() is False
    assert openvino_module.build_openvino_unavailable_hint() == status.reason


def test_openvino_status_reports_available_runtime(monkeypatch):
    monkeypatch.setattr(openvino_module, "find_spec", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(openvino_module, "package_version", lambda name: "2024.3.0")

    status = openvino_module.get_openvino_status()

    assert status.available is True
    assert status.version == "2024.3.0"
    assert status.reason == ""
    assert openvino_module.is_openvino_available() is True
