from yolov8.utils import yolo_ppyoloe_device as device_module


def test_paddle_cuda_probe_uses_resolved_executable(monkeypatch):
    captured = {}

    def fake_prepare(command):
        captured["original"] = command
        return ["/trusted/python", *command[1:]]

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(device_module, "prepare_subprocess_command", fake_prepare)
    monkeypatch.setattr(device_module.subprocess, "run", fake_run)

    assert device_module.paddle_cuda_available(
        "unresolved-python", timeout_seconds=2.0
    )
    assert captured["original"][0] == "unresolved-python"
    assert captured["command"][0] == "/trusted/python"
    assert "shell" not in captured["kwargs"]


def test_resolve_ppyoloe_device_keeps_explicit_selection(monkeypatch):
    monkeypatch.setattr(
        device_module,
        "paddle_cuda_available",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("probe should not run")),
    )

    assert device_module.resolve_ppyoloe_device(
        "cpu",
        python_executable="python",
        timeout_seconds=1.0,
    ) == "cpu"


def test_resolve_ppyoloe_device_uses_isolated_paddle_probe(monkeypatch):
    calls = {}

    def fake_probe(python_executable, *, timeout_seconds):
        calls["python_executable"] = python_executable
        calls["timeout_seconds"] = timeout_seconds
        return True

    monkeypatch.setattr(device_module, "paddle_cuda_available", fake_probe)

    assert device_module.resolve_ppyoloe_device(
        "auto",
        python_executable="export-python",
        timeout_seconds=2.5,
    ) == "0"
    assert calls == {"python_executable": "export-python", "timeout_seconds": 2.5}
