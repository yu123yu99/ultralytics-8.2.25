import sys
from importlib import metadata
from types import SimpleNamespace

from yolov8.utils.common import dependency_doctor as dependency_doctor_module
from yolov8.utils.common.dependency_doctor import DependencyDoctor


def test_dependency_doctor_builds_module_command_without_shell():
    command = DependencyDoctor._build_python_module_command("pip install openvino>=2024.0.0")

    assert command[:3] == [sys.executable, "-m", "pip"]
    assert command[3:] == ["install", "openvino>=2024.0.0"]


def test_dependency_doctor_reports_compatible_http_stack(monkeypatch):
    versions = {
        "requests": "2.32.5",
        "urllib3": "2.6.2",
        "charset-normalizer": "3.4.4",
        "chardet": "5.2.0",
    }
    monkeypatch.setattr(dependency_doctor_module.metadata, "version", versions.__getitem__)
    doctor = DependencyDoctor()

    results = doctor.check_http_dependencies()

    assert all(item["compatible"] for item in results.values())
    assert doctor.needs_repair is False
    assert doctor.report[-1].startswith("HTTP Dependency Stack: [OK]")


def test_dependency_doctor_flags_incompatible_chardet_and_suggests_repair(monkeypatch):
    versions = {
        "requests": "2.32.5",
        "urllib3": "2.6.2",
        "charset-normalizer": "3.4.4",
        "chardet": "7.4.3",
    }
    monkeypatch.setattr(dependency_doctor_module.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(dependency_doctor_module.importlib.util, "find_spec", lambda _name: object())
    doctor = DependencyDoctor()

    results = doctor.check_http_dependencies()
    commands = doctor.get_repair_commands()

    assert results["chardet"]["compatible"] is False
    assert doctor.needs_repair is True
    assert "chardet=7.4.3" in doctor.report[-1]
    assert "pip install chardet>=3.0.2,<6.0.0" in commands


def test_dependency_doctor_accepts_missing_optional_chardet(monkeypatch):
    versions = {
        "requests": "2.32.5",
        "urllib3": "2.6.2",
        "charset-normalizer": "3.4.4",
    }

    def _version(name):
        if name == "chardet":
            raise metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(dependency_doctor_module.metadata, "version", _version)
    doctor = DependencyDoctor()

    results = doctor.check_http_dependencies()

    assert results["chardet"] == {
        "installed": "未安装",
        "required": ">=3.0.2,<6.0.0",
        "compatible": True,
    }
    assert doctor.needs_repair is False


def test_dependency_doctor_booster_runtime_uses_real_api_probes(monkeypatch):
    class _Logger:
        ERROR = 1

        def __init__(self, level):
            self.level = level

    fake_tensorrt = SimpleNamespace(Logger=_Logger, Builder=lambda _logger: object())
    fake_openvino = SimpleNamespace(Core=lambda: object())
    monkeypatch.setitem(sys.modules, "tensorrt", fake_tensorrt)
    monkeypatch.setitem(sys.modules, "openvino", fake_openvino)
    doctor = DependencyDoctor()

    results = doctor.check_booster_runtime()

    assert results == {"tensorrt": True, "openvino": True}


def test_dependency_doctor_booster_runtime_reports_api_failures(monkeypatch):
    class _Logger:
        ERROR = 1

        def __init__(self, level):
            self.level = level

    def _raise_runtime_error(*_args, **_kwargs):
        raise RuntimeError("runtime unavailable")

    fake_tensorrt = SimpleNamespace(Logger=_Logger, Builder=_raise_runtime_error)
    fake_openvino = SimpleNamespace(Core=_raise_runtime_error)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_tensorrt)
    monkeypatch.setitem(sys.modules, "openvino", fake_openvino)
    doctor = DependencyDoctor()

    results = doctor.check_booster_runtime()

    assert results == {"tensorrt": False, "openvino": False}


def test_dependency_doctor_auto_fix_executes_all_generated_pip_commands(monkeypatch):
    doctor = DependencyDoctor()
    commands = [
        "pip install chardet>=3.0.2,<6.0.0",
        "pip install openvino>=2024.0.0",
    ]
    calls = []
    monkeypatch.setattr(doctor, "get_repair_commands", lambda: commands)
    monkeypatch.setattr(
        dependency_doctor_module.subprocess,
        "check_call",
        lambda command, stdout=None: calls.append((command, stdout)),
    )

    success, message = doctor.auto_fix_pipeline(silent=True)

    assert success is True
    assert message == "已自动修复 2/2 个环境组件"
    assert [call[0] for call in calls] == [
        [sys.executable, "-m", "pip", "install", "chardet>=3.0.2,<6.0.0"],
        [sys.executable, "-m", "pip", "install", "openvino>=2024.0.0"],
    ]
    assert all(call[1] is dependency_doctor_module.subprocess.DEVNULL for call in calls)
