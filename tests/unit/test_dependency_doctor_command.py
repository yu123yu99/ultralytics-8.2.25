import sys

from yolov8.utils.common.dependency_doctor import DependencyDoctor


def test_dependency_doctor_builds_module_command_without_shell():
    command = DependencyDoctor._build_python_module_command("pip install openvino>=2024.0.0")

    assert command[:3] == [sys.executable, "-m", "pip"]
    assert command[3:] == ["install", "openvino>=2024.0.0"]
