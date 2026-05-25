from pathlib import Path

from yolov8.utils.environment_version_guard import (
    EXPECTED_PYTHON_ENV,
    EXPECTED_ULTRALYTICS_ENV,
    RuntimeVersionStatus,
    STATUS_OK,
    STATUS_WARN,
    collect_runtime_version_status,
)


def _by_name(project_root: Path, **kwargs):
    return {item.name: item for item in collect_runtime_version_status(project_root, **kwargs)}


def test_runtime_version_guard_detects_ultralytics_version_drift(tmp_path):
    project_root = tmp_path / "ultralytics-8.2.25"
    project_root.mkdir()
    (project_root / "config.yaml").write_text("version: 8.2.25\n", encoding="utf-8")

    checks = _by_name(
        project_root,
        environ={},
        installed_ultralytics_version="8.4.19",
        python_executable="D:/Python/python.exe",
    )

    assert checks["ultralytics"].status == STATUS_WARN
    assert "8.2.25" in checks["ultralytics"].detail
    assert "8.4.19" in checks["ultralytics"].detail


def test_runtime_version_guard_prefers_environment_expectation(tmp_path):
    project_root = tmp_path / "ultralytics-8.2.25"
    project_root.mkdir()
    (project_root / "config.yaml").write_text("version: 8.2.25\n", encoding="utf-8")

    checks = _by_name(
        project_root,
        environ={EXPECTED_ULTRALYTICS_ENV: "8.4.19"},
        installed_ultralytics_version="8.4.19",
    )

    assert checks["ultralytics"].status == STATUS_OK
    assert EXPECTED_ULTRALYTICS_ENV in checks["ultralytics"].detail


def test_runtime_version_guard_detects_python_executable_drift(tmp_path):
    project_root = tmp_path / "project"
    project_root.mkdir()
    expected = "D:/Anaconda3/envs/yolov8_paddle_cu118/python.exe"
    current = "D:/OtherEnv/python.exe"

    checks = _by_name(
        project_root,
        environ={EXPECTED_PYTHON_ENV: expected},
        python_executable=current,
        installed_ultralytics_version="8.2.25",
    )

    assert checks["python"].status == STATUS_WARN
    assert expected in checks["python"].detail
    assert str(Path(current)) in checks["python"].detail


def test_project_health_exposes_runtime_version_alignment(tmp_path, monkeypatch):
    from yolov8.gui.widgets import project_health_page_checks as health_checks

    monkeypatch.setattr(
        health_checks,
        "collect_runtime_version_status",
        lambda root: [
            RuntimeVersionStatus(
                name="ultralytics",
                status=STATUS_WARN,
                detail="ultralytics version drift: installed=8.4.19; expected=8.2.25.",
                suggestion="Pin the validated runtime.",
            )
        ],
    )

    result = health_checks._check_runtime_version_alignment(tmp_path)

    assert result.name == "运行时版本"
    assert result.status == STATUS_WARN
    assert "installed=8.4.19" in result.detail
    assert "Pin the validated runtime." in result.suggestion
