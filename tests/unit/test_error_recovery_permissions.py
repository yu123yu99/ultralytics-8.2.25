from pathlib import Path

import pytest

from yolov8.utils import config as config_module
from yolov8.utils.system.error_recovery_wizard import ErrorRecoveryWizard


class _FakeConfig:
    def __init__(self, directories, mode):
        self._values = {
            "error_recovery.permission_directories": directories,
            "error_recovery.directory_mode": mode,
        }

    def get(self, key, default=None):
        return self._values.get(key, default)


def _wizard(monkeypatch, directories, mode):
    config = _FakeConfig(directories, mode)
    monkeypatch.setattr(config_module, "ConfigManager", lambda: config)
    return ErrorRecoveryWizard("permission", "permission denied")


def test_auto_fix_permissions_changes_only_configured_directories(
    tmp_path, monkeypatch
):
    (tmp_path / "runs").mkdir()
    (tmp_path / "logs").write_text("ordinary file", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    chmod_calls = []
    monkeypatch.setattr(
        Path,
        "chmod",
        lambda path, mode: chmod_calls.append((path, mode)),
    )

    success, _ = _wizard(
        monkeypatch, ["runs", "logs", "missing"], 0o755
    )._auto_fix_permissions()

    assert success is True
    assert chmod_calls == [(Path("runs"), 0o755)]


@pytest.mark.parametrize("mode", [0, 0o777, 0o1000])
def test_auto_fix_permissions_rejects_unsafe_modes(tmp_path, monkeypatch, mode):
    (tmp_path / "runs").mkdir()
    monkeypatch.chdir(tmp_path)
    chmod_calls = []
    monkeypatch.setattr(Path, "chmod", lambda *args: chmod_calls.append(args))

    success, message = _wizard(monkeypatch, ["runs"], mode)._auto_fix_permissions()

    assert success is False
    assert "权限模式不安全" in message
    assert chmod_calls == []


def test_auto_fix_permissions_reports_when_no_directory_was_changed(
    tmp_path, monkeypatch
):
    (tmp_path / "logs").write_text("ordinary file", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    success, message = _wizard(
        monkeypatch, ["logs", "missing"], 0o755
    )._auto_fix_permissions()

    assert success is False
    assert "未找到可修复的普通目录" in message
