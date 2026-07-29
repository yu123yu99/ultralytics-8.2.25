import pytest

from yolov8.utils.common import process_utils


def test_resolve_executable_accepts_existing_absolute_path(tmp_path):
    executable = tmp_path / "tool.exe"
    executable.write_bytes(b"")

    assert process_utils.resolve_executable(str(executable)) == str(executable.resolve())


def test_resolve_executable_resolves_path_lookup(monkeypatch, tmp_path):
    executable = tmp_path / "tool"
    executable.write_bytes(b"")
    monkeypatch.setattr(process_utils.shutil, "which", lambda _name: str(executable))

    assert process_utils.resolve_executable("tool") == str(executable.resolve())


def test_windows_system_resolution_ignores_untrusted_path(monkeypatch, tmp_path):
    trusted = tmp_path / "System32" / "tool.exe"
    trusted.parent.mkdir()
    trusted.write_bytes(b"")
    malicious = tmp_path / "path" / "tool.exe"
    malicious.parent.mkdir()
    malicious.write_bytes(b"")
    monkeypatch.setattr(process_utils.sys, "platform", "win32")
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    monkeypatch.setattr(process_utils.shutil, "which", lambda _name: str(malicious))

    resolved = process_utils.resolve_executable(
        "tool", windows_system_subdir="System32"
    )

    assert resolved == str(trusted.resolve())


def test_windows_system_resolution_fails_closed(monkeypatch, tmp_path):
    malicious = tmp_path / "path" / "tool.exe"
    malicious.parent.mkdir()
    malicious.write_bytes(b"")
    monkeypatch.setattr(process_utils.sys, "platform", "win32")
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    monkeypatch.setattr(process_utils.shutil, "which", lambda _name: str(malicious))

    with pytest.raises(FileNotFoundError, match="Windows system executable"):
        process_utils.resolve_executable("tool", windows_system_subdir="System32")


def test_resolve_executable_rejects_missing_command(monkeypatch):
    monkeypatch.setattr(process_utils.shutil, "which", lambda _name: None)

    with pytest.raises(FileNotFoundError, match="not found on PATH"):
        process_utils.resolve_executable("missing-tool")


def test_prepare_subprocess_command_preserves_quoted_arguments(monkeypatch, tmp_path):
    executable = tmp_path / "runtime with spaces" / "python.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"")
    monkeypatch.setattr(process_utils.sys, "platform", "win32")

    command = process_utils.prepare_subprocess_command(
        f'"{executable}" "{tmp_path / "script with spaces.py"}" --flag'
    )

    assert command == [
        str(executable.resolve()),
        str(tmp_path / "script with spaces.py"),
        "--flag",
    ]


def test_prepare_subprocess_command_rejects_null_bytes(tmp_path):
    executable = tmp_path / "tool.exe"
    executable.write_bytes(b"")

    with pytest.raises(ValueError, match="null bytes"):
        process_utils.prepare_subprocess_command([str(executable), "bad\0argument"])
