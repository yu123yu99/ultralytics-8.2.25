import sys

import pytest

import yolov8.gui.utils.open_path as open_path_module


def test_build_open_path_command_selects_windows_file(tmp_path, monkeypatch):
    exported_file = tmp_path / "runs" / "best.pt"
    exported_file.parent.mkdir()
    exported_file.write_text("weights", encoding="utf-8")
    monkeypatch.setattr(open_path_module.sys, "platform", "win32")

    command = open_path_module.build_open_path_command(exported_file, select=True)

    assert command == ["explorer", f"/select,{exported_file}"]


def test_build_open_path_command_opens_parent_on_linux_file(tmp_path, monkeypatch):
    exported_file = tmp_path / "runs" / "best.pt"
    exported_file.parent.mkdir()
    exported_file.write_text("weights", encoding="utf-8")
    monkeypatch.setattr(open_path_module.sys, "platform", "linux")

    command = open_path_module.build_open_path_command(exported_file)

    assert command == ["xdg-open", str(exported_file.parent)]


def test_open_path_passes_argument_list_to_popen(tmp_path, monkeypatch):
    target_dir = tmp_path / "clips"
    target_dir.mkdir()
    monkeypatch.setattr(open_path_module.sys, "platform", sys.platform)
    dummy_process = object()
    captured: dict[str, list[str]] = {}

    def fake_popen(command):
        captured["command"] = command
        return dummy_process

    monkeypatch.setattr(
        open_path_module,
        "resolve_executable",
        lambda command, **_kwargs: str(tmp_path / f"trusted-{command}"),
    )
    monkeypatch.setattr(open_path_module.subprocess, "Popen", fake_popen)

    process = open_path_module.open_path(target_dir)

    assert process is dummy_process
    assert isinstance(captured["command"], list)
    assert captured["command"][0].startswith(str(tmp_path))


def test_open_path_does_not_launch_when_executable_cannot_be_resolved(
    tmp_path, monkeypatch
):
    target_dir = tmp_path / "clips"
    target_dir.mkdir()

    def _missing(*_args, **_kwargs):
        raise FileNotFoundError("missing file manager")

    monkeypatch.setattr(open_path_module, "resolve_executable", _missing)
    popen = monkeypatch.setattr(
        open_path_module.subprocess,
        "Popen",
        lambda _command: pytest.fail("Popen must not be called"),
    )

    with pytest.raises(FileNotFoundError, match="missing file manager"):
        open_path_module.open_path(target_dir)

    assert popen is None
