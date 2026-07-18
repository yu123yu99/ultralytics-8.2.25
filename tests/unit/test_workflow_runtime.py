from __future__ import annotations

from pathlib import Path

import yolov8_auto_workflow as workflow_bridge

from yolov8.core import workflow as workflow_module


def test_training_resolves_active_python_and_preserves_spaced_paths(
    monkeypatch,
    tmp_path: Path,
) -> None:
    entry_script = tmp_path / "entry scripts" / "train model.py"
    entry_script.parent.mkdir()
    entry_script.write_text("raise SystemExit(0)\n", encoding="utf-8")
    active_python = str(tmp_path / "Python Runtime" / "python.exe")
    calls = []

    def fake_run_command(command, shell=True, timeout=None):
        calls.append((command, shell, timeout))
        return True

    monkeypatch.setattr(workflow_module.sys, "executable", active_python)
    monkeypatch.setattr(workflow_bridge, "run_command", fake_run_command)

    workflow = workflow_module.AutoWorkflow(
        {
            "project_name": "workflow-runtime-test",
            "workflow": {
                "auto_train": True,
                "scripts": {
                    "python": "sys.executable",
                    "main": str(entry_script),
                },
            },
        }
    )

    assert workflow.run_training() is True
    assert calls == [
        (
            [active_python, str(entry_script), "--train"],
            False,
            None,
        )
    ]
