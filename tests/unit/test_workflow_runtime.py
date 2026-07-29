from __future__ import annotations

import json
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


def test_optimization_fallback_passes_model_path_as_argument(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from yolov8.core import unified_yolo

    model_root = tmp_path / "model's output"
    model_path = model_root / "weights" / "best.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"weights")
    calls = []

    def fake_run_command(command, shell=False, timeout=None):
        calls.append((command, shell, timeout))
        return True

    monkeypatch.setattr(
        unified_yolo,
        "load_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("export failed")),
    )
    monkeypatch.setattr(workflow_module, "run_command", fake_run_command)

    workflow = workflow_module.AutoWorkflow(
        {
            "project_name": "workflow-runtime-test",
            "model": {"output_dir": str(model_root)},
            "workflow": {
                "auto_optimize": True,
                "timeout": {"optimization": 9},
            },
            "optimization": {"imgsz": [320, 448]},
        }
    )

    assert workflow.run_optimization() is True
    assert len(calls) == 1
    command, shell, timeout = calls[0]
    assert command[3] == str(model_path)
    assert str(model_path) not in command[2]
    assert json.loads(command[4]) == [320, 448]
    assert shell is False
    assert timeout == 9
