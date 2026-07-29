import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.gui.widgets import train_subprocess_entry as entry


def test_callback_epoch_supports_validator_with_trainer_fallback():
    trainer = SimpleNamespace(epoch=4)
    validator = SimpleNamespace(trainer=trainer)

    assert entry._callback_epoch(validator, {"epoch": 0}) == 5


def test_callback_epoch_falls_back_to_progress_epoch():
    validator = SimpleNamespace()

    assert entry._callback_epoch(validator, {"epoch": 3}) == 3


def test_lr_snapshot_supports_validator_with_trainer_fallback():
    trainer = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"lr": 0.00125}]))
    validator = SimpleNamespace(trainer=trainer)

    assert entry._lr_snapshot(validator) == 0.00125


def test_optional_stop_flag_path_does_not_treat_empty_value_as_current_directory(tmp_path):
    assert entry._optional_path(None) is None
    assert entry._optional_path("") is None
    assert entry._optional_path("   ") is None
    assert entry._optional_path(str(tmp_path / "stop.flag")) == tmp_path / "stop.flag"


def test_explicit_model_file_validation_is_local_and_deterministic(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")

    assert entry._require_explicit_model_file(model) == model
    with pytest.raises(FileNotFoundError) as missing:
        entry._require_explicit_model_file(tmp_path / "missing.pt")
    assert missing.value.errno == 2
    assert missing.value.filename == str(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        entry._require_explicit_model_file(tmp_path)


def test_early_model_load_failure_preserves_original_error_protocol(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    payload_path = tmp_path / "payload.json"
    missing_model = tmp_path / "missing.pt"
    payload_path.write_text(
        json.dumps(
            {
                "data_yaml": str(tmp_path / "missing.yaml"),
                "model_pt": str(missing_model),
                "resume": False,
                "aug_params": {},
                "project_root": str(project_root),
                "stop_flag_path": str(tmp_path / "stop.flag"),
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(project_root / "yolov8" / "gui" / "widgets" / "train_subprocess_entry.py"),
            "--payload",
            str(payload_path),
        ],
        cwd=str(project_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )

    assert result.returncode == 1
    assert "__CODEX_ERROR__|[Errno 2] No such file or directory:" in result.stdout
    assert missing_model.name in result.stdout
    assert "FileNotFoundError" in result.stdout
    assert "UnboundLocalError" not in result.stdout
