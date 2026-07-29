from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_isolated(script: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["YOLOV8_SKIP_TORCH_PRIME"] = "1"
    process = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def test_cli_import_does_not_load_command_or_optional_runtime_stacks():
    payload = _run_isolated(
        """
import json
import sys
import yolov8.cli as cli

print(json.dumps({
    "commands": sorted(cli.COMMANDS),
    "loaded": {
        name: name in sys.modules
        for name in (
            "paddleocr",
            "paddlex",
            "transformers",
            "yolov8.commands.deploy",
            "yolov8.commands.train",
            "yolov8.commands.video",
            "yolov8.utils.ops_feature_hub",
        )
    },
}))
"""
    )

    assert "video" in payload["commands"]
    assert not any(payload["loaded"].values())


def test_command_registry_loads_only_requested_command():
    payload = _run_isolated(
        """
import json
import sys
from yolov8.cli import COMMANDS

command_class = COMMANDS["webcam"]
print(json.dumps({
    "class_name": command_class.__name__,
    "webcam_loaded": "yolov8.commands.webcam" in sys.modules,
    "deploy_loaded": "yolov8.commands.deploy" in sys.modules,
    "train_loaded": "yolov8.commands.train" in sys.modules,
    "optional_loaded": any(
        name in sys.modules for name in ("paddleocr", "paddlex", "transformers")
    ),
}))
"""
    )

    assert payload == {
        "class_name": "WebcamCommand",
        "webcam_loaded": True,
        "deploy_loaded": False,
        "train_loaded": False,
        "optional_loaded": False,
    }


def test_utils_public_symbols_remain_lazy_and_compatible():
    payload = _run_isolated(
        """
import json
import sys
import yolov8.utils as utils

before = {
    "logger": "yolov8.utils.common.logger" in sys.modules,
    "feature_hub": "yolov8.utils.ops_feature_hub" in sys.modules,
}
logger_callable = callable(utils.get_logger)
after = {
    "logger": "yolov8.utils.common.logger" in sys.modules,
    "feature_hub": "yolov8.utils.ops_feature_hub" in sys.modules,
}
print(json.dumps({
    "before": before,
    "after": after,
    "logger_callable": logger_callable,
}))
"""
    )

    assert payload["before"] == {"logger": False, "feature_hub": False}
    assert payload["after"] == {"logger": True, "feature_hub": False}
    assert payload["logger_callable"] is True
