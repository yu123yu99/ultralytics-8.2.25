from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from yolov8.gui.widgets.deploy_aux_runtime import DeployAuxJobRequest
from yolov8.gui.widgets.deploy_aux_subprocess_protocol import (
    parse_deploy_aux_protocol_line,
)
from yolov8.gui.widgets.deploy_ops_runtime import publish_deploy_ops_result
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.common.streaming_subprocess import (
    StreamingSubprocessSettings,
    run_streaming_subprocess,
)


def test_real_auxiliary_entry_stages_and_publishes_site_backup(tmp_path):
    (tmp_path / "config.yaml").write_text("site: production\n", encoding="utf-8")
    request_dir = tmp_path / "request"
    request_dir.mkdir()
    request = DeployAuxJobRequest(
        "site_backup",
        request_dir,
        tmp_path,
        {"include_weights": False, "note": "subprocess test"},
    )
    payload_path = request_dir / "request.json"
    payload_path.write_text(
        json.dumps(request.to_payload(), ensure_ascii=False),
        encoding="utf-8",
    )
    project_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part
        for part in (str(project_root), env.get("PYTHONPATH", ""))
        if part
    )
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    output_lines = []
    completed = run_streaming_subprocess(
        [
            sys.executable,
            "-u",
            "-m",
            "yolov8.gui.widgets.deploy_aux_subprocess_entry",
            "--payload",
            str(payload_path),
        ],
        cwd=str(request_dir),
        env=env,
        settings=StreamingSubprocessSettings(
            poll_interval_seconds=0.05,
            terminate_timeout_seconds=1,
        ),
        on_line=output_lines.append,
        cancelled_message="site backup subprocess test cancelled",
    )

    assert completed.returncode == 0, completed.output
    messages = [
        message
        for line in output_lines
        if (message := parse_deploy_aux_protocol_line(line)) is not None
    ]
    result = next(message.payload for message in messages if message.kind == "result")
    staged_dir = Path(result["record"]["backup_dir"])
    assert staged_dir.is_relative_to(request_dir)
    assert staged_dir.is_dir()

    published = publish_deploy_ops_result(
        request,
        result,
        FilesystemRetrySettings(1, 0),
    )

    assert Path(published.backup_dir).is_dir()
    assert Path(published.zip_path).is_file()
    assert not staged_dir.exists()
