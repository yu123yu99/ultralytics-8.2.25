from __future__ import annotations

import os
import sys
import time

import psutil
import pytest

from yolov8.utils.common.streaming_subprocess import (
    StreamingSubprocessCancelled,
    StreamingSubprocessSettings,
    run_streaming_subprocess,
)


def _settings() -> StreamingSubprocessSettings:
    return StreamingSubprocessSettings(
        poll_interval_seconds=0.02,
        terminate_timeout_seconds=1.0,
    )


def test_streaming_subprocess_forwards_complete_output(tmp_path):
    lines: list[str] = []

    result = run_streaming_subprocess(
        [
            sys.executable,
            "-c",
            "print('first', flush=True); print('second', flush=True)",
        ],
        cwd=str(tmp_path),
        env=os.environ.copy(),
        settings=_settings(),
        on_line=lines.append,
        cancelled_message="cancelled",
    )

    assert result.returncode == 0
    assert result.output == "first\nsecond"
    assert lines == ["first", "second"]


def test_silent_streaming_subprocess_can_be_cancelled_promptly(tmp_path):
    started_at = time.monotonic()
    child_pid_path = tmp_path / "child.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)']); "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(child.pid)); "
        "time.sleep(30)"
    )

    with pytest.raises(StreamingSubprocessCancelled, match="cancelled"):
        run_streaming_subprocess(
            [sys.executable, "-c", parent_script],
            cwd=str(tmp_path),
            env=os.environ.copy(),
            settings=_settings(),
            stop_check=lambda: (
                child_pid_path.exists()
                and time.monotonic() - started_at >= 0.15
            ),
            cancelled_message="cancelled",
        )

    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    assert time.monotonic() - started_at < 2.0
    assert not psutil.pid_exists(child_pid)
