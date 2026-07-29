from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

import psutil

from yolov8.deployment.package_verification import run_package_verification


def _config(timeout: float):
    values = {
        "deployment.verify_process_timeout_sec": timeout,
        "deployment.verify_runner_timeout_sec": timeout,
        "deployment.verify_terminate_timeout_sec": 0.5,
    }
    return SimpleNamespace(get=lambda key, default=None: values.get(key, default))


def _verifier(tmp_path: Path, source: str) -> Path:
    package = tmp_path / "package"
    scripts = package / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "verify_deployment.py").write_text(source, encoding="utf-8")
    return package


def test_package_verification_reports_success_and_checks(tmp_path) -> None:
    package = _verifier(
        tmp_path,
        "print('[OK] Config file parsed')\nprint('[OK] Runtime found')\n",
    )

    result = run_package_verification(str(package), _config(5))

    assert result["status"] == "success"
    assert result["exit_code"] == 0
    assert [item["level"] for item in result["checks"]] == ["ok", "ok"]


def test_package_verification_reports_failure(tmp_path) -> None:
    package = _verifier(
        tmp_path,
        "import sys\nprint('[ERROR] runtime missing')\n"
        "print('Install with: pip install runtime')\nraise SystemExit(7)\n",
    )

    result = run_package_verification(str(package), _config(5))

    assert result["status"] == "failed"
    assert result["exit_code"] == 7
    assert result["summary"] == "[ERROR] runtime missing"
    assert any(item["level"] == "fix" for item in result["checks"])


def test_package_verification_timeout_terminates_descendant_process(tmp_path) -> None:
    child_pid_file = tmp_path / "child.pid"
    package = _verifier(
        tmp_path,
        "from pathlib import Path\n"
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        f"Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "print('verification started', flush=True)\n"
        "time.sleep(30)\n",
    )
    child_pid: int | None = None

    try:
        result = run_package_verification(str(package), _config(0.3))
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 3
        while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)

        assert result["status"] == "timeout"
        assert "timed out" in result["summary"]
        assert not psutil.pid_exists(child_pid)
    finally:
        if child_pid is not None and psutil.pid_exists(child_pid):
            process = psutil.Process(child_pid)
            process.kill()
            process.wait(timeout=2)
