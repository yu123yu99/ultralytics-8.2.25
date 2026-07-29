from pathlib import Path
import locale
import subprocess
import sys
from xml.etree import ElementTree

import pytest
import yaml

from yolov8.simulation.acceptance import (
    AcceptanceExecutionSettings,
    CapabilityInspector,
    CancellableAcceptanceExecutor,
    ProbeResult,
    SimulationAcceptanceRunner,
    SimulationProfileError,
    load_simulation_acceptance_profile,
    parse_junit_summary,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = PROJECT_ROOT / "config" / "simulation_acceptance.yaml"


def _write_profile(tmp_path: Path, *, minimum_tests: int = 1, maximum_skipped: int = 0) -> Path:
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "asset.bin").write_bytes(b"fixture")
    profile = {
        "schema_version": 1,
        "profile": "test",
        "project_root": "project",
        "working_directory": ".",
        "pytest": {
            "args": ["-q"],
            "junit_xml": "runs/junit.xml",
            "timeout_seconds": 10,
            "minimum_tests": minimum_tests,
            "maximum_skipped": maximum_skipped,
        },
        "environment": {"QT_QPA_PLATFORM": "offscreen"},
        "suites": [
            {
                "id": "smoke",
                "description": "test suite",
                "minimum_tests": minimum_tests,
                "targets": ["tests/test_smoke.py"],
                "deselect": ["tests/test_smoke.py::test_hardware"],
                "requires": {
                    "modules": ["yaml"],
                    "paths": ["asset.bin"],
                    "capabilities": ["virtual"],
                },
            }
        ],
        "retained_gaps": [
            {
                "id": "hardware",
                "category": "physical_hardware",
                "reason": "fixture",
                "targets": ["tests/test_smoke.py::test_hardware"],
            }
        ],
    }
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return path


def test_canonical_simulation_profile_covers_software_acceptance_and_retains_physical_gaps():
    profile = load_simulation_acceptance_profile(PROFILE_PATH)

    assert profile.name == "no_hardware"
    assert profile.pytest.minimum_tests == 34
    assert profile.pytest.maximum_skipped == 0
    assert len(profile.suites) == 13
    assert sum(suite.minimum_tests for suite in profile.suites) == 34
    assert sum(len(gap.targets) for gap in profile.retained_gaps) == 2
    assert "YOLOV8_RUN_REAL_CAMERA_TESTS" not in profile.environment
    assert profile.environment["YOLO_RUN_TENSORRT_EXPORT_SMOKE"] == "1"
    assert "YOLOV8_REAL_PLUGIN_MICROPHONE_INDEX" not in profile.environment


def test_profile_validation_rejects_duplicate_suite_ids(tmp_path):
    path = _write_profile(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["suites"].append(dict(payload["suites"][0]))
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(SimulationProfileError, match="suite ids must be unique"):
        load_simulation_acceptance_profile(path)


def test_profile_validation_rejects_inconsistent_minimum_test_total(tmp_path):
    path = _write_profile(tmp_path, minimum_tests=2)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["suites"][0]["minimum_tests"] = 1
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(SimulationProfileError, match="minimum test counts"):
        load_simulation_acceptance_profile(path)


def test_preflight_reports_missing_modules_paths_and_capabilities(tmp_path):
    profile = load_simulation_acceptance_profile(_write_profile(tmp_path))
    suite = profile.suites[0]
    inspector = CapabilityInspector(
        profile.project_root,
        module_finder=lambda _name: None,
        probes={"virtual": lambda: ProbeResult(False, "offline")},
    )
    (profile.project_root / "asset.bin").unlink()

    result = inspector.inspect(suite)

    assert not result.available
    assert result.issues == (
        "missing module: yaml",
        "missing path: asset.bin",
        "unavailable capability: virtual (offline)",
    )


def test_runner_builds_shell_free_pytest_command_and_environment(tmp_path, monkeypatch):
    profile = load_simulation_acceptance_profile(_write_profile(tmp_path))
    inspector = CapabilityInspector(
        profile.project_root,
        probes={"virtual": lambda: ProbeResult(True, "ready")},
    )
    runner = SimulationAcceptanceRunner(profile, inspector=inspector)
    monkeypatch.setenv("EXISTING_VALUE", "kept")

    command = runner.build_command()
    environment = runner.build_environment()

    assert command[:3] == (sys.executable, "-m", "pytest")
    assert "tests/test_smoke.py" in command
    assert "--deselect=tests/test_smoke.py::test_hardware" in command
    assert any(item.startswith("--junitxml=") for item in command)
    assert runner.junit_path_for(["smoke"]).name == "junit.smoke.xml"
    assert environment["EXISTING_VALUE"] == "kept"
    assert environment["QT_QPA_PLATFORM"] == "offscreen"
    assert runner.preflight()[0].available


def test_parse_junit_summary_and_acceptance_thresholds(tmp_path, monkeypatch):
    path = _write_profile(tmp_path, minimum_tests=2, maximum_skipped=0)
    profile = load_simulation_acceptance_profile(path)
    inspector = CapabilityInspector(
        profile.project_root,
        probes={"virtual": lambda: ProbeResult(True, "ready")},
    )
    runner = SimulationAcceptanceRunner(profile, inspector=inspector)
    junit_path = runner.junit_path

    def fake_run(*_args, **_kwargs):
        junit_path.parent.mkdir(parents=True, exist_ok=True)
        root = ElementTree.Element("testsuites")
        ElementTree.SubElement(
            root,
            "testsuite",
            tests="2",
            failures="0",
            errors="0",
            skipped="0",
            time="1.25",
        )
        ElementTree.ElementTree(root).write(junit_path, encoding="utf-8", xml_declaration=True)
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr("yolov8.simulation.runner.subprocess.run", fake_run)

    result = runner.run()
    parsed = parse_junit_summary(junit_path)

    assert result.successful
    assert parsed.tests == 2
    assert parsed.skipped == 0
    assert parsed.duration_seconds == pytest.approx(1.25)


def test_selected_suite_uses_its_own_minimum_and_junit_file(tmp_path, monkeypatch):
    path = _write_profile(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    second_suite = dict(payload["suites"][0])
    second_suite["id"] = "second"
    second_suite["targets"] = ["tests/test_second.py"]
    second_suite["deselect"] = []
    payload["suites"].append(second_suite)
    payload["pytest"]["minimum_tests"] = 2
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    profile = load_simulation_acceptance_profile(path)
    inspector = CapabilityInspector(
        profile.project_root,
        probes={"virtual": lambda: ProbeResult(True, "ready")},
    )
    runner = SimulationAcceptanceRunner(profile, inspector=inspector)
    selected_junit = runner.junit_path_for(["smoke"])

    def fake_run(*_args, **_kwargs):
        selected_junit.parent.mkdir(parents=True, exist_ok=True)
        root = ElementTree.Element("testsuite", tests="1", failures="0", errors="0", skipped="0", time="0.1")
        ElementTree.ElementTree(root).write(selected_junit, encoding="utf-8", xml_declaration=True)
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr("yolov8.simulation.runner.subprocess.run", fake_run)

    result = runner.run(["smoke"])

    assert result.successful
    assert result.junit_path == selected_junit
    assert result.junit is not None and result.junit.tests == 1


def test_cancellable_executor_evaluates_junit_and_captures_bounded_output(tmp_path):
    profile = load_simulation_acceptance_profile(_write_profile(tmp_path))
    inspector = CapabilityInspector(
        profile.project_root,
        probes={"virtual": lambda: ProbeResult(True, "ready")},
    )
    runner = SimulationAcceptanceRunner(profile, inspector=inspector)
    captured = {}

    class Process:
        pid = 12345
        returncode = 0

        def communicate(self, timeout=None):
            return "prefix-acceptance-finished", None

    def popen_factory(command, **kwargs):
        captured["command"] = tuple(command)
        captured["kwargs"] = kwargs
        junit_path = runner.junit_path
        root = ElementTree.Element("testsuite", tests="1", failures="0", errors="0", skipped="0", time="0.2")
        ElementTree.ElementTree(root).write(junit_path, encoding="utf-8", xml_declaration=True)
        return Process()

    executor = CancellableAcceptanceExecutor(
        runner,
        AcceptanceExecutionSettings(
            poll_interval_seconds=0.01,
            terminate_timeout_seconds=0.1,
            output_max_chars=8,
        ),
        popen_factory=popen_factory,
    )

    result = executor.run()

    assert result.acceptance.successful is True
    assert result.cancelled is False
    assert result.timed_out is False
    assert result.output == "finished"
    assert captured["command"][:3] == (sys.executable, "-m", "pytest")
    assert captured["kwargs"]["cwd"] == profile.working_directory
    assert captured["kwargs"]["stderr"] == subprocess.STDOUT
    assert captured["kwargs"]["encoding"] == locale.getpreferredencoding(False)


def test_cancellable_executor_terminates_owned_process_tree(tmp_path):
    profile = load_simulation_acceptance_profile(_write_profile(tmp_path))
    inspector = CapabilityInspector(
        profile.project_root,
        probes={"virtual": lambda: ProbeResult(True, "ready")},
    )
    runner = SimulationAcceptanceRunner(profile, inspector=inspector)
    termination_calls = []
    cancel_checks = 0

    class Process:
        pid = 54321
        returncode = -1

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(runner.build_command(), timeout)
            return "partial-output", None

    process = Process()

    def is_cancelled():
        nonlocal cancel_checks
        cancel_checks += 1
        return cancel_checks >= 2

    executor = CancellableAcceptanceExecutor(
        runner,
        AcceptanceExecutionSettings(
            poll_interval_seconds=0.01,
            terminate_timeout_seconds=0.25,
            output_max_chars=100,
        ),
        popen_factory=lambda *_args, **_kwargs: process,
        terminate_tree=lambda target, timeout: termination_calls.append((target, timeout)),
    )

    result = executor.run(is_cancelled=is_cancelled)

    assert result.cancelled is True
    assert result.acceptance.successful is False
    assert result.acceptance.returncode == 130
    assert result.output == "partial-output"
    assert termination_calls == [(process, 0.25)]


def test_cancellable_executor_enforces_profile_timeout(tmp_path):
    profile = load_simulation_acceptance_profile(_write_profile(tmp_path))
    inspector = CapabilityInspector(
        profile.project_root,
        probes={"virtual": lambda: ProbeResult(True, "ready")},
    )
    runner = SimulationAcceptanceRunner(profile, inspector=inspector)
    termination_calls = []
    clock = iter((0.0, profile.pytest.timeout_seconds + 1.0))

    class Process:
        pid = 67890
        returncode = -1

        def communicate(self, timeout=None):
            assert timeout is None
            return "timed-out-output", None

    process = Process()
    executor = CancellableAcceptanceExecutor(
        runner,
        AcceptanceExecutionSettings(
            poll_interval_seconds=0.01,
            terminate_timeout_seconds=0.5,
            output_max_chars=100,
        ),
        popen_factory=lambda *_args, **_kwargs: process,
        terminate_tree=lambda target, timeout: termination_calls.append((target, timeout)),
        monotonic=lambda: next(clock),
    )

    result = executor.run()

    assert result.timed_out is True
    assert result.cancelled is False
    assert result.acceptance.returncode == 124
    assert result.output == "timed-out-output"
    assert termination_calls == [(process, 0.5)]
