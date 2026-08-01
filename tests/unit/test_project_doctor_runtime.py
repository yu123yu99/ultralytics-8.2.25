from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

from packaging.requirements import Requirement
import pytest
import yaml

from dev_tools import check_dependencies as legacy_dependencies
from dev_tools import doctor as legacy_doctor
from yolov8.commands import doctor as doctor_module
from yolov8.utils import version_checker
from yolov8.utils.system import dependency_requirements, runtime_contract


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Config:
    def __init__(self, config_file: Path, defaults_file: Path, values: dict | None = None):
        self._config_file = config_file
        self._defaults_file = defaults_file
        self._values = values or {}

    def get(self, key: str, default=None):
        value = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def test_doctor_recognizes_allowed_experimental_backend(monkeypatch) -> None:
    candidate = SimpleNamespace(
        backend="tensorrt",
        admission="experimental",
        acceptance="passed",
        device="cuda:0",
        artifact=Path("model.engine"),
    )
    policy = SimpleNamespace(
        settings=SimpleNamespace(enabled=True),
        inspect=lambda: (
            SimpleNamespace(
                status="ready_experimental",
                candidate=candidate,
                detail="ready",
            ),
        ),
    )
    monkeypatch.setattr(
        doctor_module.ProductionBackendPolicy,
        "from_config",
        lambda _config: policy,
    )
    checks: list[tuple[str, str, str]] = []

    doctor_module._append_backend_policy_checks(
        lambda *values: checks.append(values),
        object(),
    )

    assert checks[0] == (
        "backend_policy",
        "warn",
        "生产和应急后端不可用，将使用已允许的实验后端",
    )


def test_doctor_accepts_ready_emergency_standby_when_production_is_ready(
    monkeypatch,
) -> None:
    production = SimpleNamespace(
        backend="pytorch",
        admission="production",
        acceptance="passed",
        device="cuda:0",
        artifact=Path("model.pt"),
    )
    emergency = SimpleNamespace(
        backend="openvino",
        admission="emergency",
        acceptance="failed",
        device="cpu",
        artifact=Path("model_openvino"),
    )
    policy = SimpleNamespace(
        settings=SimpleNamespace(enabled=True),
        inspect=lambda: (
            SimpleNamespace(
                status="ready",
                candidate=production,
                detail="ready",
            ),
            SimpleNamespace(
                status="ready_emergency",
                candidate=emergency,
                detail="ready standby",
            ),
        ),
    )
    monkeypatch.setattr(
        doctor_module.ProductionBackendPolicy,
        "from_config",
        lambda _config: policy,
    )
    checks: list[tuple[str, str, str]] = []

    doctor_module._append_backend_policy_checks(
        lambda *values: checks.append(values),
        object(),
    )

    emergency_check = next(
        check for check in checks if check[0] == "backend_policy:1:openvino"
    )
    assert checks[0][0:2] == ("backend_policy", "pass")
    assert emergency_check[1] == "pass"


def test_doctor_maps_backend_degradation_drill_into_checks(monkeypatch) -> None:
    report = SimpleNamespace(
        passed=True,
        production_candidate={"backend": "pytorch", "device": "cuda:0"},
        emergency_candidate={"backend": "openvino", "device": "cpu"},
        events=({}, {}, {}),
        notifications=({}, {}, {}),
        checks=(
            SimpleNamespace(
                name="cooldown_deduplication",
                passed=True,
                detail="冷却窗口内没有重复告警",
            ),
        ),
    )
    monkeypatch.setattr(
        doctor_module,
        "run_backend_degradation_drill",
        lambda _config: report,
    )
    checks: list[tuple[str, str, str]] = []

    doctor_module._append_backend_degradation_drill_checks(
        lambda *values: checks.append(values),
        object(),
    )

    assert checks == [
        (
            "backend_degradation_drill",
            "pass",
            "pytorch/cuda:0 -> openvino/cpu; 内部事件=3; 内存通知=3; "
            "未加载模型、未联网、未发送外部通知",
        ),
        (
            "backend_degradation_drill:cooldown_deduplication",
            "pass",
            "冷却窗口内没有重复告警",
        ),
    ]


def test_doctor_backend_degradation_gate_fails_closed(monkeypatch) -> None:
    def fail_drill(_config):
        raise RuntimeError("invalid drill configuration")

    monkeypatch.setattr(
        doctor_module,
        "run_backend_degradation_drill",
        fail_drill,
    )
    checks: list[tuple[str, str, str]] = []

    doctor_module._append_backend_degradation_drill_checks(
        lambda *values: checks.append(values),
        object(),
    )

    assert checks == [
        (
            "backend_degradation_drill",
            "fail",
            "本地后端降级演练无法完成: invalid drill configuration",
        )
    ]


def test_python_runtime_uses_distribution_contract(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_contract.metadata,
        "metadata",
        lambda _name: {"Requires-Python": ">=3.10,<3.12"},
    )

    assert runtime_contract.inspect_python_runtime((3, 10, 19)).is_satisfied is True
    rejected = runtime_contract.inspect_python_runtime((3, 9, 20))
    assert rejected.is_satisfied is False
    assert "does not satisfy" in rejected.issue


def test_python_runtime_rejects_invalid_contract() -> None:
    status = runtime_contract.inspect_python_runtime((3, 10, 19), requirement="not-a-specifier")

    assert status.is_satisfied is False
    assert "invalid runtime contract" in status.issue


def test_python_runtime_reports_metadata_read_failure(monkeypatch) -> None:
    def fail_metadata(_name: str):
        raise PermissionError("metadata denied")

    monkeypatch.setattr(runtime_contract.metadata, "metadata", fail_metadata)

    status = runtime_contract.inspect_python_runtime((3, 10, 19))

    assert status.is_satisfied is False
    assert "cannot read runtime contract" in status.issue


def test_python_fallback_contract_matches_pyproject() -> None:
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^requires-python\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)

    assert match is not None
    assert match.group(1) == runtime_contract.FALLBACK_PYTHON_REQUIREMENT


def test_runtime_manifest_discovery_is_independent_of_working_directory(tmp_path, monkeypatch) -> None:
    project_root = tmp_path / "project"
    nested = project_root / "tools" / "nested"
    (project_root / "yolov8").mkdir(parents=True)
    nested.mkdir(parents=True)
    (project_root / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (project_root / "requirements.txt").write_text("packaging>=23\n", encoding="utf-8")
    (project_root / "requirements-gui.txt").write_text("PySide6>=6.5\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert runtime_contract.find_project_root(nested) == project_root
    assert runtime_contract.requirement_manifests(project_root) == (
        project_root / "requirements.txt",
        project_root / "requirements-gui.txt",
    )


def test_distribution_requirements_select_gui_extra(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_contract.metadata,
        "requires",
        lambda _name: [
            "numpy>=1.21",
            "PySide6>=6.5; extra == 'gui'",
        ],
    )

    core = runtime_contract.distribution_requirements(include_gui=False)
    gui = runtime_contract.distribution_requirements(include_gui=True)

    assert [requirement.name for requirement in core] == ["numpy"]
    assert [requirement.name for requirement in gui] == ["numpy", "PySide6"]


def test_dependency_inspection_maps_pyjwt_and_suppresses_import_output(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dependency_requirements.metadata, "version", lambda _name: "2.10.1")

    def noisy_import(name: str):
        print("third-party stdout")
        return object()

    monkeypatch.setattr(dependency_requirements.importlib, "import_module", noisy_import)

    status = dependency_requirements.inspect_requirement(Requirement("PyJWT>=2.8,<3"))

    assert status.is_satisfied is True
    assert status.import_name == "jwt"
    assert capsys.readouterr().out == ""


def test_doctor_resolves_relative_paths_against_config_directory(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / "config-home"
    working_dir = tmp_path / "working"
    config_dir.mkdir()
    working_dir.mkdir()
    (working_dir / "weights.pt").write_text("wrong", encoding="utf-8")
    monkeypatch.chdir(working_dir)

    resolved = doctor_module._resolve_path("weights.pt", config_dir)

    assert resolved == (config_dir / "weights.pt").resolve()


@pytest.mark.parametrize("payload", ("broken: [", "- list-root\n"))
def test_doctor_rejects_invalid_or_non_mapping_yaml(tmp_path, payload: str) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(payload, encoding="utf-8")

    with pytest.raises((ValueError, yaml.YAMLError)):
        doctor_module._read_yaml(config_file)


def test_doctor_dependencies_only_returns_failure_and_valid_json(monkeypatch, capsys) -> None:
    dependency_options = {}
    monkeypatch.setattr(
        doctor_module,
        "_append_python_check",
        lambda add: add("python", "pass", "ok"),
    )

    def append_dependencies(add, **options):
        dependency_options.update(options)
        add("dependency:core:demo", "fail", "missing")

    monkeypatch.setattr(
        doctor_module,
        "_append_dependency_checks",
        append_dependencies,
    )
    command = object.__new__(doctor_module.DoctorCommand)

    exit_code = command.execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            strict=False,
            core_only=False,
            dependencies_only=True,
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert payload["config_file"] is None
    assert payload["summary"] == {"passed": 1, "warned": 0, "failed": 1}
    assert dependency_options == {
        "include_gui": True,
        "include_optional_runtimes": True,
        "config_path": "config.yaml",
    }


def test_doctor_core_only_skips_gui_and_optional_runtimes(monkeypatch, capsys) -> None:
    dependency_options = {}
    monkeypatch.setattr(
        doctor_module,
        "_append_python_check",
        lambda add: add("python", "pass", "ok"),
    )

    def append_dependencies(add, **options):
        dependency_options.update(options)
        add("dependency:core:demo", "pass", "ok")

    monkeypatch.setattr(
        doctor_module,
        "_append_dependency_checks",
        append_dependencies,
    )
    command = object.__new__(doctor_module.DoctorCommand)

    exit_code = command.execute(
        argparse.Namespace(
            config="custom.yaml",
            json=True,
            strict=False,
            core_only=True,
            dependencies_only=True,
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["summary"] == {"passed": 2, "warned": 0, "failed": 0}
    assert dependency_options == {
        "include_gui": False,
        "include_optional_runtimes": False,
        "config_path": "custom.yaml",
    }


def test_doctor_optional_runtime_warning_only_fails_in_strict_mode(capsys) -> None:
    checks = [
        {
            "name": "capability:edge:tensorrt",
            "status": "warn",
            "detail": "optional backend unavailable",
        }
    ]

    assert (
        doctor_module._render_result(
            checks,
            as_json=True,
            strict=False,
            config_file=None,
        )
        == 0
    )
    default_payload = json.loads(capsys.readouterr().out)
    assert default_payload["summary"]["warned"] == 1

    assert (
        doctor_module._render_result(
            checks,
            as_json=True,
            strict=True,
            config_file=None,
        )
        == 1
    )
    strict_payload = json.loads(capsys.readouterr().out)
    assert strict_payload["summary"]["warned"] == 1


def test_doctor_marks_malformed_user_config_as_failure(tmp_path, monkeypatch, capsys) -> None:
    config_file = tmp_path / "config.yaml"
    defaults_file = tmp_path / "defaults.yaml"
    model_file = tmp_path / "weights.pt"
    config_file.write_text("broken: [", encoding="utf-8")
    defaults_file.write_text("version: 1\n", encoding="utf-8")
    model_file.write_text("weights", encoding="utf-8")
    cfg = _Config(config_file, defaults_file)

    monkeypatch.setattr(doctor_module, "_append_python_check", lambda add: add("python", "pass", "ok"))
    monkeypatch.setattr(doctor_module, "_append_dependency_checks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(doctor_module, "_append_path_checks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        doctor_module,
        "_append_backend_degradation_drill_checks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-strict doctor must not run the drill")
        ),
    )
    monkeypatch.setattr(doctor_module, "get_config", lambda _path: cfg)
    monkeypatch.setattr(
        doctor_module,
        "get_env_manager",
        lambda: type("Env", (), {"check_gpu": lambda self: {"available": False}})(),
    )
    monkeypatch.setattr(doctor_module, "get_inference_model_path", lambda _cfg: str(model_file))
    command = object.__new__(doctor_module.DoctorCommand)

    exit_code = command.execute(
        argparse.Namespace(
            config=str(config_file),
            json=True,
            strict=False,
            core_only=False,
            dependencies_only=False,
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert any(
        check["name"] == "config_syntax" and check["status"] == "fail"
        for check in payload["checks"]
    )


def test_doctor_strict_runs_backend_degradation_gate(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    config_file = tmp_path / "config.yaml"
    defaults_file = tmp_path / "defaults.yaml"
    model_file = tmp_path / "weights.pt"
    data_file = tmp_path / "data.yaml"
    config_file.write_text("version: 1\n", encoding="utf-8")
    defaults_file.write_text("version: 1\n", encoding="utf-8")
    model_file.write_bytes(b"weights")
    data_file.write_text("path: .\n", encoding="utf-8")
    cfg = _Config(
        config_file,
        defaults_file,
        values={"training": {"data_config": str(data_file)}},
    )
    gate_calls = []

    monkeypatch.setattr(
        doctor_module,
        "_append_python_check",
        lambda add: add("python", "pass", "ok"),
    )
    monkeypatch.setattr(
        doctor_module,
        "_append_dependency_checks",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        doctor_module,
        "_append_artifact_contract_checks",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        doctor_module,
        "_append_backend_policy_checks",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        doctor_module,
        "_append_path_checks",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(doctor_module, "get_config", lambda _path: cfg)
    monkeypatch.setattr(
        doctor_module,
        "get_env_manager",
        lambda: SimpleNamespace(
            check_gpu=lambda: {"available": True, "device_name": "test GPU"}
        ),
    )
    monkeypatch.setattr(
        doctor_module,
        "get_inference_model_path",
        lambda _cfg: str(model_file),
    )

    def append_gate(add_check, config):
        gate_calls.append(config)
        add_check(
            "backend_degradation_drill",
            "fail",
            "simulated gate failure",
        )

    monkeypatch.setattr(
        doctor_module,
        "_append_backend_degradation_drill_checks",
        append_gate,
    )
    command = object.__new__(doctor_module.DoctorCommand)

    exit_code = command.execute(
        argparse.Namespace(
            config=str(config_file),
            json=True,
            strict=True,
            core_only=True,
            dependencies_only=False,
            artifact=[],
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert gate_calls == [cfg]
    assert any(
        check["name"] == "backend_degradation_drill"
        and check["status"] == "fail"
        for check in payload["checks"]
    )


def test_installed_doctor_accepts_package_defaults_without_user_override(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    config_file = tmp_path / "runtime" / "config.yaml"
    defaults_file = tmp_path / "site-packages" / "yolov8" / "config.yaml"
    model_file = tmp_path / "site-packages" / "yolov8" / "weights" / "yolov8n.pt"
    defaults_file.parent.mkdir(parents=True)
    model_file.parent.mkdir(parents=True)
    defaults_file.write_text("prediction: {}\n", encoding="utf-8")
    model_file.write_bytes(b"weights")
    cfg = _Config(config_file, defaults_file)

    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    monkeypatch.setattr(doctor_module, "is_source_checkout", lambda: False)
    monkeypatch.setattr(
        doctor_module,
        "_append_python_check",
        lambda add: add("python", "pass", "ok"),
    )
    monkeypatch.setattr(
        doctor_module,
        "_append_dependency_checks",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(doctor_module, "_append_path_checks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(doctor_module, "get_config", lambda _path: cfg)
    monkeypatch.setattr(
        doctor_module,
        "get_env_manager",
        lambda: type("Env", (), {"check_gpu": lambda self: {"available": False}})(),
    )
    monkeypatch.setattr(
        doctor_module,
        "get_inference_model_path",
        lambda _cfg: str(model_file),
    )
    command = object.__new__(doctor_module.DoctorCommand)

    exit_code = command.execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            strict=False,
            core_only=True,
            dependencies_only=False,
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    config_check = next(
        check for check in payload["checks"] if check["name"] == "config_file"
    )
    assert config_check["status"] == "pass"
    assert "包内默认配置" in config_check["detail"]


def test_version_checker_fails_closed_on_manifest_errors(monkeypatch) -> None:
    monkeypatch.setattr(version_checker, "CORE_DEPENDENCIES", {})
    monkeypatch.setattr(version_checker, "OPTIONAL_DEPENDENCIES", {})
    monkeypatch.setattr(version_checker, "DEPENDENCY_MANIFEST_ERRORS", ["manifest broken"])

    report = version_checker.generate_compatibility_report()

    assert report["manifest_errors"] == ["manifest broken"]
    assert report["summary"]["critical_issues"] >= 1


def test_runtime_configs_use_canonical_inference_source() -> None:
    for relative_path in (
        "config.yaml",
        "config.example.yaml",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
        "assets/config/config.yaml",
        "yolov8/deployment/package/configs/config.yaml",
    ):
        payload = yaml.safe_load((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
        assert payload["inference"]["source"] == "0"
        assert payload["inference"]["rtsp_startup_timeout_sec"] == 25.0
        assert payload["inference"]["rtsp_reconnect_startup_timeout_sec"] == 25.0
        assert payload["inference"]["rtsp_reconnect_probe_enabled"] is True
        assert payload["inference"]["rtsp_reconnect_probe_timeout_sec"] == 0.25
        assert payload["inference"]["rtsp_reconnect_probe_retry_sec"] == 0.5
        assert "default_source" not in payload.get("video", {})


@pytest.mark.parametrize(
    ("module", "expected_prefix"),
    (
        (legacy_doctor, ["doctor"]),
        (legacy_dependencies, ["doctor", "--dependencies-only"]),
    ),
)
def test_legacy_doctor_entrypoints_delegate_arguments(monkeypatch, module, expected_prefix) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(module, "cli_main", lambda args: calls.append(args) or 7)

    assert module.main(["--json", "--strict"]) == 7
    assert calls == [[*expected_prefix, "--json", "--strict"]]
