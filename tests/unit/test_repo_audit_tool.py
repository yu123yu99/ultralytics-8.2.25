from pathlib import Path

from support.tools.repo_audit import audit_file, iter_files, main, severity_score


def test_repo_audit_accepts_utf8_bom_python_files(tmp_path: Path) -> None:
    source = tmp_path / "bom_module.py"
    source.write_text("\ufeff#!/usr/bin/env python3\nVALUE = 1\n", encoding="utf-8")

    report = audit_file(tmp_path, source)

    assert report.stats["syntax_ok"] is True
    assert not [finding for finding in report.findings if finding.kind == "SyntaxError"]


def test_repo_audit_skips_packaged_and_runtime_artifacts(tmp_path: Path) -> None:
    app_file = tmp_path / "yolov8" / "app.py"
    package_model_file = tmp_path / "yolov8" / "models" / "model.py"
    packaged_file = tmp_path / "deploy_package" / "YOLO_Vision_Center" / "vendored.py"
    runtime_file = tmp_path / "ecosystem_runtimes" / "yolox" / "vendored.py"
    top_level_model_file = tmp_path / "models" / "artifact.py"
    weight_cache_file = tmp_path / "yolov8" / "weights" / "hub" / "vendored.py"
    app_file.parent.mkdir(parents=True)
    package_model_file.parent.mkdir(parents=True)
    packaged_file.parent.mkdir(parents=True)
    runtime_file.parent.mkdir(parents=True)
    top_level_model_file.parent.mkdir(parents=True)
    weight_cache_file.parent.mkdir(parents=True)
    app_file.write_text("VALUE = 1\n", encoding="utf-8")
    package_model_file.write_text("VALUE = 2\n", encoding="utf-8")
    packaged_file.write_text("raise NotImplementedError\n", encoding="utf-8")
    runtime_file.write_text("raise NotImplementedError\n", encoding="utf-8")
    top_level_model_file.write_text("raise NotImplementedError\n", encoding="utf-8")
    weight_cache_file.write_text("raise NotImplementedError\n", encoding="utf-8")

    audited = {path.relative_to(tmp_path).as_posix() for path in iter_files(tmp_path)}

    assert "yolov8/app.py" in audited
    assert "yolov8/models/model.py" in audited
    assert "deploy_package/YOLO_Vision_Center/vendored.py" not in audited
    assert "ecosystem_runtimes/yolox/vendored.py" not in audited
    assert "models/artifact.py" not in audited
    assert "yolov8/weights/hub/vendored.py" not in audited


def test_repo_audit_skips_all_pytest_temp_directory_variants(tmp_path: Path) -> None:
    source_file = tmp_path / "tests" / "test_real_module.py"
    similarly_named_source = tmp_path / "tests" / "pytest_tmp_helper.py"
    generated_files = [
        tmp_path / "tests" / "pytest_tmp" / "fixture.py",
        tmp_path / "tests" / "pytest_tmp_full_training_phase" / "fixture.py",
        tmp_path / "tests" / ".pytest_tmp_custom" / "fixture.py",
        tmp_path / "tests" / ".pytest_basetemp" / "fixture.py",
        tmp_path / "nested" / "tests" / "pytest_tmp_v2" / "fixture.py",
    ]
    for path in [source_file, similarly_named_source, *generated_files]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("VALUE = 1\n", encoding="utf-8")

    audited = {path.relative_to(tmp_path).as_posix() for path in iter_files(tmp_path)}

    assert "tests/test_real_module.py" in audited
    assert "tests/pytest_tmp_helper.py" in audited
    assert not {
        path.relative_to(tmp_path).as_posix() for path in generated_files
    }.intersection(audited)


def test_repo_audit_scores_bare_except_as_high_risk(tmp_path: Path) -> None:
    source = tmp_path / "bare_except.py"
    source.write_text(
        "try:\n"
        "    risky()\n"
        "except:\n"
        "    pass\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    assert any(finding.kind == "BareExcept" for finding in report.findings)
    assert severity_score(report) >= 20


def test_repo_audit_does_not_flag_abstract_or_protocol_methods(tmp_path: Path) -> None:
    source = tmp_path / "interfaces.py"
    source.write_text(
        "from abc import ABC, abstractmethod\n"
        "from typing import Protocol\n"
        "\n"
        "class Service(ABC):\n"
        "    @abstractmethod\n"
        "    def run(self):\n"
        "        pass\n"
        "    @abstractmethod\n"
        "    def sync(self):\n"
        "        raise NotImplementedError\n"
        "\n"
        "class Store(Protocol):\n"
        "    def get(self, key: str): ...\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    assert not [finding for finding in report.findings if finding.kind == "IncompleteImplementation"]


def test_repo_audit_ignores_local_test_double_stubs_but_not_empty_tests(tmp_path: Path) -> None:
    source = tmp_path / "test_stubs.py"
    source.write_text(
        "def test_uses_local_double():\n"
        "    class FakeWorker:\n"
        "        def stop(self):\n"
        "            pass\n"
        "    assert FakeWorker() is not None\n"
        "\n"
        "def test_accidentally_empty():\n"
        "    pass\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    incomplete = [
        finding.message
        for finding in report.findings
        if finding.kind == "IncompleteImplementation"
    ]
    assert not any("stop" in message for message in incomplete)
    assert any("test_accidentally_empty" in message for message in incomplete)


def test_repo_audit_detects_docstring_only_placeholder_bodies(tmp_path: Path) -> None:
    source = tmp_path / "documented_placeholders.py"
    source.write_text(
        "def pass_stub():\n"
        '    \"\"\"Documented but not implemented.\"\"\"\n'
        "    pass\n"
        "\n"
        "def ellipsis_stub():\n"
        '    \"\"\"Documented but not implemented.\"\"\"\n'
        "    ...\n"
        "\n"
        "def docstring_stub():\n"
        '    \"\"\"A docstring alone is not executable behavior.\"\"\"\n',
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    incomplete = {
        finding.message
        for finding in report.findings
        if finding.kind == "IncompleteImplementation"
    }
    assert incomplete == {
        "Function 'pass_stub' body is only 'pass'",
        "Function 'ellipsis_stub' body is only '...'",
        "Function 'docstring_stub' has no executable body",
    }


def test_repo_audit_detects_setup_followed_by_top_level_pass(tmp_path: Path) -> None:
    source = tmp_path / "trailing_pass.py"
    source.write_text(
        "def start_job(bus):\n"
        '    \"\"\"Publish startup state and then perform the job.\"\"\"\n'
        '    bus.publish("started")\n'
        "    pass\n"
        "\n"
        "def tolerate_cleanup_failure(resource):\n"
        "    try:\n"
        "        resource.close()\n"
        "    except OSError:\n"
        "        pass\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    incomplete = [
        finding
        for finding in report.findings
        if finding.kind == "IncompleteImplementation"
    ]
    assert [(finding.line, finding.message) for finding in incomplete] == [
        (4, "Function 'start_job' ends with a top-level 'pass'")
    ]


def test_repo_audit_preserves_docstring_placeholder_exemptions(tmp_path: Path) -> None:
    source = tmp_path / "documented_contracts.py"
    source.write_text(
        "from abc import ABC, abstractmethod\n"
        "from typing import Protocol\n"
        "\n"
        "class Service(ABC):\n"
        "    @abstractmethod\n"
        "    def run(self):\n"
        '        \"\"\"Implemented by concrete services.\"\"\"\n'
        "        pass\n"
        "\n"
        "class Store(Protocol):\n"
        "    def get(self, key):\n"
        '        \"\"\"Implemented by protocol consumers.\"\"\"\n'
        "        ...\n"
        "\n"
        "def test_uses_documented_double():\n"
        "    class FakeWorker:\n"
        "        def stop(self):\n"
        '            \"\"\"Test-only stub.\"\"\"\n'
        "            pass\n"
        "    assert FakeWorker() is not None\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    assert not [
        finding
        for finding in report.findings
        if finding.kind == "IncompleteImplementation"
    ]


def test_repo_audit_reports_todo_comments_not_string_literals(tmp_path: Path) -> None:
    source = tmp_path / "todo_comments.py"
    source.write_text(
        'PATTERN = "TODO inside a string is audit configuration, not a marker"\n'
        "# TODO: wire production backend\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    todo_findings = [finding for finding in report.findings if finding.kind == "TODO/FIXME"]
    assert len(todo_findings) == 1
    assert todo_findings[0].line == 2


def test_repo_audit_does_not_report_intentional_reraise(tmp_path: Path) -> None:
    source = tmp_path / "reraise.py"
    source.write_text(
        "try:\n"
        "    risky()\n"
        "except RuntimeError:\n"
        "    raise\n",
        encoding="utf-8",
    )

    report = audit_file(tmp_path, source)

    assert not [finding for finding in report.findings if finding.kind == "Reraise"]


def test_repo_audit_does_not_treat_lowercase_xxx_path_as_todo(tmp_path: Path) -> None:
    source = tmp_path / "path_placeholder.py"
    source.write_text('# compatible with "weights/xxx.pt" paths\n', encoding="utf-8")

    report = audit_file(tmp_path, source)

    assert not [finding for finding in report.findings if finding.kind == "TODO/FIXME"]


def test_repo_audit_cli_does_not_write_reports_by_default(tmp_path: Path, capsys) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    exit_code = main(["repo_audit.py", "--root", str(tmp_path), "--format", "text"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "[audit] done. files=1" in output
    assert list(tmp_path.rglob("audit_*.json")) == []
    assert list(tmp_path.rglob("audit_*.md")) == []


def test_repo_audit_cli_writes_json_only_when_explicit(tmp_path: Path, capsys) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    json_path = tmp_path / "reports" / "audit.json"

    exit_code = main(["repo_audit.py", "--root", str(tmp_path), "--json-out", str(json_path)])
    capsys.readouterr()

    assert exit_code == 0
    assert json_path.exists()
    assert list(tmp_path.rglob("audit_*.md")) == []
