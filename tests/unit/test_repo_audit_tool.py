from pathlib import Path

from support.tools.repo_audit import audit_file, iter_files, severity_score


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
