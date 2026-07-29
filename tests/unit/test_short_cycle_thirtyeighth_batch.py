from __future__ import annotations

import asyncio
import os
from pathlib import Path


class BadPathLike(os.PathLike):
    def __fspath__(self):
        raise TypeError("bad path")


class OverflowFloat:
    def __float__(self) -> float:
        raise OverflowError("too large")


class Logger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))

    def info(self, *_args, **_kwargs) -> None:
        return None


def test_deployment_report_write_failure_returns_report_text(tmp_path) -> None:
    from yolov8.utils.deployment_validator import (
        DeploymentValidationResult,
        DeploymentValidator,
        ValidationCheck,
    )

    logger = Logger()
    validator = DeploymentValidator(logger=logger)
    result = DeploymentValidationResult(
        model_path="missing.pt",
        checks=[
            ValidationCheck(
                name="load",
                status="fail",
                message="missing",
                severity="critical",
            )
        ],
        overall_status="not_ready",
        critical_issues=["missing"],
        warnings=[],
        recommendations=["fix"],
    )
    blocked_parent = tmp_path / "blocked"
    blocked_parent.write_text(
        "file blocks directory creation",
        encoding="utf-8",
    )

    report = validator.generate_validation_report(
        result,
        output_path=str(blocked_parent / "report.txt"),
    )

    assert "missing.pt" in report
    assert "missing" in report
    assert any(
        "Validation report write failed" in msg for msg in logger.errors
    )


def test_workflow_template_resolves_bad_dirs_and_skips_bad_steps(tmp_path):
    from yolov8.utils.workflow_template import WorkflowTemplateManager

    assert (
        WorkflowTemplateManager._resolve_templates_dir(BadPathLike())
        == Path("workflow_templates")
    )
    assert WorkflowTemplateManager._resolve_templates_dir("") == Path(
        "workflow_templates"
    )

    logger = Logger()
    manager = WorkflowTemplateManager(str(tmp_path), logger=logger)
    template = manager.create_template(
        "audit",
        "demo",
        [
            "bad",
            {"type": "command"},
            {
                "name": "run",
                "config": "bad",
                "depends_on": {"bad": "shape"},
            },
        ],
    )

    assert [step.name for step in template.steps] == ["run"]
    assert template.steps[0].config == {}
    assert template.steps[0].depends_on == []
    assert logger.warnings


def test_async_vlm_handles_overflow_concurrency_and_bad_directory(tmp_path):
    from yolov8.vlm.async_manager import (
        AsyncVLMManager,
        _coerce_max_concurrent,
    )

    manager = object.__new__(AsyncVLMManager)

    assert _coerce_max_concurrent(OverflowFloat(), default=7) == 7
    assert asyncio.run(
        manager.analyze_directory_async(None, "describe"),
    ) == {}
    assert asyncio.run(
        manager.analyze_directory_async(tmp_path, "describe", pattern=None),
    ) == {}
