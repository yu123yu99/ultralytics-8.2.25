from __future__ import annotations

import datetime
import json
from pathlib import Path
from types import SimpleNamespace


class TestLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.infos.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def test_workflow_reporter_skips_bad_events_and_normalizes_payload(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.utils import workflow_reporter as module

    logger = TestLogger()
    monkeypatch.setattr(module, "logger", logger)
    today = datetime.date.today().isoformat()
    tmp_path.mkdir(parents=True, exist_ok=True)
    audit_log = tmp_path / "audit.jsonl"
    audit_log.write_text(
        "\n".join(
            [
                "{bad json",
                json.dumps(["not", "an", "event"]),
                json.dumps(
                    {
                        "timestamp": today + "T09:00:00",
                        "topic": "VLM_ANALYSIS",
                        "payload": "bad-payload",
                    }
                ),
                json.dumps(
                    {
                        "timestamp": today + "T10:00:00",
                        "topic": "SECURITY|ALERT",
                        "payload": {
                            "severity": "CRITICAL",
                            "message": "door|open\nline2",
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "1999-01-01T00:00:00",
                        "topic": "OLD",
                        "payload": {"message": "ignore"},
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    reporter = module.WorkflowReporter(output_dir=str(tmp_path / "reports"))
    report_path = reporter.generate_daily_report(str(audit_log))

    assert report_path is not None
    text = Path(report_path).read_text(encoding="utf-8")
    assert "审计记录总数**: 2" in text
    assert "VLM 深度分析触发**: 1" in text
    assert "高危安全告警**: 1" in text
    assert "SECURITY/ALERT" in text
    assert "door/open line2" in text
    assert logger.warnings


def test_workflow_template_manager_skips_bad_steps_and_blocks_bad_names(
    tmp_path,
):
    import pytest

    from yolov8.utils.workflow_template import WorkflowTemplateManager

    logger = TestLogger()
    manager = WorkflowTemplateManager(
        str(tmp_path / "templates"),
        logger=logger,
    )
    template = manager.create_template(
        " deploy ",
        "deployment workflow",
        [
            {},
            "not-a-step",
            {
                "name": "prepare",
                "type": "",
                "config": "bad",
                "depends_on": "root",
            },
        ],
    )

    assert template.name == "deploy"
    assert len(template.steps) == 1
    assert template.steps[0].type == "command"
    assert template.steps[0].config == {}
    assert template.steps[0].depends_on == ["root"]
    assert len(logger.warnings) == 3

    assert manager.save_template(template, "../escape.json") is False
    assert not (tmp_path / "escape.json").exists()
    assert manager.save_template(template, "deploy.json") is True

    (tmp_path / "templates" / "bad.json").write_text("[]", encoding="utf-8")
    assert manager.load_template("bad.json") is None
    with pytest.raises(ValueError, match="template name"):
        manager.create_template("", "", [])


def test_compute_orchestrator_ignores_bad_remote_loads_and_skips_bad_nodes(
    monkeypatch,
) -> None:
    from yolov8.core.experimental import compute_orchestrator as module

    events: list[tuple[str, dict, str]] = []
    monkeypatch.setattr(
        module,
        "event_bus",
        SimpleNamespace(
            publish=lambda topic, payload, sender="": events.append(
                (topic, payload, sender)
            )
        ),
    )

    orchestrator = module.ComputeOrchestrator()

    assert orchestrator.handle_remote_load(None) is False
    assert orchestrator.handle_remote_load({"node_id": ""}) is False
    bad_load = {"node_id": "bad", "load_score": "nan"}
    edge_load = {"node_id": "edge-a", "load_score": "0.25"}
    capped_load = {"node_id": "edge-b", "load_score": 2.0}

    assert orchestrator.handle_remote_load(bad_load) is False
    assert orchestrator.handle_remote_load(edge_load) is True
    assert orchestrator.handle_remote_load(capped_load) is True

    orchestrator.node_loads["broken"] = {"load_score": "bad"}

    assert orchestrator.node_loads["edge-a"]["load_score"] == 0.25
    assert orchestrator.node_loads["edge-b"]["load_score"] == 1.0
    assert orchestrator._request_task_offload() is True
    assert events == [
        (
            "TASK_MIGRATION_REQ",
            {
                "target_node": "edge-a",
                "task_type": "vlm_inference",
                "reason": "local_overload",
            },
            "ComputeOrchestrator",
        )
    ]
