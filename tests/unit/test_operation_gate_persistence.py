from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime as RealDateTime
from pathlib import Path

import pytest
import yaml

from yolov8.utils.ops_acceptance_gate_field import run_operation_gate_check
from yolov8.utils.ops_operation_gate_config import OperationGateSettings
from yolov8.utils.ops_operation_gate_persistence import persist_operation_gate_check

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
)


def _healthy_project(monkeypatch: pytest.MonkeyPatch) -> None:
    from yolov8.utils import health_check

    monkeypatch.setattr(health_check, "collect_project_health", lambda root=None: [])
    monkeypatch.setattr(
        health_check,
        "summarize_results",
        lambda results: {"total": 0, "ok": 0, "warn": 0, "fail": 0},
    )


def _gate_index_path(root: Path) -> Path:
    return root / "runs" / "ops_center" / "operation_gate_checks.json"


def _persist_gate_record(
    root: Path,
    suffix: str,
    settings: OperationGateSettings | None = None,
) -> None:
    persist_operation_gate_check(
        project_root=root,
        action_type="camera_batch_disable",
        checked_at="2026-07-22 12:00:00",
        allowed=True,
        summary=f"record {suffix}",
        report_content=f"# record {suffix}\n",
        issues=[],
        suggestions=[],
        settings=settings,
    )


def _spawn_gate_writer(root_text: str, start_event) -> None:
    start_event.wait(timeout=30)
    _persist_gate_record(Path(root_text), str(multiprocessing.current_process().pid))


def test_unknown_gate_action_is_rejected_without_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _healthy_project(monkeypatch)

    with pytest.raises(ValueError, match="不支持的门禁动作类型"):
        run_operation_gate_check("unknown_action", project_root=tmp_path)

    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "action_type",
    [
        "model_publish",
        "camera_enable",
        "site_restore",
        "model_default_switch",
        "model_delete",
        "camera_batch_enable",
        "camera_batch_disable",
    ],
)
def test_all_declared_gate_actions_are_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action_type: str,
) -> None:
    _healthy_project(monkeypatch)

    result = run_operation_gate_check(action_type, project_root=tmp_path)

    assert result.action_type == action_type
    assert Path(result.report_path).is_file()


def test_same_timestamp_gate_checks_receive_unique_ids_and_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yolov8.utils.ops_operation_gate_persistence as repository

    _healthy_project(monkeypatch)

    class FixedDateTime:
        @classmethod
        def now(cls):
            return RealDateTime(2026, 7, 22, 12, 0, 0, 123456)

    monkeypatch.setattr(repository, "datetime", FixedDateTime)
    first = run_operation_gate_check(
        "camera_batch_disable",
        project_root=tmp_path,
        camera_items=[{"camera_id": "cam_a"}],
    )
    second = run_operation_gate_check(
        "camera_batch_disable",
        project_root=tmp_path,
        camera_items=[{"camera_id": "cam_b"}],
    )

    assert first.check_id != second.check_id
    assert first.report_path != second.report_path
    assert Path(first.report_path).is_file()
    assert Path(second.report_path).is_file()
    rows = json.loads(_gate_index_path(tmp_path).read_text(encoding="utf-8"))["checks"]
    assert {row["check_id"] for row in rows} == {first.check_id, second.check_id}


def test_report_and_index_rollback_together_when_index_publication_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yolov8.utils.common.artifact_bundle_transaction as transaction

    settings = replace(
        OperationGateSettings.from_config(tmp_path),
        max_records=1,
    )
    _persist_gate_record(tmp_path, "baseline", settings)
    index_path = _gate_index_path(tmp_path)
    baseline_index = index_path.read_bytes()
    baseline_reports = set(tmp_path.rglob("gate_*.md"))
    original_replace = transaction.os.replace

    def fail_staged_index(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            destination_path.resolve() == index_path.resolve()
            and ".operation_gate_staging" in source_path.parts
        ):
            raise OSError("injected index publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(transaction.os, "replace", fail_staged_index)
    with pytest.raises(OSError, match="injected index publication failure"):
        _persist_gate_record(tmp_path, "failed", settings)

    assert index_path.read_bytes() == baseline_index
    assert set(tmp_path.rglob("gate_*.md")) == baseline_reports
    assert not list(tmp_path.rglob(".operation_gate_staging"))
    assert not list(tmp_path.rglob("*.bundle-backup-*"))


def test_concurrent_threads_preserve_every_gate_record(tmp_path: Path) -> None:
    record_count = 12
    with ThreadPoolExecutor(max_workers=record_count) as pool:
        futures = [
            pool.submit(_persist_gate_record, tmp_path, str(index))
            for index in range(record_count)
        ]
        for future in futures:
            future.result(timeout=30)

    rows = json.loads(_gate_index_path(tmp_path).read_text(encoding="utf-8"))["checks"]
    assert len(rows) == record_count
    assert len({row["check_id"] for row in rows}) == record_count
    assert len(list(tmp_path.rglob("gate_*.md"))) == record_count
    assert not list(tmp_path.rglob(".operation_gate_staging"))


def test_concurrent_processes_preserve_every_gate_record(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    processes = [
        context.Process(target=_spawn_gate_writer, args=(str(tmp_path), start_event))
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    start_event.set()
    for process in processes:
        process.join(timeout=60)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            pytest.fail("operation-gate writer process did not finish")
        assert process.exitcode == 0

    rows = json.loads(_gate_index_path(tmp_path).read_text(encoding="utf-8"))["checks"]
    assert len(rows) == len(processes)
    assert len({row["check_id"] for row in rows}) == len(processes)
    assert len(list(tmp_path.rglob("gate_*.md"))) == len(processes)
    assert not list(tmp_path.rglob(".operation_gate_staging"))


def test_configured_record_limit_is_enforced(tmp_path: Path) -> None:
    settings = replace(
        OperationGateSettings.from_config(tmp_path),
        max_records=2,
    )
    for index in range(3):
        persist_operation_gate_check(
            project_root=tmp_path,
            action_type="camera_batch_disable",
            checked_at="2026-07-22 12:00:00",
            allowed=True,
            summary=f"record {index}",
            report_content=f"# record {index}\n",
            issues=[],
            suggestions=[],
            settings=settings,
        )

    rows = json.loads(_gate_index_path(tmp_path).read_text(encoding="utf-8"))["checks"]
    assert [row["summary"] for row in rows] == ["record 2", "record 1"]
    assert {str(path) for path in tmp_path.rglob("gate_*.md")} == {
        row["report_path"] for row in rows
    }


def test_corrupt_index_is_preserved_and_blocks_new_report(tmp_path: Path) -> None:
    index_path = _gate_index_path(tmp_path)
    index_path.parent.mkdir(parents=True)
    index_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match="index is unreadable"):
        _persist_gate_record(tmp_path, "blocked")

    assert index_path.read_text(encoding="utf-8") == "{broken"
    assert not list(tmp_path.rglob("gate_*.md"))
    assert not list(tmp_path.rglob(".operation_gate_staging"))


def test_operation_gate_configuration_is_synchronized() -> None:
    blocks = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["ops"]["operation_gate"]
        for path in CONFIG_PATHS
    ]

    assert blocks[1:] == [blocks[0], blocks[0]]
    assert set(blocks[0]) == {
        "report_dir",
        "staging_dir_name",
        "lock_filename",
        "lock_timeout_ms",
        "lock_poll_ms",
        "max_records",
    }


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("ops.operation_gate.max_records", 0, "max_records"),
        ("ops.operation_gate.lock_timeout_ms", 0, "lock timings"),
        ("ops.operation_gate.staging_dir_name", "../outside", "simple name"),
    ],
)
def test_operation_gate_config_rejects_invalid_values(
    tmp_path: Path,
    key: str,
    value,
    message: str,
) -> None:
    from yolov8.utils.common.env_config import get_config_manager

    base = get_config_manager()

    class InvalidConfig:
        def get(self, name, default=None):
            return value if name == key else base.get(name, default)

    with pytest.raises((ValueError, KeyError), match=message):
        OperationGateSettings.from_config(tmp_path, InvalidConfig())
