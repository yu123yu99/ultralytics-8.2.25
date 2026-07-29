from __future__ import annotations

import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime as RealDateTime
from pathlib import Path

import pytest
import yaml

from yolov8.utils.ops_acceptance_gate_field import (
    export_field_acceptance_report_bundle,
)
from yolov8.utils.ops_feature_hub_records_core import FieldAcceptanceReport
from yolov8.utils.ops_field_acceptance_bundle import (
    publish_field_acceptance_bundle,
)
from yolov8.utils.ops_field_acceptance_bundle_config import (
    FieldAcceptanceBundleSettings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
)


def _make_report(root: Path, report_id: str) -> FieldAcceptanceReport:
    source_dir = root / "sources" / report_id
    source_dir.mkdir(parents=True, exist_ok=True)
    markdown = source_dir / f"{report_id}.md"
    payload = source_dir / f"{report_id}.json"
    markdown.write_text(f"# {report_id}\n", encoding="utf-8")
    payload.write_text(json.dumps({"report_id": report_id}), encoding="utf-8")
    return FieldAcceptanceReport(
        report_id=report_id,
        generated_at="2026-07-22 15:00:00",
        markdown_path=str(markdown),
        json_path=str(payload),
        summary=f"summary {report_id}",
    )


def _install_reports(monkeypatch: pytest.MonkeyPatch, records) -> None:
    monkeypatch.setattr(
        "yolov8.utils.ops_acceptance_gate_field.list_field_acceptance_reports",
        lambda project_root=None: list(records),
    )


def _directory_snapshot(path: Path) -> dict[str, bytes]:
    return {
        item.relative_to(path).as_posix(): item.read_bytes()
        for item in path.rglob("*")
        if item.is_file()
    }


def test_same_timestamp_exports_are_unique_and_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yolov8.utils.ops_field_acceptance_bundle as bundle_module

    records = [_make_report(tmp_path, "report_a"), _make_report(tmp_path, "report_b")]
    _install_reports(monkeypatch, records)

    class FixedDateTime:
        @classmethod
        def now(cls):
            return RealDateTime(2026, 7, 22, 15, 16, 17, 123456)

    monkeypatch.setattr(bundle_module, "datetime", FixedDateTime)
    first = export_field_acceptance_report_bundle(["report_a"], project_root=tmp_path)
    second = export_field_acceptance_report_bundle(["report_b"], project_root=tmp_path)

    assert first.bundle_dir != second.bundle_dir
    assert first.zip_path != second.zip_path
    with zipfile.ZipFile(second.zip_path) as archive:
        names = archive.namelist()
        assert archive.testzip() is None
    assert any(name.startswith("report_b/") for name in names)
    assert not any(name.startswith("report_a/") for name in names)


def test_requested_missing_report_is_rejected_without_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_reports(monkeypatch, [_make_report(tmp_path, "report_a")])

    with pytest.raises(ValueError, match="missing_report"):
        export_field_acceptance_report_bundle(
            ["report_a", "missing_report"],
            project_root=tmp_path,
        )

    assert not (tmp_path / "runs" / "ops_center" / "field_acceptance_bundles").exists()


def test_missing_source_file_blocks_partial_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _make_report(tmp_path, "report_a")
    Path(report.json_path).unlink()
    _install_reports(monkeypatch, [report])

    with pytest.raises(FileNotFoundError, match="report file is missing"):
        export_field_acceptance_report_bundle([report.report_id], project_root=tmp_path)

    output_dir = tmp_path / "runs" / "ops_center" / "field_acceptance_bundles"
    assert not list(output_dir.glob("acceptance_bundle_*"))
    assert not list(tmp_path.rglob(".field_acceptance_bundle_staging"))


def test_directory_and_zip_rollback_together_when_zip_publication_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yolov8.utils.common.artifact_bundle_transaction as transaction
    import yolov8.utils.ops_field_acceptance_bundle as bundle_module

    report = _make_report(tmp_path, "report_a")
    _install_reports(monkeypatch, [report])
    monkeypatch.setattr(bundle_module, "_new_bundle_id", lambda: "acceptance_bundle_fixed")
    baseline = export_field_acceptance_report_bundle([report.report_id], project_root=tmp_path)
    baseline_dir = _directory_snapshot(Path(baseline.bundle_dir))
    baseline_zip = Path(baseline.zip_path).read_bytes()
    Path(report.markdown_path).write_text("# changed\n", encoding="utf-8")
    original_replace = transaction.os.replace

    def fail_staged_zip(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            destination_path.resolve() == Path(baseline.zip_path).resolve()
            and ".field_acceptance_bundle_staging" in source_path.parts
        ):
            raise OSError("injected ZIP publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(transaction.os, "replace", fail_staged_zip)
    with pytest.raises(OSError, match="injected ZIP publication failure"):
        export_field_acceptance_report_bundle([report.report_id], project_root=tmp_path)

    assert _directory_snapshot(Path(baseline.bundle_dir)) == baseline_dir
    assert Path(baseline.zip_path).read_bytes() == baseline_zip
    assert not list(tmp_path.rglob(".field_acceptance_bundle_staging"))
    assert not list(tmp_path.rglob("*bundle-backup-*"))


def test_cancellation_removes_staging_and_publishes_nothing(tmp_path: Path) -> None:
    report = _make_report(tmp_path, "report_a")
    Path(report.markdown_path).write_bytes(b"x" * (2 * 1024 * 1024))
    settings = replace(
        FieldAcceptanceBundleSettings.from_config(tmp_path),
        io_chunk_bytes=1024,
    )
    cancelled = threading.Event()

    def progress(percent: int, _message: str) -> None:
        if percent >= 10:
            cancelled.set()

    with pytest.raises(InterruptedError, match="cancelled"):
        publish_field_acceptance_bundle(
            [report],
            project_root=tmp_path,
            should_cancel=cancelled.is_set,
            progress=progress,
            settings=settings,
        )

    assert not list(settings.output_dir.glob("acceptance_bundle_*"))
    assert not list(tmp_path.rglob(".field_acceptance_bundle_staging"))


def test_concurrent_exports_preserve_every_bundle(tmp_path: Path) -> None:
    report = _make_report(tmp_path, "report_a")
    export_count = 8
    with ThreadPoolExecutor(max_workers=export_count) as pool:
        futures = [
            pool.submit(
                publish_field_acceptance_bundle,
                [report],
                project_root=tmp_path,
            )
            for _ in range(export_count)
        ]
        results = [future.result(timeout=30) for future in futures]

    assert len({result.bundle_dir for result in results}) == export_count
    assert len({result.zip_path for result in results}) == export_count
    assert all(Path(result.bundle_dir).is_dir() for result in results)
    assert all(Path(result.zip_path).is_file() for result in results)
    assert not list(tmp_path.rglob(".field_acceptance_bundle_staging"))


def test_manifest_is_portable_and_zip_matches_directory(tmp_path: Path) -> None:
    report = _make_report(tmp_path, "report_a")
    result = publish_field_acceptance_bundle([report], project_root=tmp_path)
    manifest_path = Path(result.bundle_dir) / "acceptance_bundle_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    row = payload["reports"][0]

    assert row["archive_dir"] == ""
    assert all(not Path(path).is_absolute() for path in row["copied_files"])
    assert row["markdown_path"] in row["copied_files"]
    assert row["json_path"] in row["copied_files"]
    directory_files = {
        path.relative_to(result.bundle_dir).as_posix()
        for path in Path(result.bundle_dir).rglob("*")
        if path.is_file()
    }
    with zipfile.ZipFile(result.zip_path) as archive:
        assert set(archive.namelist()) == directory_files
        assert archive.testzip() is None


def test_invalid_report_id_cannot_escape_bundle_root(tmp_path: Path) -> None:
    report = _make_report(tmp_path, "report_a")
    report.report_id = "../outside"

    with pytest.raises(ValueError, match="invalid field-acceptance report id"):
        publish_field_acceptance_bundle([report], project_root=tmp_path)

    assert not (tmp_path / "outside").exists()
    assert not list(tmp_path.rglob(".field_acceptance_bundle_staging"))


def test_empty_bundle_is_rejected_without_creating_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one report"):
        publish_field_acceptance_bundle([], project_root=tmp_path)

    assert not (tmp_path / "runs" / "ops_center" / "field_acceptance_bundles").exists()


def test_field_acceptance_bundle_configuration_is_synchronized() -> None:
    payloads = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in CONFIG_PATHS]
    ops_blocks = [payload["ops"]["acceptance_bundle_export"] for payload in payloads]
    gui_values = [
        payload["gui"]["defaults"]["acceptance_report_center"]
        for payload in payloads
    ]

    assert ops_blocks[1:] == [ops_blocks[0], ops_blocks[0]]
    assert gui_values[1:] == [gui_values[0], gui_values[0]]
    assert gui_values[0]["background_thread_shutdown_timeout_ms"] > 0


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("ops.acceptance_bundle_export.compression_level", 10, "compression_level"),
        ("ops.acceptance_bundle_export.io_chunk_bytes", 0, "io_chunk_bytes"),
        ("ops.acceptance_bundle_export.lock_timeout_ms", 0, "lock timings"),
        ("ops.acceptance_bundle_export.staging_dir_name", "../outside", "simple name"),
    ],
)
def test_field_acceptance_bundle_config_rejects_invalid_values(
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
        FieldAcceptanceBundleSettings.from_config(tmp_path, InvalidConfig())
