from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml


CONFIG_PATHS = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


def _archive_cfg(tmp_path: Path, **overrides: object) -> dict[str, object]:
    versioning: dict[str, object] = {
        "rollback_backup_dir": str(tmp_path / "rollback_backups"),
        "keep_rollback_backup": True,
    }
    versioning.update(overrides)
    return {"data": {"versioning": versioning}}


def _write_voc(path: Path, *, class_name: str | None = None) -> None:
    object_xml = ""
    if class_name is not None:
        object_xml = (
            "<object>"
            f"<name>{class_name}</name>"
            "<bndbox><xmin>-5</xmin><ymin>10</ymin>"
            "<xmax>60</xmax><ymax>90</ymax></bndbox>"
            "</object>"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<annotation><size><width>100</width><height>100</height></size>"
        f"{object_xml}</annotation>",
        encoding="utf-8",
    )


def test_dataset_ingest_and_versioning_configs_are_synchronized() -> None:
    configs = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["data"]
        for path in CONFIG_PATHS
    ]

    assert all(config["ingest"] == configs[0]["ingest"] for config in configs)
    assert all(
        config["versioning"] == configs[0]["versioning"] for config in configs
    )


@pytest.mark.parametrize("value", [1.5, float("inf"), float("nan"), True])
def test_versioning_config_rejects_invalid_lock_intervals(
    tmp_path: Path, value: object
) -> None:
    from yolov8.data.dataset_archive_config import DatasetArchiveSettings

    with pytest.raises(ValueError, match="must be an integer"):
        DatasetArchiveSettings.from_config(
            _archive_cfg(tmp_path, repository_lock_poll_ms=value)
        )


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_versioning_config_rejects_invalid_filesystem_retry_attempts(
    tmp_path: Path, value: object
) -> None:
    from yolov8.data.dataset_archive_config import DatasetArchiveSettings

    with pytest.raises(ValueError):
        DatasetArchiveSettings.from_config(
            _archive_cfg(tmp_path, filesystem_retry_attempts=value)
        )


@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan"), True])
def test_versioning_config_rejects_invalid_filesystem_retry_delay(
    tmp_path: Path, value: object
) -> None:
    from yolov8.data.dataset_archive_config import DatasetArchiveSettings

    with pytest.raises(ValueError):
        DatasetArchiveSettings.from_config(
            _archive_cfg(tmp_path, filesystem_retry_delay_seconds=value)
        )


@pytest.mark.parametrize("value", [0, 1.5, True, float("nan")])
def test_ingest_config_rejects_invalid_transaction_retry_attempts(
    value: object,
) -> None:
    from yolov8.data.dataset_ingest_config import DatasetIngestSettings

    with pytest.raises(ValueError):
        DatasetIngestSettings.from_config(
            {"data": {"ingest": {"transaction_retry_attempts": value}}}
        )


@pytest.mark.parametrize("value", [-0.1, True, float("inf"), float("nan")])
def test_ingest_config_rejects_invalid_transaction_retry_delay(
    value: object,
) -> None:
    from yolov8.data.dataset_ingest_config import DatasetIngestSettings

    with pytest.raises(ValueError):
        DatasetIngestSettings.from_config(
            {
                "data": {
                    "ingest": {"transaction_retry_delay_seconds": value}
                }
            }
        )


def test_atomic_write_retries_permission_error_and_preserves_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.utils.common import file as file_module
    from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings

    target = tmp_path / "metadata.json"
    target.write_text("old", encoding="utf-8")
    real_replace = file_module.Path.replace
    attempts = 0

    def transient_replace(source: Path, destination: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            assert target.read_text(encoding="utf-8") == "old"
            raise PermissionError("simulated transient access denial")
        return real_replace(source, destination)

    monkeypatch.setattr(file_module.Path, "replace", transient_replace)

    assert file_module.atomic_write(
        target,
        "new",
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )
    assert attempts == 2
    assert target.read_text(encoding="utf-8") == "new"


def test_atomic_write_permanent_permission_error_preserves_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.utils.common import file as file_module
    from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings

    target = tmp_path / "metadata.json"
    target.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        file_module.Path,
        "replace",
        lambda _source, _destination: (_ for _ in ()).throw(
            PermissionError("simulated persistent access denial")
        ),
    )

    assert not file_module.atomic_write(
        target,
        "new",
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )
    assert target.read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob(".tmp_*.tmp"))


def test_file_lock_release_failure_does_not_reverse_committed_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.utils.common import interprocess_file_lock as module

    monkeypatch.setattr(
        module,
        "_unlock",
        lambda _handle: (_ for _ in ()).throw(OSError("simulated unlock failure")),
    )
    committed: list[bool] = []

    with module.interprocess_file_lock(
        tmp_path / "repository.lock",
        timeout_ms=1000,
        poll_ms=10,
    ):
        committed.append(True)

    assert committed == [True]


def test_voc_ingest_writes_labels_classes_and_evidence(tmp_path: Path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    source = tmp_path / "voc"
    output = tmp_path / "labels"
    _write_voc(source / "nested" / "negative.xml")
    _write_voc(source / "positive.xml", class_name="widget")

    result = FormatIngester().convert_voc_to_yolo(str(source), str(output))

    assert result["success"] == 2
    assert (output / "nested" / "negative.txt").read_text(encoding="utf-8") == ""
    values = (output / "positive.txt").read_text(encoding="utf-8").split()
    assert values[0] == "0"
    assert all(0.0 <= float(value) <= 1.0 for value in values[1:])
    assert (output / "classes.txt").read_text(encoding="utf-8") == "widget\n"
    report = json.loads((output / "conversion_report.json").read_text(encoding="utf-8"))
    assert report["converted_images"] == 2
    assert report["empty_labels"] == 1
    assert report["annotations_written"] == 1


def test_coco_ingest_rejects_unsafe_paths_without_escaping_output(tmp_path: Path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    source = tmp_path / "unsafe.json"
    output = tmp_path / "labels"
    source.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "part"}],
                "images": [
                    {"id": 1, "file_name": "../escape.jpg", "width": 20, "height": 20}
                ],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    result = FormatIngester().convert_coco_to_yolo(str(source), str(output))

    assert result["success"] == 0
    assert result["status"] == "failed"
    assert not output.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_ingest_refuses_conflicts_then_allows_explicit_overwrite(tmp_path: Path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    source = tmp_path / "voc"
    output = tmp_path / "labels"
    _write_voc(source / "sample.xml", class_name="new")
    output.mkdir()
    existing = output / "sample.txt"
    existing.write_text("original\n", encoding="utf-8")

    refused = FormatIngester().convert_voc_to_yolo(str(source), str(output))
    assert refused["success"] == 0
    assert refused["error"]
    assert existing.read_text(encoding="utf-8") == "original\n"

    replaced = FormatIngester().convert_voc_to_yolo(
        str(source), str(output), overwrite=True
    )
    assert replaced["success"] == 1
    assert existing.read_text(encoding="utf-8") != "original\n"


def test_ingest_store_restores_prior_artifacts_after_commit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import format_ingest_store as module

    output = tmp_path / "labels"
    output.mkdir()
    (output / "a.txt").write_text("old-a", encoding="utf-8")
    (output / "classes.txt").write_text("old-class", encoding="utf-8")
    real_replace = module.os.replace

    def fail_second_label(source: object, destination: object) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.name == "b.txt" and destination_path.name == "b.txt":
            raise OSError("simulated commit failure")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_second_label)
    with pytest.raises(OSError, match="simulated commit failure"):
        module.IngestArtifactStore().commit(
            output,
            {Path("a.txt"): "new-a", Path("b.txt"): "new-b"},
            "classes.txt",
            "new-class",
            "conversion_report.json",
            {"status": "ok"},
            overwrite=True,
        )

    assert (output / "a.txt").read_text(encoding="utf-8") == "old-a"
    assert (output / "classes.txt").read_text(encoding="utf-8") == "old-class"
    assert not (output / "b.txt").exists()
    assert not (output / "conversion_report.json").exists()


def test_ingest_store_retries_transient_access_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import format_ingest_store as module
    from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings

    output = tmp_path / "labels"
    attempts = 0
    real_replace = module.os.replace

    def transient_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if Path(source).name == "sample.txt":
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient access conflict")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", transient_replace)
    store = module.IngestArtifactStore(FilesystemRetrySettings(2, 0))

    classes_path, report_path = store.commit(
        output,
        {Path("sample.txt"): "0 0.5 0.5 1 1\n"},
        "classes.txt",
        "person\n",
        "conversion_report.json",
        {"status": "ok"},
        overwrite=False,
    )

    assert attempts == 2
    assert (output / "sample.txt").is_file()
    assert classes_path.is_file()
    assert report_path.is_file()


def test_ingest_rejects_label_paths_reserved_for_metadata(tmp_path: Path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    source = tmp_path / "instances.json"
    output = tmp_path / "labels"
    source.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "person"}],
                "images": [
                    {
                        "id": 1,
                        "file_name": "classes.jpg",
                        "width": 20,
                        "height": 20,
                    }
                ],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    result = FormatIngester().convert_coco_to_yolo(str(source), str(output))

    assert result["success"] == 0
    assert "保留元数据文件冲突" in result["error"]
    assert not output.exists()


def test_ingest_late_cancellation_prevents_commit(tmp_path: Path) -> None:
    from yolov8.data.format_ingester import FormatIngester, IngestCancelled

    source = tmp_path / "voc"
    output = tmp_path / "labels"
    _write_voc(source / "sample.xml")
    checks = 0

    def cancel_after_parse() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    with pytest.raises(IngestCancelled, match="已取消"):
        FormatIngester().convert_voc_to_yolo(
            str(source),
            str(output),
            should_cancel=cancel_after_parse,
        )

    assert checks == 2
    assert not output.exists()


def test_ingest_commit_cancellation_restores_existing_output(tmp_path: Path) -> None:
    from yolov8.data.format_ingest_store import (
        IngestArtifactStore,
        IngestCommitCancelled,
    )

    output = tmp_path / "labels"
    output.mkdir()
    existing = output / "a.txt"
    existing.write_text("old", encoding="utf-8")

    with pytest.raises(IngestCommitCancelled, match="cancelled"):
        IngestArtifactStore().commit(
            output,
            {Path("a.txt"): "new"},
            "classes.txt",
            "person\n",
            "conversion_report.json",
            {"status": "ok"},
            overwrite=True,
            should_cancel=lambda: existing.exists()
            and existing.read_text(encoding="utf-8") == "new",
        )

    assert existing.read_text(encoding="utf-8") == "old"
    assert not (output / "classes.txt").exists()
    assert not (output / "conversion_report.json").exists()
    assert not list(tmp_path.glob(".labels.ingest_*"))
    assert not list(tmp_path.glob(".labels.backup_*"))


def test_snapshot_manifest_restore_and_preserved_backup(tmp_path: Path) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    payload = dataset / "nested" / "sample.txt"
    payload.parent.mkdir(parents=True)
    payload.write_text("baseline", encoding="utf-8")
    manager = DatasetVersionManager(
        str(dataset), str(repo), cfg=_archive_cfg(tmp_path)
    )

    snapshot = manager.create_snapshot("baseline")
    archive = repo / f"{snapshot['version_id']}.zip"
    assert snapshot["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert snapshot["manifest"]["nested/sample.txt"]["sha256"] == hashlib.sha256(
        b"baseline"
    ).hexdigest()

    payload.write_text("current", encoding="utf-8")
    result = manager.rollback_to(snapshot["version_id"])

    assert result["success"] is True
    assert result["integrity_verified"] is True
    assert payload.read_text(encoding="utf-8") == "baseline"
    backup = Path(result["backup_path"])
    assert backup.is_dir()
    assert (backup / "nested" / "sample.txt").read_text(encoding="utf-8") == "current"


def test_snapshot_rollback_backup_names_are_unique_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / ("dataset_" + "x" * 64)
    repo = tmp_path / "snapshots"
    payload = dataset / "sample.txt"
    payload.parent.mkdir(parents=True)
    payload.write_text("baseline", encoding="utf-8")
    monkeypatch.setattr(time, "strftime", lambda _fmt: "20260724_151500")
    manager = DatasetVersionManager(
        str(dataset),
        str(repo),
        cfg=_archive_cfg(tmp_path),
    )
    snapshot = manager.create_snapshot("baseline")

    backup_paths: list[Path] = []
    for current_value in ("current-one", "current-two"):
        payload.write_text(current_value, encoding="utf-8")
        result = manager.rollback_to(snapshot["version_id"])
        assert result["success"] is True
        backup_paths.append(Path(result["backup_path"]))

    assert backup_paths[0] != backup_paths[1]
    assert all(path.is_dir() for path in backup_paths)
    assert all(len(path.name) <= 120 for path in backup_paths)
    assert all(re.search(r"_[0-9a-f]{12}$", path.name) for path in backup_paths)


def test_snapshot_retries_transient_replace_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import version_manager as module

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    (dataset / "sample.txt").write_text("baseline", encoding="utf-8")
    manager = module.DatasetVersionManager(
        str(dataset),
        str(repo),
        cfg=_archive_cfg(
            tmp_path,
            filesystem_retry_attempts=2,
            filesystem_retry_delay_seconds=0,
        ),
    )
    real_replace = module.os.replace
    attempts = 0

    def transient_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if Path(source).suffix == ".tmp" and Path(destination).suffix == ".zip":
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient access denial")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", transient_replace)

    snapshot = manager.create_snapshot("baseline")

    assert snapshot["version_id"]
    assert attempts == 2
    assert (repo / f"{snapshot['version_id']}.zip").is_file()


def test_tampered_snapshot_does_not_modify_current_dataset(tmp_path: Path) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    payload = dataset / "sample.txt"
    payload.write_text("baseline", encoding="utf-8")
    manager = DatasetVersionManager(
        str(dataset), str(repo), cfg=_archive_cfg(tmp_path)
    )
    snapshot = manager.create_snapshot()
    payload.write_text("must-survive", encoding="utf-8")
    archive = repo / f"{snapshot['version_id']}.zip"
    with archive.open("ab") as stream:
        stream.write(b"tampered")

    result = manager.rollback_to(snapshot["version_id"])

    assert result["error"]
    assert payload.read_text(encoding="utf-8") == "must-survive"


def test_snapshot_rejects_zip_slip_and_leaves_dataset_unchanged(tmp_path: Path) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    payload = dataset / "sample.txt"
    payload.write_text("current", encoding="utf-8")
    manager = DatasetVersionManager(
        str(dataset), str(repo), cfg=_archive_cfg(tmp_path)
    )
    with zipfile.ZipFile(repo / "v_evil.zip", "w") as archive:
        archive.writestr("../escape.txt", "escaped")

    result = manager.rollback_to("v_evil")

    assert result["error"]
    assert payload.read_text(encoding="utf-8") == "current"
    assert not (tmp_path / "escape.txt").exists()


def test_snapshot_cancellation_cleans_partial_archive(tmp_path: Path) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    (dataset / "sample.txt").write_text("payload", encoding="utf-8")
    manager = DatasetVersionManager(
        str(dataset), str(repo), cfg=_archive_cfg(tmp_path)
    )

    result = manager.create_snapshot(should_cancel=lambda: True)

    assert result["error"]
    assert result["cancelled"] is True
    assert not list(repo.glob("*.zip"))
    assert not list(repo.glob("*.json"))
    assert not list(repo.glob(".*.tmp"))


def test_snapshot_cancellation_interrupts_archive_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    (dataset / "sample.bin").write_bytes(b"payload" * 4096)
    manager = DatasetVersionManager(
        str(dataset), str(repo), cfg=_archive_cfg(tmp_path, io_chunk_bytes=4096)
    )
    real_hash = manager._file_hash
    hashing = False
    hash_checks = 0

    def hash_with_phase(path, chunk_bytes, should_cancel=None):
        nonlocal hashing
        hashing = True
        return real_hash(path, chunk_bytes, should_cancel)

    def should_cancel() -> bool:
        nonlocal hash_checks
        if hashing:
            hash_checks += 1
            return hash_checks >= 2
        return False

    monkeypatch.setattr(manager, "_file_hash", hash_with_phase)
    result = manager.create_snapshot(should_cancel=should_cancel)

    assert result["error"]
    assert hash_checks >= 2
    assert not list(repo.glob("*.zip"))
    assert not list(repo.glob("*.json"))
    assert not list(repo.glob(".*.tmp"))


def test_snapshot_repository_lock_prevents_same_id_concurrent_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import version_manager as module

    repo = tmp_path / "snapshots"
    datasets = [tmp_path / "dataset_a", tmp_path / "dataset_b"]
    for index, dataset in enumerate(datasets):
        dataset.mkdir()
        (dataset / "sample.txt").write_text(f"payload-{index}", encoding="utf-8")
    managers = [
        module.DatasetVersionManager(
            str(dataset), str(repo), cfg=_archive_cfg(tmp_path)
        )
        for dataset in datasets
    ]
    original_new_id = module.DatasetVersionManager._new_version_id

    def delayed_new_id(self) -> str:
        version_id = original_new_id(self)
        time.sleep(0.05)
        return version_id

    monkeypatch.setattr(module.DatasetVersionManager, "_new_version_id", delayed_new_id)
    start = threading.Barrier(2)

    def create(manager: module.DatasetVersionManager) -> dict[str, object]:
        start.wait()
        return manager.create_snapshot()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(create, managers))

    version_ids = {str(result["version_id"]) for result in results}
    assert len(version_ids) == 2
    assert len(list(repo.glob("*.zip"))) == 2
    assert len(list(repo.glob("*.json"))) == 2


def test_snapshot_rejects_internal_repository_and_backup_paths(tmp_path: Path) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    with pytest.raises(ValueError, match="repository"):
        DatasetVersionManager(str(dataset), str(dataset / "snapshots"))
    with pytest.raises(ValueError, match="backup"):
        DatasetVersionManager(
            str(dataset),
            str(tmp_path / "snapshots"),
            cfg=_archive_cfg(tmp_path, rollback_backup_dir=str(dataset / "backups")),
        )


def test_snapshot_swap_failure_restores_original_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import version_manager as module

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    payload = dataset / "sample.txt"
    payload.write_text("baseline", encoding="utf-8")
    manager = module.DatasetVersionManager(
        str(dataset), str(repo), cfg=_archive_cfg(tmp_path)
    )
    snapshot = manager.create_snapshot()
    payload.write_text("current", encoding="utf-8")
    real_replace = module.os.replace

    def fail_staging_swap(source: object, destination: object) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if ".restore_" in source_path.name and destination_path == dataset.resolve():
            raise OSError("simulated swap failure")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_staging_swap)
    result = manager.rollback_to(snapshot["version_id"])

    assert result["error"]
    assert payload.read_text(encoding="utf-8") == "current"


def _semantic_source(tmp_path: Path) -> tuple[Path, Path]:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "sample.jpg").write_bytes(b"baseline-image")
    (labels / "sample.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    return images, labels


def test_semantic_snapshot_retries_transient_replace_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import dataset_version_store as store_module
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
        cfg=_archive_cfg(
            tmp_path,
            filesystem_retry_attempts=2,
            filesystem_retry_delay_seconds=0,
        ),
    )
    real_replace = store_module.os.replace
    attempts = 0

    def transient_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if ".snapshot_" in Path(source).name:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient access denial")
        real_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", transient_replace)

    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )

    assert attempts == 2
    assert Path(version.snapshot_path).is_dir()


def test_semantic_snapshot_uses_verified_copy_after_persistent_replace_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import dataset_version_store as store_module
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
        cfg=_archive_cfg(
            tmp_path,
            filesystem_retry_attempts=2,
            filesystem_retry_delay_seconds=0,
        ),
    )
    real_replace = store_module.os.replace
    attempts = 0

    def persistent_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if ".snapshot_" in Path(source).name:
            attempts += 1
            raise PermissionError("simulated persistent directory access denial")
        real_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", persistent_replace)

    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )
    snapshot_path = Path(version.snapshot_path)

    assert attempts == 2
    assert snapshot_path.is_dir()
    assert manager.store.verify_snapshot(snapshot_path) is True
    assert not list(snapshot_path.parent.glob(".*.snapshot_*"))


def test_semantic_snapshot_copy_fallback_preserves_competing_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import dataset_version_store as store_module
    from yolov8.data.dataset_versioning import DatasetVersionManager

    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
        cfg=_archive_cfg(
            tmp_path,
            filesystem_retry_attempts=1,
            filesystem_retry_delay_seconds=0,
        ),
    )
    store = manager.store
    store.snapshot_root.mkdir(parents=True, exist_ok=True)
    staging = store.snapshot_root / ".version.snapshot_staging"
    staging.mkdir()
    final_path = store.snapshot_root / "version"

    monkeypatch.setattr(
        store,
        "_replace",
        lambda *_args: (_ for _ in ()).throw(
            PermissionError("simulated persistent access denial")
        ),
    )
    original_mkdir = store_module.Path.mkdir

    def competing_mkdir(path: Path, *args, **kwargs) -> None:
        if path == final_path:
            original_mkdir(path, *args, **kwargs)
            (path / "foreign-owner.txt").write_text(
                "committed by another process",
                encoding="utf-8",
            )
            raise FileExistsError(str(path))
        original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(store_module.Path, "mkdir", competing_mkdir)

    with pytest.raises(FileExistsError, match="Snapshot already exists"):
        store._commit_snapshot_directory(staging, final_path, None)

    assert (final_path / "foreign-owner.txt").read_text(
        encoding="utf-8"
    ) == "committed by another process"


def test_semantic_snapshot_copy_failure_does_not_register_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )

    def fail_copy(*_args, **_kwargs) -> None:
        raise OSError("simulated snapshot copy failure")

    monkeypatch.setattr(manager.store, "_copy_group", fail_copy)
    with pytest.raises(OSError, match="simulated snapshot copy failure"):
        manager.create_version(
            "broken",
            images_dir=str(images),
            labels_dir=str(labels),
        )

    assert manager.versions == {}
    assert not manager.metadata_file.exists()
    assert list(manager.store.snapshot_root.iterdir()) == []


def test_semantic_metadata_failure_removes_new_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import dataset_versioning as module

    images, labels = _semantic_source(tmp_path)
    manager = module.DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    monkeypatch.setattr(module, "atomic_write", lambda *_args, **_kwargs: False)

    with pytest.raises(OSError, match="Unable to save"):
        manager.create_version(
            "metadata-failure",
            images_dir=str(images),
            labels_dir=str(labels),
        )

    assert manager.versions == {}
    assert list(manager.store.snapshot_root.iterdir()) == []


def test_semantic_duplicate_can_add_snapshot_later(tmp_path: Path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "metadata-only",
        images_dir=str(images),
        labels_dir=str(labels),
        create_snapshot=False,
    )
    assert version.snapshot_path == ""

    duplicate = manager.create_version(
        "with-snapshot",
        images_dir=str(images),
        labels_dir=str(labels),
        create_snapshot=True,
    )

    assert duplicate.version_id == version.version_id
    assert Path(duplicate.snapshot_path).is_dir()
    assert manager.store.verify_snapshot(Path(duplicate.snapshot_path)) is True


def test_semantic_stale_managers_merge_repository_metadata(tmp_path: Path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    (tmp_path / "source_a").mkdir()
    (tmp_path / "source_b").mkdir()
    images_a, labels_a = _semantic_source(tmp_path / "source_a")
    images_b, labels_b = _semantic_source(tmp_path / "source_b")
    (images_b / "sample.jpg").write_bytes(b"second-image")
    versions_dir = tmp_path / "versions"
    manager_a = DatasetVersionManager(str(tmp_path / "source_a"), str(versions_dir))
    manager_b = DatasetVersionManager(str(tmp_path / "source_b"), str(versions_dir))

    first = manager_a.create_version(
        "first",
        images_dir=str(images_a),
        labels_dir=str(labels_a),
        create_snapshot=False,
    )
    second = manager_b.create_version(
        "second",
        images_dir=str(images_b),
        labels_dir=str(labels_b),
        create_snapshot=False,
    )

    reloaded = DatasetVersionManager(str(tmp_path), str(versions_dir))
    assert first.version_id != second.version_id
    assert {version.name for version in reloaded.list_versions()} == {"first", "second"}


def test_semantic_write_refuses_to_discard_invalid_existing_record(
    tmp_path: Path,
) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    invalid_payload = '{"schema_version": 2, "versions": [{"version_id": "broken"}]}\n'
    manager.metadata_file.write_text(invalid_payload, encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to load dataset version metadata"):
        manager.create_version(
            "must-not-overwrite",
            images_dir=str(images),
            labels_dir=str(labels),
            create_snapshot=False,
        )

    assert manager.metadata_file.read_text(encoding="utf-8") == invalid_payload


def test_semantic_rollback_restores_recorded_classes_path(tmp_path: Path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    classes = tmp_path / "taxonomy" / "names.txt"
    classes.parent.mkdir()
    classes.write_text("baseline\n", encoding="utf-8")
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "with-classes",
        images_dir=str(images),
        labels_dir=str(labels),
        classes_file=str(classes),
    )
    classes.write_text("current\n", encoding="utf-8")

    assert manager.rollback_to_version(version.version_id, backup_current=False) is True
    assert classes.read_text(encoding="utf-8") == "baseline\n"
    assert not (tmp_path / "classes.txt").exists()


def test_semantic_version_rejects_repository_source_overlap(tmp_path: Path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    versions_dir = tmp_path / "versions"
    images = versions_dir / "source_images"
    labels = tmp_path / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    (images / "sample.jpg").write_bytes(b"image")
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    manager = DatasetVersionManager(str(tmp_path), str(versions_dir))

    with pytest.raises(ValueError, match="repository cannot overlap"):
        manager.create_version(
            "overlap",
            images_dir=str(images),
            labels_dir=str(labels),
            create_snapshot=False,
        )


def test_semantic_late_cancellation_removes_committed_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data.dataset_versioning import (
        DatasetVersionCancelled,
        DatasetVersionManager,
    )

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    real_count = manager._count_image_files
    counting = False

    def count_with_phase(*args, **kwargs):
        nonlocal counting
        counting = True
        return real_count(*args, **kwargs)

    monkeypatch.setattr(manager, "_count_image_files", count_with_phase)

    with pytest.raises(DatasetVersionCancelled):
        manager.create_version(
            "cancelled",
            images_dir=str(images),
            labels_dir=str(labels),
            should_cancel=lambda: counting,
        )

    assert manager.versions == {}
    assert not manager.metadata_file.exists()
    assert not list(manager.store.snapshot_root.iterdir())


def test_semantic_restore_cancellation_leaves_targets_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data.dataset_versioning import (
        DatasetVersionCancelled,
        DatasetVersionManager,
    )

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )
    target_images = tmp_path / "target_images"
    target_labels = tmp_path / "target_labels"
    target_images.mkdir()
    target_labels.mkdir()
    current_image = target_images / "current.jpg"
    current_label = target_labels / "current.txt"
    current_image.write_bytes(b"current-image")
    current_label.write_text("current-label", encoding="utf-8")
    real_copy = manager.store._copy_snapshot_directory
    copying = False

    def copy_with_phase(*args, **kwargs):
        nonlocal copying
        copying = True
        return real_copy(*args, **kwargs)

    monkeypatch.setattr(manager.store, "_copy_snapshot_directory", copy_with_phase)

    with pytest.raises(DatasetVersionCancelled):
        manager.rollback_to_version(
            version.version_id,
            str(target_images),
            str(target_labels),
            backup_current=False,
            should_cancel=lambda: copying,
        )

    assert current_image.read_bytes() == b"current-image"
    assert current_label.read_text(encoding="utf-8") == "current-label"
    assert not list(tmp_path.glob(".target_images.restore_*"))
    assert not list(tmp_path.glob(".target_labels.restore_*"))


def test_semantic_tamper_rejection_leaves_both_targets_unchanged(tmp_path: Path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )
    (Path(version.snapshot_path) / "images" / "sample.jpg").write_bytes(b"tampered")
    target_images = tmp_path / "target_images"
    target_labels = tmp_path / "target_labels"
    target_images.mkdir()
    target_labels.mkdir()
    (target_images / "current.jpg").write_bytes(b"current-image")
    (target_labels / "current.txt").write_text("current-label", encoding="utf-8")

    success = manager.rollback_to_version(
        version.version_id,
        str(target_images),
        str(target_labels),
        backup_current=False,
    )

    assert success is False
    assert (target_images / "current.jpg").read_bytes() == b"current-image"
    assert (target_labels / "current.txt").read_text(encoding="utf-8") == "current-label"


def test_semantic_second_directory_swap_failure_restores_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import dataset_version_store as store_module
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )
    target_images = tmp_path / "target_images"
    target_labels = tmp_path / "target_labels"
    target_images.mkdir()
    target_labels.mkdir()
    (target_images / "current.jpg").write_bytes(b"current-image")
    (target_labels / "current.txt").write_text("current-label", encoding="utf-8")
    real_replace = store_module.os.replace

    def fail_label_install(source: object, destination: object) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if ".restore_" in source_path.name and destination_path == target_labels.resolve():
            raise OSError("simulated label swap failure")
        real_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", fail_label_install)
    success = manager.rollback_to_version(
        version.version_id,
        str(target_images),
        str(target_labels),
        backup_current=False,
    )

    assert success is False
    assert (target_images / "current.jpg").read_bytes() == b"current-image"
    assert (target_labels / "current.txt").read_text(encoding="utf-8") == "current-label"
    assert not (target_images / "sample.jpg").exists()
    assert not (target_labels / "sample.txt").exists()


def test_semantic_rollback_preserves_current_dataset_backup(tmp_path: Path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )
    (images / "sample.jpg").write_bytes(b"current-image")
    (labels / "sample.txt").write_text("current-label", encoding="utf-8")

    assert manager.rollback_to_version(version.version_id, backup_current=True) is True

    backup = Path(manager.last_rollback_result["backup_path"])
    assert backup.parent == manager.store.backup_root
    assert (backup / "images" / "sample.jpg").read_bytes() == b"current-image"
    assert (backup / "labels" / "sample.txt").read_text(encoding="utf-8") == "current-label"
    assert (images / "sample.jpg").read_bytes() == b"baseline-image"


def test_semantic_delete_metadata_failure_restores_snapshot_and_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images, labels = _semantic_source(tmp_path)
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
    )
    snapshot = Path(version.snapshot_path)

    def fail_metadata() -> None:
        raise OSError("simulated metadata failure")

    monkeypatch.setattr(manager, "_save_metadata", fail_metadata)

    assert manager.delete_version(version.version_id, delete_snapshot=True) is False
    assert version.version_id in manager.versions
    assert snapshot.is_dir()
