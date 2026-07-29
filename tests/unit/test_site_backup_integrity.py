import json
import os
from pathlib import Path

import pytest

from yolov8.utils.common import artifact_bundle_transaction as transaction_module
from yolov8.utils.ops_feature_hub_constants import _CAMERA_POLICY_FILE
from yolov8.utils.ops_site_backup import (
    _backup_signature,
    _collect_backup_file_manifest,
    create_site_backup_package,
    preview_site_backup_restore,
    restore_site_backup_package,
    verify_site_backup_package,
)


def _write_manifest(directory: Path, payload: dict):
    (directory / "backup_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def test_new_site_backup_uses_sha256_manifest(tmp_path):
    (tmp_path / "config.yaml").write_text("api:\n  port: 8000\n", encoding="utf-8")

    record = create_site_backup_package(
        project_root=tmp_path,
        include_weights=False,
    )
    manifest = json.loads(Path(record.manifest_path).read_text(encoding="utf-8"))
    verification = verify_site_backup_package(record.backup_dir)

    assert manifest["hash_algorithm"] == "sha256"
    assert len(manifest["signature"]) == 64
    assert all(len(item["sha256"]) == 64 for item in manifest["files"])
    assert verification["ok"] is True
    assert verification["hash_algorithm"] == "sha256"


def test_site_backup_manifest_is_portable_and_zip_matches_package(tmp_path):
    (tmp_path / "config.yaml").write_text("api:\n  port: 8000\n", encoding="utf-8")
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "site.pt").write_bytes(b"weights")

    record = create_site_backup_package(project_root=tmp_path)
    manifest = json.loads(Path(record.manifest_path).read_text(encoding="utf-8"))

    assert manifest["config_path"] == "config.yaml"
    assert manifest["weights_dir"] == "weights"
    assert Path(record.config_path) == Path(record.backup_dir) / "config.yaml"
    assert Path(record.weights_dir) == Path(record.backup_dir) / "weights"


def test_site_backup_preview_detects_nested_non_pt_weight_artifacts(tmp_path):
    (tmp_path / "config.yaml").write_text("prediction: {}\n", encoding="utf-8")
    nested = tmp_path / "yolov8" / "weights" / "edge"
    nested.mkdir(parents=True)
    (nested / "model.onnx").write_bytes(b"onnx")

    record = create_site_backup_package(project_root=tmp_path)
    preview = preview_site_backup_restore(record.backup_dir, project_root=tmp_path)

    assert "weights" in preview.available_modules
    assert any("1" in item for item in preview.restorable_items)


def test_site_backup_rolls_back_package_when_index_publication_fails(
    tmp_path,
    monkeypatch,
):
    (tmp_path / "config.yaml").write_text("original", encoding="utf-8")
    real_replace = os.replace

    def fail_index_publication(source, destination):
        if Path(destination).name == "site_backup_index.json":
            raise OSError("simulated index publication failure")
        return real_replace(source, destination)

    monkeypatch.setattr(transaction_module.os, "replace", fail_index_publication)

    with pytest.raises(OSError, match="simulated index publication failure"):
        create_site_backup_package(project_root=tmp_path, include_weights=False)

    backup_root = tmp_path / "runs" / "site_backups"
    assert not list(backup_root.glob("site_backup_*"))
    assert not (tmp_path / "runs" / "ops_center" / "site_backup_index.json").exists()
    assert not (backup_root / ".site_backup_staging").exists()


def test_site_backup_rejects_changed_and_unregistered_files(tmp_path):
    (tmp_path / "config.yaml").write_text("original", encoding="utf-8")
    record = create_site_backup_package(
        project_root=tmp_path,
        include_weights=False,
    )
    backup_dir = Path(record.backup_dir)
    (backup_dir / "config.yaml").write_text("tampered", encoding="utf-8")
    (backup_dir / "unregistered.txt").write_text("extra", encoding="utf-8")

    verification = verify_site_backup_package(backup_dir)

    assert verification["ok"] is False
    assert any("文件哈希变化" in issue for issue in verification["issues"])
    assert any("未登记文件" in issue for issue in verification["issues"])


def test_site_backup_verifies_legacy_sha1_manifest(tmp_path):
    backup_dir = tmp_path / "legacy"
    backup_dir.mkdir()
    (backup_dir / "config.yaml").write_text("legacy", encoding="utf-8")
    files = _collect_backup_file_manifest(backup_dir, "sha1")
    signature = _backup_signature("legacy-backup", files, "sha1")
    _write_manifest(
        backup_dir,
        {
            "backup_id": "legacy-backup",
            "files": files,
            "signature": signature,
        },
    )

    verification = verify_site_backup_package(backup_dir)

    assert verification["ok"] is True
    assert verification["hash_algorithm"] == "sha1"


def test_site_backup_rejects_unknown_hash_algorithm(tmp_path):
    backup_dir = tmp_path / "unknown"
    backup_dir.mkdir()
    _write_manifest(
        backup_dir,
        {
            "backup_id": "unknown",
            "hash_algorithm": "md5",
            "files": [{"path": "config.yaml", "md5": "0" * 32}],
            "signature": "0" * 32,
        },
    )

    verification = verify_site_backup_package(backup_dir)

    assert verification["ok"] is False
    assert any("不支持的备份哈希算法" in issue for issue in verification["issues"])


def test_site_backup_rejects_unsigned_legacy_package(tmp_path):
    backup_dir = tmp_path / "unsigned"
    backup_dir.mkdir()
    _write_manifest(backup_dir, {"backup_id": "unsigned"})

    verification = verify_site_backup_package(backup_dir)

    assert verification["ok"] is False
    assert any("无法安全验证" in issue for issue in verification["issues"])


def test_site_restore_rolls_back_all_files_and_history_on_commit_failure(
    tmp_path,
    monkeypatch,
):
    ops_dir = tmp_path / "runs" / "ops_center"
    ops_dir.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    ops_path = ops_dir / _CAMERA_POLICY_FILE
    config_path.write_text("replacement", encoding="utf-8")
    ops_path.write_text('{"value": "replacement"}', encoding="utf-8")
    record = create_site_backup_package(project_root=tmp_path, include_weights=False)
    config_path.write_text("original", encoding="utf-8")
    ops_path.write_text('{"value": "original"}', encoding="utf-8")
    real_replace = os.replace

    def fail_ops_publication(source, destination):
        if Path(destination) == ops_path and ".site_restore_staging" in str(source):
            raise OSError("simulated ops restore failure")
        return real_replace(source, destination)

    monkeypatch.setattr(transaction_module.os, "replace", fail_ops_publication)

    with pytest.raises(OSError, match="simulated ops restore failure"):
        restore_site_backup_package(
            record.backup_dir,
            project_root=tmp_path,
            restore_modules=["config", "ops"],
        )

    assert config_path.read_text(encoding="utf-8") == "original"
    assert json.loads(ops_path.read_text(encoding="utf-8")) == {"value": "original"}
    assert not (ops_dir / "site_restore_history.json").exists()
    assert not (tmp_path / "runs" / ".site_restore_staging").exists()
    assert not list(tmp_path.rglob(".*.bundle-backup-*"))


def test_site_restore_rejects_unknown_or_empty_module_selection(tmp_path):
    (tmp_path / "config.yaml").write_text("original", encoding="utf-8")
    record = create_site_backup_package(project_root=tmp_path, include_weights=False)

    with pytest.raises(ValueError, match="unsupported site restore modules"):
        restore_site_backup_package(
            record.backup_dir,
            project_root=tmp_path,
            restore_modules=["unknown"],
        )
    with pytest.raises(ValueError, match="at least one site restore module"):
        restore_site_backup_package(
            record.backup_dir,
            project_root=tmp_path,
            restore_modules=[],
        )
