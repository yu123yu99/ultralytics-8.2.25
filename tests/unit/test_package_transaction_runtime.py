from pathlib import Path

import pytest

from yolov8.deployment.package_transaction import (
    DeploymentPackageTransaction,
    PackageTransactionSettings,
)


def _settings():
    return PackageTransactionSettings(
        filesystem_retry_attempts=2,
        filesystem_retry_delay_seconds=0.0,
    )


@pytest.mark.parametrize(
    ("attempts", "delay"),
    [
        (0, 0.0),
        (True, 0.0),
        (1.5, 0.0),
        (1, -1.0),
        (1, True),
        (1, float("nan")),
        (1, float("inf")),
    ],
)
def test_transaction_settings_reject_invalid_values(attempts, delay):
    with pytest.raises(ValueError):
        PackageTransactionSettings(attempts, delay)


def test_transaction_rejects_root_target(tmp_path):
    with pytest.raises(ValueError, match="target_path"):
        DeploymentPackageTransaction(Path(tmp_path.anchor), _settings())


def test_transaction_atomically_replaces_and_reuses_committed_target(tmp_path):
    target = tmp_path / "package"
    target.mkdir()
    (target / "version.txt").write_text("old", encoding="utf-8")
    transaction = DeploymentPackageTransaction(target, _settings())

    with transaction as staging:
        (staging / "version.txt").write_text("new", encoding="utf-8")
        committed = transaction.commit(
            lambda path: (
                path / "version.txt"
            ).read_text(encoding="utf-8") == "new"
            or (_ for _ in ()).throw(RuntimeError("not ready"))
        )
        assert committed == target
        assert transaction.commit() == target

    assert (target / "version.txt").read_text(encoding="utf-8") == "new"
    assert not transaction.staging_path.exists()
    assert not list(tmp_path.glob(".package.backup-*"))


def test_transaction_restores_previous_target_when_readiness_fails(tmp_path):
    target = tmp_path / "package"
    target.mkdir()
    (target / "version.txt").write_text("old", encoding="utf-8")
    transaction = DeploymentPackageTransaction(target, _settings())

    with pytest.raises(RuntimeError, match="not ready"):
        with transaction as staging:
            (staging / "version.txt").write_text("new", encoding="utf-8")
            transaction.commit(
                lambda _path: (_ for _ in ()).throw(RuntimeError("not ready"))
            )

    assert (target / "version.txt").read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob(".package.backup-*"))


def test_failed_staging_move_does_not_delete_concurrent_target(
    monkeypatch,
    tmp_path,
):
    target = tmp_path / "package"
    transaction = DeploymentPackageTransaction(target, _settings())
    original_replace = Path.replace

    with pytest.raises(PermissionError, match="simulated race"):
        with transaction as staging:
            (staging / "model.pt").write_bytes(b"staged")

            def replace(path, destination):
                if path == staging:
                    target.mkdir(exist_ok=True)
                    owner = target / "owner.txt"
                    if not owner.exists():
                        owner.write_text("other", encoding="utf-8")
                    raise PermissionError("simulated race")
                return original_replace(path, destination)

            monkeypatch.setattr(Path, "replace", replace)
            transaction.commit()

    assert (target / "owner.txt").read_text(encoding="utf-8") == "other"


def test_repeated_commit_detects_external_target_removal(tmp_path):
    target = tmp_path / "package"
    transaction = DeploymentPackageTransaction(target, _settings())
    with transaction as staging:
        (staging / "model.pt").write_bytes(b"model")
        transaction.commit()
        (target / "model.pt").unlink()
        target.rmdir()
        with pytest.raises(RuntimeError, match="no longer exists"):
            transaction.commit()
