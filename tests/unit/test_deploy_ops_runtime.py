from __future__ import annotations

import json
from pathlib import Path

from yolov8.gui.widgets import deploy_ops_runtime as module
from yolov8.gui.widgets.deploy_aux_runtime import DeployAuxJobRequest
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.ops_feature_hub_records_core import GateCheckResult


def _request(
    root: Path,
    kind: str,
    parameters: dict,
    suffix: str = "",
) -> DeployAuxJobRequest:
    request_dir = root / "requests" / f"{kind}{suffix}"
    request_dir.mkdir(parents=True)
    return DeployAuxJobRequest(kind, request_dir, root, parameters)


def _retry() -> FilesystemRetrySettings:
    return FilesystemRetrySettings(1, 0)


def _gate(allowed: bool) -> GateCheckResult:
    return GateCheckResult(
        check_id="gate-site-restore",
        action_type="site_restore",
        checked_at="2026-07-21 12:00:00",
        allowed=allowed,
        summary="allowed" if allowed else "blocked",
        report_path="gate.md",
        issues=[] if allowed else ["blocked by test gate"],
        suggestions=[],
    )


def test_site_backup_verify_and_preview_jobs_publish_real_artifacts(tmp_path):
    (tmp_path / "config.yaml").write_text("site: replacement\n", encoding="utf-8")
    backup_request = _request(
        tmp_path,
        "site_backup",
        {"include_weights": False, "note": "runtime test"},
    )

    staged = module.execute_deploy_ops_job(backup_request)
    record = module.publish_deploy_ops_result(backup_request, staged, _retry())

    assert Path(record.backup_dir).is_dir()
    assert Path(record.zip_path).is_file()
    index = json.loads(
        (tmp_path / "runs" / "ops_center" / "site_backup_index.json").read_text(
            encoding="utf-8"
        )
    )
    assert index["backups"][0]["backup_id"] == record.backup_id

    verify_request = _request(
        tmp_path,
        "site_verify",
        {"backup_dir": record.backup_dir},
    )
    verification = module.publish_deploy_ops_result(
        verify_request,
        module.execute_deploy_ops_job(verify_request),
        _retry(),
    )
    assert verification["ok"] is True

    preview_request = _request(
        tmp_path,
        "site_preview",
        {"backup_dir": record.backup_dir},
    )
    preview = module.publish_deploy_ops_result(
        preview_request,
        module.execute_deploy_ops_job(preview_request),
        _retry(),
    )
    assert preview.integrity_ok is True
    assert preview.available_modules == ["config"]


def test_site_restore_job_obeys_gate_and_restores_transactionally(
    tmp_path,
    monkeypatch,
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("site: replacement\n", encoding="utf-8")
    backup_request = _request(
        tmp_path,
        "site_backup",
        {"include_weights": False, "note": "restore test"},
    )
    record = module.publish_deploy_ops_result(
        backup_request,
        module.execute_deploy_ops_job(backup_request),
        _retry(),
    )
    config_path.write_text("site: original\n", encoding="utf-8")
    restore_request = _request(
        tmp_path,
        "site_restore",
        {"backup_dir": record.backup_dir, "restore_modules": ["config"]},
    )
    preflight = module.execute_deploy_ops_job(restore_request)

    monkeypatch.setattr(module, "run_operation_gate_check", lambda *_a, **_k: _gate(False))
    blocked = module.publish_deploy_ops_result(
        restore_request,
        preflight,
        _retry(),
    )
    assert blocked["status"] == "blocked"
    assert config_path.read_text(encoding="utf-8") == "site: original\n"

    monkeypatch.setattr(module, "run_operation_gate_check", lambda *_a, **_k: _gate(True))
    restored = module.publish_deploy_ops_result(
        restore_request,
        preflight,
        _retry(),
    )
    assert restored["status"] == "restored"
    assert config_path.read_text(encoding="utf-8") == "site: replacement\n"


def test_upgrade_assistant_job_publishes_report_outside_request(tmp_path):
    package = tmp_path / "runs" / "deployment_packages" / "formal"
    package.mkdir(parents=True)
    (package / "model.pt").write_bytes(b"model")
    (package / "manifest.json").write_text(
        json.dumps({"model": "model.pt"}),
        encoding="utf-8",
    )
    current_model = tmp_path / "current.pt"
    current_model.write_bytes(b"current")
    request = _request(
        tmp_path,
        "upgrade_assistant",
        {
            "package_dir": str(package),
            "current_model_path": str(current_model),
        },
    )

    staged = module.execute_deploy_ops_job(request)
    staged_report = Path(staged["report_path"])
    assert staged_report.is_relative_to(request.request_dir)
    result = module.publish_deploy_ops_result(request, staged, _retry())

    report_path = Path(result.report_path)
    assert report_path.is_file()
    assert report_path.is_relative_to(
        tmp_path / "runs" / "ops_center" / "deployment_upgrade_reports"
    )
    assert not staged_report.exists()
