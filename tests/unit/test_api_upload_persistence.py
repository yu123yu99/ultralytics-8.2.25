from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from yolov8.api import upload_persistence
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)
EXPECTED_UPLOAD_CONFIG = {
    "max_requests": 100,
    "time_window": 60.0,
    "rate_limit_max_clients": 10000,
    "max_concurrent_requests": 4,
    "max_queue_requests": 10,
    "reload": False,
    "oom_memory_threshold_gb": 1.0,
    "alert_history_max_limit": 2000,
    "max_detection_upload_bytes": 52428800,
    "detection_upload_chunk_bytes": 1048576,
    "max_detection_batch_files": 16,
    "max_model_upload_bytes": 524288000,
    "model_upload_chunk_bytes": 1048576,
    "stream_client_id_prefix": "client",
    "max_stream_frame_bytes": 10485760,
    "stream_image_size": 640,
    "stream_idle_timeout_sec": 30.0,
    "stream_shutdown_timeout_sec": 5.0,
    "auxiliary_shutdown_timeout_sec": 5.0,
    "allowed_result_export_formats": [
        "json",
        "csv",
        "excel",
        "xml",
        "yolo",
    ],
    "max_export_results": 10000,
    "max_export_text_length": 4096,
    "system_status_cpu_interval_sec": 0.0,
    "system_status_max_cpu_interval_sec": 1.0,
    "system_status_disk_path": ".",
    "max_thread_id_length": 256,
    "max_api_key_id_length": 128,
    "max_api_key_permissions": 16,
    "max_api_key_expiration_sec": 31536000,
    "bootstrap_key_id": "default",
    "bootstrap_key_env": "YOLOV8_API_KEY",
    "bootstrap_key_permissions": ["*"],
    "bootstrap_key_min_length": 32,
    "allow_ephemeral_bootstrap_key": True,
    "allowed_api_key_permissions": [
        "read",
        "detect",
        "admin",
        "*",
    ],
    "allowed_clip_extensions": [
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
    ],
    "allowed_model_extensions": [
        ".pt",
        ".onnx",
        ".engine",
        ".torchscript",
        ".tflite",
        ".pb",
        ".xml",
        ".bin",
    ],
}


def test_upload_configuration_is_synchronized() -> None:
    for path in CONFIG_PATHS:
        api = yaml.safe_load(path.read_text(encoding="utf-8"))["api"]
        assert {
            key: api.get(key) for key in EXPECTED_UPLOAD_CONFIG
        } == EXPECTED_UPLOAD_CONFIG, path


def test_temporary_upload_creation_retries_transient_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    real_mkstemp = upload_persistence.tempfile.mkstemp
    attempts = 0

    def transient_mkstemp(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated temporary creation conflict")
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(
        upload_persistence.tempfile,
        "mkstemp",
        transient_mkstemp,
    )

    temporary = upload_persistence.create_temporary_upload(
        prefix=".upload.",
        suffix=".tmp",
        retry_settings=FilesystemRetrySettings(2, 0),
        directory=tmp_path,
    )

    assert attempts == 2
    assert temporary.is_file()
    assert upload_persistence.remove_temporary_upload(
        temporary,
        FilesystemRetrySettings(2, 0),
        logging.getLogger("test.upload.cleanup"),
        label="test",
    )
    assert not temporary.exists()


def test_close_failure_retries_cleanup_without_masking_primary_error(
    tmp_path,
    monkeypatch,
) -> None:
    real_close = upload_persistence.os.close
    real_mkstemp = upload_persistence.tempfile.mkstemp
    real_unlink = Path.unlink
    created_paths = []
    cleanup_attempts = 0

    def close_then_fail(descriptor):
        real_close(descriptor)
        raise RuntimeError("simulated close failure")

    def track_mkstemp(*args, **kwargs):
        descriptor, name = real_mkstemp(*args, **kwargs)
        created_paths.append(Path(name))
        return descriptor, name

    def transient_unlink(self, *args, **kwargs):
        nonlocal cleanup_attempts
        if self in created_paths:
            cleanup_attempts += 1
            if cleanup_attempts == 1:
                raise PermissionError("simulated cleanup conflict")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(upload_persistence.tempfile, "mkstemp", track_mkstemp)
    monkeypatch.setattr(upload_persistence.os, "close", close_then_fail)
    monkeypatch.setattr(Path, "unlink", transient_unlink)

    with pytest.raises(RuntimeError, match="simulated close failure"):
        upload_persistence.create_temporary_upload(
            prefix=".upload.",
            suffix=".tmp",
            retry_settings=FilesystemRetrySettings(2, 0),
            directory=tmp_path,
        )

    assert cleanup_attempts == 2
    assert created_paths
    assert all(not path.exists() for path in created_paths)
