"""Shared pytest runtime isolation helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

TEST_RUNTIME_DIR = Path(tempfile.gettempdir()) / "yolov8_pytest_runtime"
TEST_CONFIG_DIR = Path(tempfile.gettempdir()) / "yolov8_test_configs"
TEST_CONFIG_PATH = TEST_RUNTIME_DIR / "config.yaml"
TEST_AUDIT_DB_PATH = TEST_RUNTIME_DIR / "audit.db"
TEST_EVENT_LOG_PATH = TEST_RUNTIME_DIR / "logs" / "events.jsonl"
TEST_LOG_DIR = TEST_RUNTIME_DIR / "logs"
TEST_LOG_PATH = TEST_LOG_DIR / "yolov8.log"
TEST_OUTPUT_ROOT = TEST_RUNTIME_DIR / "runs"
TEST_PREPROCESSING_CACHE = TEST_RUNTIME_DIR / "preprocessing_cache"
TEST_PYTEST_TEMP_ROOT = TEST_RUNTIME_DIR / "pytest_tmp"


def write_test_runtime_config() -> None:
    TEST_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    TEST_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    TEST_PYTEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    TEST_CONFIG_PATH.write_text(
        "\n".join(
            [
                "audit:",
                f"  db_path: '{TEST_AUDIT_DB_PATH.as_posix()}'",
                "event_bus:",
                f"  log_file: '{TEST_EVENT_LOG_PATH.as_posix()}'",
                "paths:",
                "  outputs:",
                f"    root: '{TEST_OUTPUT_ROOT.as_posix()}'",
                "logging:",
                "  file_output: false",
                "  enable_error_file: false",
                f"  log_dir: '{TEST_LOG_DIR.as_posix()}'",
                f"  file: '{TEST_LOG_PATH.as_posix()}'",
                "data_pipeline:",
                "  preprocessing_pipeline:",
                f"    cache_directory: '{TEST_PREPROCESSING_CACHE.as_posix()}'",
                "security:",
                "  trusted_model_dirs:",
                f"    - '{TEST_PYTEST_TEMP_ROOT.as_posix()}'",
                "ops:",
                "  default_operator: 系统",
                "",
            ]
        ),
        encoding="utf-8",
    )


def apply_test_runtime_environment(monkeypatch: Any | None = None) -> None:
    write_test_runtime_config()
    values = {
        "YOLOV8_CONFIG_PATH": str(TEST_CONFIG_PATH),
        "YOLOV8_CONFIG_DIR": str(TEST_CONFIG_DIR),
        "YOLO_EVENTBUS_LOG_FILE": str(TEST_EVENT_LOG_PATH),
        "PYTEST_DEBUG_TEMPROOT": str(TEST_PYTEST_TEMP_ROOT),
    }
    for key, value in values.items():
        if monkeypatch is None:
            os.environ[key] = value
        else:
            monkeypatch.setenv(key, value)
