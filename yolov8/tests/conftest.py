"""Shared configuration for legacy tests under yolov8/tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
tests_root = project_root / "tests"
if str(tests_root) not in sys.path:
    sys.path.insert(0, str(tests_root))

from runtime_isolation import apply_test_runtime_environment  # noqa: E402
from runtime_safety import apply_runtime_safety_gates  # noqa: E402

apply_test_runtime_environment()


@pytest.fixture(autouse=True)
def _mock_env_vars(monkeypatch):
    apply_test_runtime_environment(monkeypatch)


def pytest_collection_modifyitems(items):
    apply_runtime_safety_gates(items)
