from __future__ import annotations

import sys
from types import SimpleNamespace

from yolov8.utils.system import ultralytics_runtime_policy as policy


class _Config:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def get(self, key, default=None):
        if key == "auto_setup.auto_install_edge_deps":
            return self.enabled
        return default


def test_runtime_policy_disables_ultralytics_autoinstall_by_default(
    monkeypatch,
) -> None:
    utils_module = SimpleNamespace(AUTOINSTALL=True)
    checks_module = SimpleNamespace(AUTOINSTALL=True)
    monkeypatch.delenv(policy.ULTRALYTICS_AUTOINSTALL_ENV, raising=False)
    monkeypatch.setattr(policy, "_MANAGED_ENVIRONMENT", False)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", utils_module)
    monkeypatch.setitem(sys.modules, "ultralytics.utils.checks", checks_module)

    enabled = policy.configure_ultralytics_runtime_policy(_Config(False))

    assert enabled is False
    assert policy.os.environ[policy.ULTRALYTICS_AUTOINSTALL_ENV] == "false"
    assert utils_module.AUTOINSTALL is False
    assert checks_module.AUTOINSTALL is False


def test_runtime_policy_respects_explicit_environment_override(monkeypatch) -> None:
    monkeypatch.setenv(policy.ULTRALYTICS_AUTOINSTALL_ENV, "true")
    monkeypatch.setattr(policy, "_MANAGED_ENVIRONMENT", False)

    enabled = policy.configure_ultralytics_runtime_policy(_Config(False))

    assert enabled is True
    assert policy.os.environ[policy.ULTRALYTICS_AUTOINSTALL_ENV] == "true"


def test_runtime_policy_tracks_config_changes_for_managed_environment(
    monkeypatch,
) -> None:
    monkeypatch.delenv(policy.ULTRALYTICS_AUTOINSTALL_ENV, raising=False)
    monkeypatch.setattr(policy, "_MANAGED_ENVIRONMENT", False)

    assert policy.configure_ultralytics_runtime_policy(_Config(False)) is False
    assert policy.configure_ultralytics_runtime_policy(_Config(True)) is True
    assert policy.os.environ[policy.ULTRALYTICS_AUTOINSTALL_ENV] == "true"
