import hashlib
import hmac
from pathlib import Path

import pytest
import yaml

from yolov8.core.security.consistency_guard import ConsistencyGuard
from yolov8.utils.system.config_schema import ClusterConfig


def test_consistency_guard_requires_configured_secret(monkeypatch):
    monkeypatch.delenv("YOLOV8_CLUSTER_SECRET", raising=False)
    guard = ConsistencyGuard()

    assert guard.get_governance_report()["configured"] is False
    with pytest.raises(RuntimeError, match="未配置集群一致性密钥"):
        guard.calculate_logic_fingerprint("v1", ["rule"])


def test_consistency_guard_reads_secret_from_environment(monkeypatch):
    monkeypatch.setenv("YOLOV8_CLUSTER_SECRET", "unit-test-strong-secret")
    guard = ConsistencyGuard()

    fingerprint = guard.calculate_logic_fingerprint("v1", ["rule-b", "rule-a"])
    expected = hmac.new(
        b"unit-test-strong-secret",
        b"v1_rule-arule-b",
        hashlib.sha256,
    ).hexdigest()

    assert fingerprint == expected
    assert guard.verify_cluster_integrity("node-2", expected) is True


@pytest.mark.parametrize(
    "placeholder",
    ["changeme", "cluster_secret", "secret", "yoloshow_2026"],
)
def test_consistency_guard_rejects_placeholder_secrets(placeholder):
    with pytest.raises(ValueError, match="示例占位符"):
        ConsistencyGuard(placeholder)


def test_all_configs_declare_consistency_secret_environment_name():
    root = Path(__file__).parents[2]
    paths = [
        root / "config.yaml",
        root / "config.example.yaml",
        root / "yolov8" / "config.yaml",
        root / "yolov8" / "config" / "default_config.yaml",
    ]

    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["cluster"]["consistency_secret_env"] == "YOLOV8_CLUSTER_SECRET"

    schema = ClusterConfig()
    assert schema.consistency_secret_env == "YOLOV8_CLUSTER_SECRET"
