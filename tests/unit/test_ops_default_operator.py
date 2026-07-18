from types import SimpleNamespace

from yolov8.governance import ops_governance_facade_config
from yolov8.utils import ops_asset, ops_asset_ab, ops_model_release, ops_model_rollback, ops_policy
from yolov8.utils import ops_operator
from yolov8.utils.ops_feature_hub_asset_lifecycle import _build_ops_asset_lifecycle_records_core


class _Config:
    def __init__(self, values):
        self._values = dict(values)
        self.saved = False

    def get(self, key, default=None):
        return self._values.get(key, default)

    def set(self, key, value):
        self._values[key] = value

    def save(self):
        self.saved = True


def _patch_default_operator(monkeypatch, value: str):
    monkeypatch.setattr(
        ops_operator,
        "get_config_manager",
        lambda: _Config({"ops.default_operator": value}),
    )


def test_ops_policy_approval_uses_configured_default_operator(monkeypatch):
    captured = {}
    _patch_default_operator(monkeypatch, "Policy Reviewer")
    monkeypatch.setattr(
        ops_policy,
        "_create_ops_policy_approval_from_preview_impl",
        lambda preview_id, **kwargs: captured.update(kwargs) or SimpleNamespace(preview_id=preview_id),
    )

    ops_policy.create_ops_policy_approval_from_preview("preview-001")

    assert captured["operator"] == "Policy Reviewer"


def test_model_ab_promotion_uses_configured_default_operator(monkeypatch):
    captured = {}
    _patch_default_operator(monkeypatch, "AB Reviewer")
    monkeypatch.setattr(
        ops_asset_ab,
        "_promote_model_ab_experiment",
        lambda experiment_id, **kwargs: captured.update(kwargs) or SimpleNamespace(experiment_id=experiment_id),
    )

    ops_asset_ab.promote_model_ab_experiment("experiment-001")

    assert captured["operator"] == "AB Reviewer"


def test_model_release_and_rollback_use_configured_default_operator(monkeypatch, tmp_path):
    _patch_default_operator(monkeypatch, "Release Reviewer")
    model_path = tmp_path / "weights" / "candidate.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"model")
    cfg = _Config({"prediction.model_path": "weights/current.pt"})

    release = ops_model_release.publish_model_gray_release(
        model_path,
        config=cfg,
        project_root=tmp_path,
    )
    rolled_back = ops_model_rollback.rollback_latest_gray_release(
        config=cfg,
        project_root=tmp_path,
    )

    assert release.operator == "Release Reviewer"
    assert release.approved_by == "Release Reviewer"
    assert rolled_back.rollback_operator == "Release Reviewer"
    assert cfg.get("prediction.model_path") == "weights/current.pt"


def test_ops_governance_config_facade_uses_configured_default_operator(monkeypatch):
    captured = {}
    _patch_default_operator(monkeypatch, "Governance Reviewer")
    monkeypatch.setattr(
        ops_governance_facade_config,
        "_approve_ops_config_change_approval_impl",
        lambda approval_id, **kwargs: captured.update(kwargs) or SimpleNamespace(approval_id=approval_id),
    )

    ops_governance_facade_config.approve_ops_config_change_approval("approval-001")

    assert captured["operator"] == "Governance Reviewer"


def test_ops_asset_lifecycle_owner_uses_configured_default_operator(monkeypatch, tmp_path):
    _patch_default_operator(monkeypatch, "Asset Owner")
    monkeypatch.setattr(
        ops_asset,
        "_build_ops_asset_lifecycle_records_from_sources",
        lambda **kwargs: [
            {
                "asset_id": "asset-001",
                "asset_type": "model",
                "asset_key": "weights/candidate.pt",
                "asset_name": "candidate.pt",
            }
        ],
    )

    records = _build_ops_asset_lifecycle_records_core(project_root=tmp_path)

    assert records[0].owner == "Asset Owner"
