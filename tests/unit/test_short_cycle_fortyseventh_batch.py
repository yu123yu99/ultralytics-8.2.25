from __future__ import annotations

from yolov8.utils.ops_feature_hub import (
    list_multi_site_registry_sites,
    save_multi_site_registry_sites,
)
from yolov8.utils.ops_feature_hub_compat_paths import _multi_site_registry_path
from yolov8.utils.ops_feature_hub_compat_state import _write_list_payload
from yolov8.utils.ops_feature_hub_payloads import _coerce_ops_policy_rule


def test_ops_policy_rule_payload_parses_string_enabled():
    disabled = _coerce_ops_policy_rule(
        {
            "rule_id": "rule-disabled",
            "name": "disabled",
            "enabled": "false",
        }
    )
    enabled = _coerce_ops_policy_rule(
        {
            "rule_id": "rule-enabled",
            "name": "enabled",
            "enabled": "2",
        }
    )

    assert disabled is not None
    assert disabled.enabled is False
    assert enabled is not None
    assert enabled.enabled is True


def test_multi_site_registry_save_and_history_parse_string_enabled(tmp_path):
    site_disabled = tmp_path / "site-disabled"
    site_enabled = tmp_path / "site-enabled"
    site_disabled.mkdir()
    site_enabled.mkdir()

    saved = save_multi_site_registry_sites(
        [
            {
                "site_id": "site-disabled",
                "site_name": "disabled",
                "project_root": str(site_disabled),
                "enabled": "0.0",
            },
            {
                "site_id": "site-enabled",
                "site_name": "enabled",
                "project_root": str(site_enabled),
                "enabled": "yes",
            },
        ],
        project_root=tmp_path,
    )

    by_id = {item.site_id: item for item in saved}
    assert by_id["site-disabled"].enabled is False
    assert by_id["site-enabled"].enabled is True

    _write_list_payload(
        _multi_site_registry_path(tmp_path),
        "sites",
        [
            {
                "site_id": "history-disabled",
                "site_name": "history disabled",
                "project_root": str(site_disabled),
                "enabled": "false",
            },
            {
                "site_id": "history-enabled",
                "site_name": "history enabled",
                "project_root": str(site_enabled),
                "enabled": "1",
            },
        ],
    )

    all_sites = list_multi_site_registry_sites(project_root=tmp_path, enabled_only=False)
    enabled_sites = list_multi_site_registry_sites(project_root=tmp_path, enabled_only=True)

    assert {item.site_id: item.enabled for item in all_sites} == {
        "history-disabled": False,
        "history-enabled": True,
    }
    assert [item.site_id for item in enabled_sites] == ["history-enabled"]


def test_multisite_facade_normalizes_returned_string_enabled(monkeypatch, tmp_path):
    from yolov8.utils import ops_feature_hub_multisite_facade as facade

    monkeypatch.setattr(
        facade._ops_feature_hub_compat,
        "save_multi_site_registry_sites",
        lambda payloads, project_root=None: [
            {
                "site_id": "site-disabled",
                "site_name": "disabled",
                "project_root": str(tmp_path),
                "enabled": "off",
            }
        ],
    )

    saved = facade.save_multi_site_registry_sites(
        [
            {
                "site_id": "site-disabled",
                "site_name": "disabled",
                "project_root": str(tmp_path),
                "enabled": "off",
            }
        ],
        project_root=tmp_path,
    )

    assert saved[0].enabled is False
