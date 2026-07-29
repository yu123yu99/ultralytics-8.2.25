from types import SimpleNamespace

from yolov8.utils import ops_policy_reporting as reporting


def test_digest_payloads_preserve_all_site_ids_when_names_are_incomplete(tmp_path, monkeypatch):
    report = reporting.OpsPolicyDigestReport(
        report_id="digest_001",
        generated_at="2026-07-19 10:00:00",
        period_type="daily",
        period_label="策略命中日报",
        start_at="2026-07-19 00:00:00",
        end_at="2026-07-19 23:59:59",
        auto_delivered=True,
        delivery_site_ids=["site_a", "site_b"],
        delivery_site_names=["一号站点"],
        delivery_message_types=["overview"],
    )
    monkeypatch.setattr(
        reporting,
        "_list_policy_registry_sites",
        lambda **kwargs: [SimpleNamespace(site_id="site_b", site_name="二号站点")],
    )
    monkeypatch.setattr(reporting, "_list_policy_orchestration_runs", lambda **kwargs: [])
    monkeypatch.setattr(reporting, "_list_policy_rollbacks", lambda **kwargs: [])

    payloads = reporting._build_ops_policy_digest_inbox_payloads(tmp_path, report)

    assert [item["site_id"] for item in payloads] == ["site_a", "site_b"]
    assert [item["site_name"] for item in payloads] == ["一号站点", "二号站点"]
    assert all(item["source_type"] == "策略命中报告" for item in payloads)
