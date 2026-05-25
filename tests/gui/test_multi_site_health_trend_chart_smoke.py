from types import SimpleNamespace

from yolov8.gui.widgets import multi_site_health_trend_page as page_module


def test_multi_site_health_trend_page_populates_charts_and_rankings(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", site_name="一号站点", group_name="华东", enabled=True)],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东"])
    monkeypatch.setattr(
        page_module,
        "generate_multi_site_health_trend_report",
        lambda **kwargs: SimpleNamespace(
            report_id="health_001",
            generated_at="2026-04-22 10:00:00",
            period_days=kwargs.get("period_days", 7),
            site_filter=kwargs.get("site_id", ""),
            point_count=2,
            markdown_path=str(tmp_path / "health.md"),
            json_path=str(tmp_path / "health.json"),
            risk_trend=[("2026-04-21", 18.0), ("2026-04-22", 26.5)],
            alert_trend=[("2026-04-21", 1), ("2026-04-22", 4)],
            top_risk_sites=[{"site_name": "一号站点", "group_name": "华东", "risk_score": 26.5, "alert_total": 4}],
            alert_peak_days=[{"date_label": "2026-04-22", "alert_total": 4}],
            alert_calendar=[
                {"date_label": "2026-04-21", "alert_total": 1, "risk_score": 18.0},
                {"date_label": "2026-04-22", "alert_total": 4, "risk_score": 26.5},
            ],
            points=[
                SimpleNamespace(date_label="2026-04-21", site_name="一号站点", group_name="华东", risk_score=18.0, risk_level="中", open_ticket_total=1, alert_total=1, latest_stability_status="稳定"),
                SimpleNamespace(date_label="2026-04-22", site_name="一号站点", group_name="华东", risk_score=26.5, risk_level="中", open_ticket_total=2, alert_total=4, latest_stability_status="波动"),
            ],
        ),
    )

    page = page_module.MultiSiteHealthTrendPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._risk_chart._series == [("2026-04-21", 18.0), ("2026-04-22", 26.5)]
    assert page._alert_chart._series == [("2026-04-21", 1.0), ("2026-04-22", 4.0)]
    assert page._ranking_table.rowCount() == 1
    assert page._calendar_table.rowCount() >= 1
    assert "当前告警峰值日" in page._detail_text.toPlainText()
