from yolov8.gui.widgets import security_hub_page as security_hub_page_module


def test_security_hub_page_uses_extracted_helpers_and_sections(qtbot):
    page = security_hub_page_module.SecurityHubPage()
    qtbot.addWidget(page)

    assert page is not None
    assert security_hub_page_module._ScanThread.__module__.endswith(
        "security_hub_page_helpers"
    )
    assert page._build_ui.__module__.endswith("security_hub_page_sections")
    assert page._build_audit_tab.__module__.endswith("security_hub_page_sections")
    assert page._build_scan_tab.__module__.endswith("security_hub_page_sections")
    assert page._build_report_tab.__module__.endswith("security_hub_page_sections")
    assert page._tabs.count() == 3


def test_security_hub_page_scan_done_updates_summary_and_table(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        security_hub_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = security_hub_page_module.SecurityHubPage()
    qtbot.addWidget(page)

    page._on_scan_done(
        {
            "health_score": 82,
            "verified_logic_chains": 12,
            "vulnerabilities": [
                {"id": "V-1", "type": "cycle", "nodes": ["A", "B"], "severity": "High"}
            ],
        }
    )

    assert page._scan_score_lbl.text() == "健康分数: 82"
    assert page._vuln_table.rowCount() == 1
    assert page._vuln_table.item(0, 0).text() == "V-1"
    assert page._vuln_table.item(0, 3).text() == "高危"
    assert notifications[-1] == ("扫描完成 | 分数=82 | 漏洞=1", "OK")


def test_security_hub_page_report_generation_writes_summary(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        security_hub_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _FakeScanner:
        @staticmethod
        def get_resilience_report():
            return {
                "health_score": 95,
                "verified_logic_chains": 18,
                "vulnerabilities": [{"id": "V-9", "severity": "Low", "type": "drift", "nodes": ["x"]}],
            }

    class _FakeAuditEngine:
        def get_history(self, limit=500):
            return [
                {"result": "ok"},
                {"result": "blocked"},
            ]

    import sys
    import types

    fake_scanner_module = types.SimpleNamespace(logic_scanner=_FakeScanner())
    fake_audit_module = types.SimpleNamespace(AuditEngine=_FakeAuditEngine)
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.security.logic_vulnerability_scanner",
        fake_scanner_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.security.audit_engine",
        fake_audit_module,
    )

    page = security_hub_page_module.SecurityHubPage()
    qtbot.addWidget(page)

    page._on_gen_report()

    text = page._report_display.toPlainText()
    assert "YOLOv8 安全报告" in text
    assert "AI 逻辑健康分数:        95 / 100" in text
    assert "近期审计记录:           2" in text
    assert notifications[-1] == ("安全报告已生成", "OK")
