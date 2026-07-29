import sqlite3

import pytest

from yolov8.apps.audit_logger import AuditLogger
from yolov8.core.bi_stats_recorder import BIStatsRecorder


def test_audit_csv_export_rejects_non_allowlisted_table(tmp_path):
    db_path = tmp_path / "audit.db"
    audit = AuditLogger(db_path=str(db_path))
    try:
        with pytest.raises(ValueError, match="不支持导出的审计表"):
            audit.export_csv("alert_events; DROP TABLE alert_events; --", 0, 1)

        with sqlite3.connect(db_path) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        assert "alert_events" in tables
    finally:
        audit.close()


def test_audit_csv_export_accepts_every_declared_table(tmp_path):
    audit = AuditLogger(db_path=str(tmp_path / "audit.db"))
    try:
        for table in (
            "alert_events",
            "detection_stats",
            "ops_events",
            "protocol_ops",
        ):
            assert audit.export_csv(table, 0, 1) == ""
    finally:
        audit.close()


@pytest.mark.parametrize("method_name", ["query_alerts", "query_detections"])
def test_bi_queries_reject_unknown_granularity(tmp_path, method_name):
    recorder = BIStatsRecorder(str(tmp_path / "bi.db"))

    with pytest.raises(ValueError, match="granularity must be one of"):
        getattr(recorder, method_name)(granularity="minute; DROP TABLE detections")
