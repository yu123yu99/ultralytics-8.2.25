"""Generate source-backed daily workflow reports and submit notifications."""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from yolov8.apps.notification_delivery import (
    NotificationDeliveryState,
    dispatch_notification,
    notification_attempt_sort_key,
)
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.workflow_reporter_config import load_workflow_reporter_settings


logger = get_logger(__name__)


class WorkflowReporter:
    """Aggregate audit events into a daily report and notify configured channels."""

    def __init__(
        self,
        output_dir: str | None = None,
        *,
        cfg: Any = None,
        notification_hub: Any = None,
        today_provider: Callable[[], datetime.date] | None = None,
    ) -> None:
        self._settings = load_workflow_reporter_settings(cfg)
        self._cfg = cfg
        resolved_output = output_dir if output_dir is not None else self._settings.output_dir
        if not isinstance(resolved_output, str) or not resolved_output.strip():
            raise ValueError("output_dir must be a non-empty path")
        self.output_dir = Path(resolved_output.strip())
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._notification_hub = notification_hub
        self._today_provider = today_provider or datetime.date.today
        self._write_lock = threading.Lock()
        self._last_summary: dict[str, Any] | None = None
        self._last_notification_submitted = False
        self._last_notification_state = NotificationDeliveryState()
        self._last_report_path: Path | None = None
        self._notification_states_by_report: dict[
            Path,
            NotificationDeliveryState,
        ] = {}

    @staticmethod
    def _normalize_payload(event: Mapping[str, Any]) -> dict[str, Any]:
        payload = event.get("payload", {})
        return dict(payload) if isinstance(payload, Mapping) else {}

    @staticmethod
    def _event_timestamp(event: Mapping[str, Any]) -> str:
        return str(event.get("timestamp", "") or "")

    def _load_events_for_day(self, audit_log_path: str | Path, day: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        with Path(audit_log_path).open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                stripped_line = line.strip()
                if not stripped_line:
                    continue
                try:
                    event = json.loads(stripped_line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed audit log line %s: %s", line_no, exc)
                    continue
                if not isinstance(event, dict):
                    logger.warning(
                        "Skipping malformed audit log line %s: event is not an object",
                        line_no,
                    )
                    continue
                if self._event_timestamp(event).startswith(day):
                    events.append(event)
        return events

    @staticmethod
    def _markdown_cell(value: Any) -> str:
        return str(value).replace("|", "/").replace("\r", " ").replace("\n", " ")

    @staticmethod
    def _event_status(event: Mapping[str, Any]) -> str:
        payload = WorkflowReporter._normalize_payload(event)
        value = payload.get("severity", payload.get("status", payload.get("result", "INFO")))
        return str(value or "INFO").upper()

    def _build_summary(self, day: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        topics = Counter(str(event.get("topic", "UNKNOWN") or "UNKNOWN") for event in events)
        critical_count = sum(self._event_status(event) == "CRITICAL" for event in events)
        vlm_count = int(topics.get("VLM_ANALYSIS", 0))
        return {
            "day": day,
            "total_events": len(events),
            "vlm_invocations": vlm_count,
            "critical_alerts": critical_count,
            "topic_counts": dict(sorted(topics.items())),
        }

    @staticmethod
    def _recommendations(summary: Mapping[str, Any]) -> list[str]:
        recommendations: list[str] = []
        critical_count = int(summary["critical_alerts"])
        vlm_count = int(summary["vlm_invocations"])
        if critical_count:
            recommendations.append(f"优先复核 {critical_count} 条严重告警及其关联证据。")
        else:
            recommendations.append("当日未记录严重告警，继续保持现有巡检节奏。")
        if vlm_count:
            recommendations.append(f"抽查 {vlm_count} 次 VLM 分析的结论与原始画面一致性。")
        else:
            recommendations.append("当日未触发 VLM 分析，无需安排相关复核。")
        return recommendations

    def _render_report(
        self,
        summary: Mapping[str, Any],
        events: list[dict[str, Any]],
    ) -> str:
        lines = [
            f"# YOLOv8 每日运营洞察报告 ({summary['day']})",
            "",
            "## 核心统计",
            f"- 审计事件总数: {summary['total_events']}",
            f"- VLM 分析触发: {summary['vlm_invocations']}",
            f"- 严重告警: {summary['critical_alerts']}",
            "",
            "## 主题分布",
        ]
        for topic, count in summary["topic_counts"].items():
            lines.append(f"- {self._markdown_cell(topic)}: {count}")

        lines.extend(
            [
                "",
                "## 关键事件",
                "| 时间 | 事件类型 | 详情 | 状态 |",
                "|:---:|:---|:---|:---:|",
            ]
        )
        for event in events[: self._settings.max_event_rows]:
            timestamp = self._event_timestamp(event)
            time_text = timestamp.split("T")[-1][:8] if timestamp else "-"
            payload = self._normalize_payload(event)
            detail = payload.get("message", payload.get("msg", "-"))
            lines.append(
                "| {time} | {topic} | {detail} | {status} |".format(
                    time=self._markdown_cell(time_text),
                    topic=self._markdown_cell(event.get("topic", "UNKNOWN")),
                    detail=self._markdown_cell(detail),
                    status=self._markdown_cell(self._event_status(event)),
                )
            )

        lines.extend(["", "## 建议"])
        lines.extend(f"- {recommendation}" for recommendation in self._recommendations(summary))
        lines.extend(["", "---", "本报告由 YOLOv8 WorkflowReporter 根据审计日志自动生成。", ""])
        return "\n".join(lines)

    def _write_report(self, report_path: Path, content: str) -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=report_path.parent,
            prefix=f".{report_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary_path, report_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def generate_daily_report(self, audit_log_path: str | None = None) -> str | None:
        """Generate today's report; return ``None`` when no source events exist."""
        resolved_audit_path = Path(audit_log_path or self._settings.audit_log_path)
        if not resolved_audit_path.is_file():
            logger.warning("Audit log %s not found. Cannot generate report.", resolved_audit_path)
            return None

        day = self._today_provider().isoformat()
        try:
            events = self._load_events_for_day(resolved_audit_path, day)
        except Exception as exc:
            logger.error("Error reading audit log: %s", exc, exc_info=True)
            return None
        if not events:
            logger.info("No events found for today. Report generation skipped.")
            return None

        summary = self._build_summary(day, events)
        report_path = self.output_dir / f"{self._settings.filename_prefix}_{day}.md"
        try:
            with self._write_lock:
                self._write_report(report_path, self._render_report(summary, events))
        except Exception as exc:
            logger.error("Error writing workflow report: %s", exc, exc_info=True)
            return None

        with self._write_lock:
            self._last_summary = deepcopy(summary)
            self._last_report_path = report_path
        logger.info("Daily report generated: %s", report_path)
        self._push_to_notifiers(report_path, summary)
        return str(report_path)

    def _resolve_notification_hub(self) -> Any:
        if self._notification_hub is None:
            from yolov8.apps.notification_hub import NotificationHub

            self._notification_hub = NotificationHub.instance(self._cfg)
        return self._notification_hub

    def _push_to_notifiers(
        self,
        report_path: Path,
        summary: Mapping[str, Any] | None = None,
    ) -> bool:
        """Submit the report through NotificationHub when notifications are enabled."""
        if not report_path.is_file():
            raise FileNotFoundError(f"workflow report does not exist: {report_path}")
        report_path = report_path.resolve()
        summary = dict(summary or self._last_summary or {})
        with self._write_lock:
            self._last_summary = deepcopy(summary)
            self._last_report_path = report_path
        if not self._settings.notification_enabled:
            self._set_notification_state(
                report_path,
                NotificationDeliveryState(),
                summary=summary,
            )
            return False
        state = dispatch_notification(
            message=str(report_path.resolve()),
            notification_hub=self._notification_hub,
            notification_hub_factory=self._resolve_notification_hub,
            send_kwargs={
                "rule_id": self._settings.notification_rule_id,
                "force": self._settings.notification_force,
                "channels": self._settings.notification_channels,
                "rule_name": "每日运营洞察报告",
                "triggered_at": str(
                    summary.get("day", self._today_provider().isoformat())
                ),
                "matched_classes": (
                    f"事件 {summary.get('total_events', 0)} / "
                    f"严重告警 {summary.get('critical_alerts', 0)}"
                ),
                "clip_path": str(report_path.resolve()),
            },
            on_state_change=lambda value, report_summary=deepcopy(summary): self._set_notification_state(
                report_path,
                value,
                summary=report_summary,
            ),
        )
        if not state.dispatch_accepted:
            logger.warning("Workflow report notification was not submitted to any ready channel")
        return state.dispatch_accepted

    def _set_notification_state(
        self,
        report_path: Path,
        state: NotificationDeliveryState,
        *,
        summary: Mapping[str, Any] | None = None,
    ) -> None:
        with self._write_lock:
            report_key = report_path.resolve()
            current = self._notification_states_by_report.get(report_key)
            if (
                current is not None
                and notification_attempt_sort_key(current.attempt_started_at)
                > notification_attempt_sort_key(state.attempt_started_at)
            ):
                return
            self._notification_states_by_report[report_key] = state
            if (
                self._last_report_path is not None
                and self._last_report_path.resolve() == report_key
            ):
                self._last_notification_state = state
                self._last_notification_submitted = state.dispatch_accepted
            payload = {
                "report_path": str(report_key),
                "summary": deepcopy(dict(summary or {})),
                "notification_submitted": state.dispatch_accepted,
                "notification_pending": state.pending,
                "notification_sent": state.sent,
                "notification_channel_results": dict(state.channel_results),
                "notification_error": state.error,
                "notification_completed_at": state.completed_at,
                "notification_attempt_id": state.attempt_id,
                "notification_attempt_started_at": state.attempt_started_at,
            }
            state_path = report_path.with_name(
                report_path.name + self._settings.delivery_state_suffix
            )
            try:
                self._write_report(
                    state_path,
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                )
            except Exception as exc:
                logger.error(
                    "Workflow report delivery state persistence failed: %s",
                    exc,
                    exc_info=True,
                )

    def get_last_delivery_state(self) -> dict[str, Any]:
        with self._write_lock:
            state = self._last_notification_state
            return {
                "summary": deepcopy(self._last_summary),
                "notification_submitted": self._last_notification_submitted,
                "notification_pending": state.pending,
                "notification_sent": state.sent,
                "notification_channel_results": dict(state.channel_results),
                "notification_error": state.error,
                "notification_completed_at": state.completed_at,
                "notification_attempt_id": state.attempt_id,
                "notification_attempt_started_at": state.attempt_started_at,
            }


workflow_reporter = WorkflowReporter()


__all__ = ["WorkflowReporter", "workflow_reporter"]
