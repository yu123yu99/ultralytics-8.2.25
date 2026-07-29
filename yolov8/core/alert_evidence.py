#!/usr/bin/env python3
"""Correlate alerts, audit rows, evidence clips, and notifications."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

from yolov8.core.audit_logger import AlertLogRecord, AuditLogger

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertEvidenceContext:
    rule_id: str
    rule_name: str
    triggered_at: float
    matched_count: int
    matched_classes: tuple[str, ...]
    actions_executed: tuple[str, ...]
    camera_id: int
    evidence_requested: bool


class AlertEvidenceCoordinator:
    """Provide one exact evidence lifecycle for every accepted alert."""

    def __init__(
        self,
        *,
        cfg: Any = None,
        audit_logger: Optional[Any] = None,
        clipper_resolver: Optional[Callable[[int], Any]] = None,
        notification_hub: Optional[Any] = None,
        nvr_enabled: bool = False,
    ) -> None:
        self._cfg = cfg
        self._audit_logger = (
            audit_logger if audit_logger is not None else AuditLogger.instance(cfg=cfg)
        )
        self._clipper_resolver = clipper_resolver
        self._notification_hub = notification_hub
        self._nvr_enabled = bool(nvr_enabled)
        self._config_lock = threading.Lock()

    def configure(
        self,
        *,
        nvr_enabled: Optional[bool] = None,
        clipper_resolver: Optional[Callable[[int], Any]] = None,
        notification_hub: Optional[Any] = None,
    ) -> None:
        with self._config_lock:
            if nvr_enabled is not None:
                self._nvr_enabled = bool(nvr_enabled)
            if clipper_resolver is not None:
                self._clipper_resolver = clipper_resolver
            if notification_hub is not None:
                self._notification_hub = notification_hub

    def submit(self, event: Any) -> bool:
        """Queue an alert row and continue its evidence flow after commit."""
        with self._config_lock:
            nvr_enabled = self._nvr_enabled
            resolver = self._clipper_resolver
        context = AlertEvidenceContext(
            rule_id=str(event.rule_id),
            rule_name=str(event.rule_name),
            triggered_at=float(event.triggered_at),
            matched_count=int(event.matched_count),
            matched_classes=tuple(str(item) for item in event.matched_classes),
            actions_executed=tuple(str(item) for item in event.actions_executed),
            camera_id=int(getattr(event, "cam_id", 0)),
            evidence_requested=nvr_enabled,
        )
        record = AlertLogRecord(
            rule_id=context.rule_id,
            rule_name=context.rule_name,
            triggered_at=context.triggered_at,
            matched_count=context.matched_count,
            matched_classes=json.dumps(
                context.matched_classes,
                ensure_ascii=False,
            ),
            actions_executed=json.dumps(
                context.actions_executed,
                ensure_ascii=False,
            ),
            camera_id=context.camera_id,
            clip_status="pending" if nvr_enabled else "disabled",
        )
        accepted = self._audit_logger.log_alert(
            record,
            on_persisted=lambda alert_id, _record: self._on_persisted(
                alert_id,
                context,
                resolver,
            ),
            on_failed=lambda _record, error: self._on_audit_failed(
                context,
                error,
            ),
        )
        if not accepted:
            logger.error(
                "Alert evidence audit enqueue failed: rule=%s camera=%s",
                context.rule_id,
                context.camera_id,
            )
            self._notify(context, "Audit persistence failed")
        return bool(accepted)

    def _on_persisted(
        self,
        alert_id: int,
        context: AlertEvidenceContext,
        resolver: Optional[Callable[[int], Any]],
    ) -> None:
        if not context.evidence_requested:
            self._notify(context, None)
            return

        try:
            clipper = resolver(context.camera_id) if resolver else self._default_clipper()
            if clipper is None:
                raise RuntimeError(
                    f"No NVR clipper is registered for camera {context.camera_id}"
                )
            clipper.trigger_clip(
                alert_db_id=alert_id,
                rule_id=context.rule_id,
                rule_name=context.rule_name,
                triggered_at=context.triggered_at,
                on_done=lambda persisted_id, path: self._on_clip_ready(
                    persisted_id,
                    path,
                    context,
                ),
                on_error=lambda persisted_id, error: self._on_clip_failed(
                    persisted_id,
                    error,
                    context,
                ),
            )
        except Exception as exc:
            self._on_clip_failed(alert_id, str(exc), context)

    def _on_clip_ready(
        self,
        alert_id: int,
        clip_path: str,
        context: AlertEvidenceContext,
    ) -> None:
        if not self._audit_logger.patch_clip_path(alert_id, clip_path):
            error = f"Evidence clip path persistence failed: {clip_path}"
            logger.error("%s for alert %s", error, alert_id)
            if not self._audit_logger.patch_clip_error(alert_id, error):
                logger.error(
                    "Evidence failure status could not be patched for alert %s",
                    alert_id,
                )
            self._notify(context, error)
            return
        self._notify(context, clip_path)

    def _on_clip_failed(
        self,
        alert_id: Optional[int],
        error: str,
        context: AlertEvidenceContext,
    ) -> None:
        if alert_id is not None:
            if not self._audit_logger.patch_clip_error(alert_id, error):
                logger.error(
                    "Evidence error could not be patched for alert %s",
                    alert_id,
                )
        self._notify(context, f"Evidence generation failed: {error}")

    def _on_audit_failed(
        self,
        context: AlertEvidenceContext,
        error: str,
    ) -> None:
        message = f"Audit persistence failed: {error}"
        logger.error(
            "%s (rule=%s camera=%s)",
            message,
            context.rule_id,
            context.camera_id,
        )
        self._notify(context, message)

    def _notify(
        self,
        context: AlertEvidenceContext,
        clip_path: Optional[str],
    ) -> None:
        try:
            hub = self._notification_hub or self._default_notification_hub()
            hub.send(
                rule_id=context.rule_id,
                throttle_key=f"{context.rule_id}:camera:{context.camera_id}",
                rule_name=context.rule_name,
                triggered_at=datetime.fromtimestamp(context.triggered_at).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                matched_classes=", ".join(context.matched_classes),
                clip_path=clip_path or "No evidence clip",
            )
        except Exception as exc:
            logger.debug("Alert notification failed: %s", exc, exc_info=True)

    def _default_clipper(self):
        from yolov8.core.nvr_clipper import NVRClipper

        return NVRClipper.instance_from_config(self._cfg)

    def _default_notification_hub(self):
        from yolov8.core.notification_hub import NotificationHub

        return NotificationHub.instance(self._cfg)


__all__ = ["AlertEvidenceContext", "AlertEvidenceCoordinator"]
