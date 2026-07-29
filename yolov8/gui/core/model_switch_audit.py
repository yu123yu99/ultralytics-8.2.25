"""Audit helpers for GUI model switch operations."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4

from yolov8.apps.audit_logger import AuditLogger
from yolov8.utils.ops_operator import resolve_ops_operator

logger = logging.getLogger(__name__)

MODEL_SWITCH_EVENT_TYPE = "runtime_model_switch"
MODEL_SWITCH_STATUS_CONFIGURED = "configured"
MODEL_SWITCH_STATUS_FAILED = "failed"
MODEL_SWITCH_STATUS_INTERRUPTED = "interrupted"
MODEL_SWITCH_STATUS_REQUESTED = "requested"
MODEL_SWITCH_STATUS_SUCCEEDED = "succeeded"
MODEL_SWITCH_STATUS_UNCHANGED = "unchanged"
MODEL_SWITCH_STATUS_VALIDATION_REJECTED = "validation_rejected"


@dataclass(frozen=True)
class ModelSwitchAuditContext:
    operation_id: str
    requested_model: str
    previous_model: str = ""
    runtime_active: bool = False


@dataclass(frozen=True)
class ModelSwitchAuditRecord:
    operation_id: str
    status: str
    requested_model: str
    previous_model: str = ""
    restored_model: str = ""
    error: str = ""
    runtime_active: bool = False
    operator: str = ""
    source: str = "gui"

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def new_model_switch_operation_id() -> str:
    """Return a stable correlation identifier for one switch lifecycle."""

    return uuid4().hex


def record_model_switch_audit(
    *,
    operation_id: str,
    status: str,
    requested_model: str,
    previous_model: str = "",
    restored_model: str = "",
    error: str = "",
    runtime_active: bool = False,
    operator: str | None = None,
    audit_logger: Any | None = None,
) -> bool:
    """Append one model switch event without interrupting the GUI on failure."""

    try:
        record = ModelSwitchAuditRecord(
            operation_id=str(operation_id or "").strip() or new_model_switch_operation_id(),
            status=str(status or "").strip(),
            requested_model=str(requested_model or "").strip(),
            previous_model=str(previous_model or "").strip(),
            restored_model=str(restored_model or "").strip(),
            error=str(error or "").strip(),
            runtime_active=bool(runtime_active),
            operator=resolve_ops_operator(operator),
        )
        target = audit_logger or AuditLogger.instance()
        accepted = target.log_ops_event(MODEL_SWITCH_EVENT_TYPE, record.to_payload())
        if accepted is False:
            logger.warning("Model switch audit event was rejected: %s", operation_id)
            return False
        return True
    except Exception as exc:
        logger.warning("Failed to record model switch audit event: %s", exc, exc_info=True)
        return False


__all__ = [
    "MODEL_SWITCH_EVENT_TYPE",
    "MODEL_SWITCH_STATUS_CONFIGURED",
    "MODEL_SWITCH_STATUS_FAILED",
    "MODEL_SWITCH_STATUS_INTERRUPTED",
    "MODEL_SWITCH_STATUS_REQUESTED",
    "MODEL_SWITCH_STATUS_SUCCEEDED",
    "MODEL_SWITCH_STATUS_UNCHANGED",
    "MODEL_SWITCH_STATUS_VALIDATION_REJECTED",
    "ModelSwitchAuditContext",
    "ModelSwitchAuditRecord",
    "new_model_switch_operation_id",
    "record_model_switch_audit",
]
