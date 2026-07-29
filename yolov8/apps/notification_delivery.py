from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


logger = logging.getLogger(__name__)
_DEFAULT_PENDING_TIMEOUT_SEC = 120.0


@dataclass(frozen=True, slots=True)
class NotificationDeliveryState:
    """A transport-neutral snapshot of one notification attempt."""

    dispatch_accepted: bool = False
    pending: bool = False
    sent: bool = False
    channel_results: dict[str, bool | None] = field(default_factory=dict)
    error: str = ""
    completed_at: str = ""
    attempt_id: str = ""
    attempt_started_at: str = ""


@dataclass(frozen=True, slots=True)
class NotificationDeliveryPolicy:
    pending_timeout_sec: float

    @classmethod
    def from_config(cls, config: Any = None) -> "NotificationDeliveryPolicy":
        if config is None:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()
        try:
            raw_value = config.get(
                "notification.pending_timeout_sec",
                _DEFAULT_PENDING_TIMEOUT_SEC,
            )
        except TypeError:
            raw_value = config.get(
                "notification.pending_timeout_sec",
                default=_DEFAULT_PENDING_TIMEOUT_SEC,
            )
        if isinstance(raw_value, bool):
            raise ValueError("notification.pending_timeout_sec must be positive")
        try:
            timeout_sec = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "notification.pending_timeout_sec must be positive"
            ) from exc
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("notification.pending_timeout_sec must be positive")
        return cls(pending_timeout_sec=timeout_sec)


def _completed_at() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _attempt_started_at() -> str:
    now_ns = time.time_ns()
    seconds, nanoseconds = divmod(now_ns, 1_000_000_000)
    return time.strftime(
        "%Y-%m-%dT%H:%M:%S",
        time.localtime(seconds),
    ) + f".{nanoseconds:09d}"


def notification_attempt_sort_key(value: Any) -> str:
    """Normalize locally generated ISO timestamps for stable ordering."""
    text = str(value or "").strip()
    if len(text) > 10 and text[10] == " ":
        text = text[:10] + "T" + text[11:]
    return text


def _completion_state(
    results: Mapping[str, bool | None],
    *,
    attempt_id: str,
    attempt_started_at: str,
) -> NotificationDeliveryState:
    normalized = {
        str(name or "").strip().lower(): value if value is None else bool(value)
        for name, value in dict(results or {}).items()
        if str(name or "").strip()
    }
    enabled_results = [value for value in normalized.values() if value is not None]
    failed_channels = [name for name, value in normalized.items() if value is False]
    sent = bool(enabled_results) and not failed_channels
    error = str(getattr(results, "error", "") or "").strip()
    if not sent and not error:
        error = (
            f"通知通道发送失败：{', '.join(failed_channels)}"
            if failed_channels
            else "通知未返回有效通道结果"
        )
    return NotificationDeliveryState(
        dispatch_accepted=True,
        pending=False,
        sent=sent,
        channel_results=normalized,
        error=error,
        completed_at=_completed_at(),
        attempt_id=attempt_id,
        attempt_started_at=attempt_started_at,
    )


def _custom_sender_state(
    result: Any,
    *,
    attempt_id: str,
    attempt_started_at: str,
) -> NotificationDeliveryState:
    if isinstance(result, Mapping):
        return _completion_state(
            result,
            attempt_id=attempt_id,
            attempt_started_at=attempt_started_at,
        )
    sent = result is not False
    return NotificationDeliveryState(
        dispatch_accepted=sent,
        pending=False,
        sent=sent,
        channel_results={"custom": sent},
        error="" if sent else "自定义通知发送器明确返回失败",
        completed_at=_completed_at(),
        attempt_id=attempt_id,
        attempt_started_at=attempt_started_at,
    )


def apply_notification_delivery_state(
    record: Any,
    state: NotificationDeliveryState,
) -> bool:
    """Apply a non-stale delivery snapshot to records with standard fields."""
    current_started = notification_attempt_sort_key(
        getattr(record, "notification_attempt_started_at", "")
    )
    if current_started > notification_attempt_sort_key(state.attempt_started_at):
        return False
    values = {
        "notification_dispatch_accepted": state.dispatch_accepted,
        "notification_pending": state.pending,
        "notification_sent": state.sent,
        "notification_channel_results": dict(state.channel_results),
        "notification_error": state.error,
        "notification_completed_at": state.completed_at,
        "notification_attempt_id": state.attempt_id,
        "notification_attempt_started_at": state.attempt_started_at,
    }
    for name, value in values.items():
        if hasattr(record, name):
            setattr(record, name, value)
    return True


def dispatch_notification(
    *,
    message: str,
    send_kwargs: Mapping[str, Any],
    notification_hub: Any = None,
    notification_hub_factory: Callable[[], Any] | None = None,
    sender: Callable[[str], Any] | None = None,
    on_state_change: Callable[[NotificationDeliveryState], None] | None = None,
) -> NotificationDeliveryState:
    """Dispatch once while preserving submission-before-completion ordering."""

    latest = NotificationDeliveryState()
    attempt_id = uuid.uuid4().hex
    started_at = _attempt_started_at()

    def emit(state: NotificationDeliveryState) -> None:
        nonlocal latest
        latest = state
        if on_state_change is None:
            return
        try:
            on_state_change(state)
        except Exception:
            logger.exception("Notification delivery state callback failed")

    if callable(sender):
        emit(
            NotificationDeliveryState(
                dispatch_accepted=True,
                pending=True,
                attempt_id=attempt_id,
                attempt_started_at=started_at,
            )
        )
        try:
            emit(
                _custom_sender_state(
                    sender(message),
                    attempt_id=attempt_id,
                    attempt_started_at=started_at,
                )
            )
        except Exception as exc:
            emit(
                NotificationDeliveryState(
                    error=f"自定义通知发送器异常：{exc}",
                    completed_at=_completed_at(),
                    attempt_id=attempt_id,
                    attempt_started_at=started_at,
                )
            )
        return latest

    gate = threading.Lock()
    submission_recorded = False
    submission_accepted = False
    completion_claimed = False
    buffered_results: list[Mapping[str, bool | None]] = []

    def complete(results: Mapping[str, bool | None]) -> None:
        nonlocal completion_claimed
        with gate:
            if completion_claimed:
                return
            completion_claimed = True
            if not submission_recorded:
                buffered_results.append(results)
                return
            accepted = submission_accepted
        if accepted:
            emit(
                _completion_state(
                    results,
                    attempt_id=attempt_id,
                    attempt_started_at=started_at,
                )
            )

    try:
        if notification_hub is None:
            if notification_hub_factory is None:
                raise ValueError(
                    "notification_hub or notification_hub_factory is required "
                    "when sender is not provided"
                )
            notification_hub = notification_hub_factory()
        accepted = bool(
            notification_hub.send(
                **dict(send_kwargs),
                on_complete=complete,
            )
        )
        submission = NotificationDeliveryState(
            dispatch_accepted=accepted,
            pending=accepted,
            error="" if accepted else "通知任务未被投递队列受理",
            completed_at="" if accepted else _completed_at(),
            attempt_id=attempt_id,
            attempt_started_at=started_at,
        )
    except Exception as exc:
        submission = NotificationDeliveryState(
            error=f"通知任务提交异常：{exc}",
            completed_at=_completed_at(),
            attempt_id=attempt_id,
            attempt_started_at=started_at,
        )

    with gate:
        emit(submission)
        submission_accepted = submission.dispatch_accepted
        submission_recorded = True
        buffered = list(buffered_results)
        buffered_results.clear()
    if submission.dispatch_accepted:
        for results in buffered:
            emit(
                _completion_state(
                    results,
                    attempt_id=attempt_id,
                    attempt_started_at=started_at,
                )
            )
    return latest


def notification_delivery_status(record: Any, *, not_sent: str = "未发送") -> str:
    """Return a truthful user-facing status for a record or mapping."""

    def value(name: str, default: Any = None) -> Any:
        if isinstance(record, Mapping):
            return record.get(name, default)
        return getattr(record, name, default)

    if bool(value("notification_pending", False)):
        return "发送中"
    if bool(value("notification_sent", False)):
        return "已送达"
    if (
        bool(value("notification_dispatch_accepted", False))
        or str(value("notification_error", "") or "").strip()
        or str(value("notification_completed_at", "") or "").strip()
    ):
        return "发送失败"
    return not_sent


def recover_stale_notification_delivery(
    record: Any,
    *,
    policy: NotificationDeliveryPolicy,
    now: datetime | None = None,
) -> bool:
    """Finalize a pending attempt whose callback was lost after interruption."""
    if not bool(getattr(record, "notification_pending", False)):
        return False
    attempted_at = None
    for field_name in (
        "notification_attempt_started_at",
        "created_at",
        "generated_at",
    ):
        raw_value = str(getattr(record, field_name, "") or "").strip()
        if not raw_value:
            continue
        try:
            attempted_at = datetime.fromisoformat(raw_value)
        except ValueError:
            continue
        break
    if attempted_at is None:
        return False
    now_dt = now or datetime.now()
    if attempted_at.tzinfo is not None and now_dt.tzinfo is None:
        now_dt = now_dt.astimezone()
    if attempted_at.tzinfo is None and now_dt.tzinfo is not None:
        attempted_at = attempted_at.astimezone()
    elapsed_sec = (now_dt - attempted_at).total_seconds()
    if elapsed_sec < policy.pending_timeout_sec:
        return False
    state = NotificationDeliveryState(
        dispatch_accepted=bool(
            getattr(record, "notification_dispatch_accepted", False)
        ),
        pending=False,
        sent=False,
        channel_results=dict(
            getattr(record, "notification_channel_results", {}) or {}
        ),
        error=(
            f"通知投递超过 {policy.pending_timeout_sec:g} 秒未返回，"
            "已回收并准备重新投递"
        ),
        completed_at=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        attempt_id=str(
            getattr(record, "notification_attempt_id", "") or ""
        ),
        attempt_started_at=str(
            getattr(record, "notification_attempt_started_at", "") or ""
        ),
    )
    return apply_notification_delivery_state(record, state)


__all__ = [
    "NotificationDeliveryState",
    "NotificationDeliveryPolicy",
    "apply_notification_delivery_state",
    "dispatch_notification",
    "notification_attempt_sort_key",
    "notification_delivery_status",
    "recover_stale_notification_delivery",
]
