"""Ops inbox normalization, priority, and fingerprint helpers."""

from __future__ import annotations

import yolov8.utils.ops_feature_hub_compat as _compat

__all__ = [
    "_normalize_ops_inbox_status",
    "_ops_inbox_priority_label",
    "_ops_inbox_priority",
    "_ops_inbox_message_fingerprint",
]

_COMPAT_NAMES = (
    "_sha1_text",
)

for _name in _COMPAT_NAMES:
    if hasattr(_compat, _name):
        globals()[_name] = getattr(_compat, _name)

def _normalize_ops_inbox_status(status: str) -> str:
    text = str(status or "").strip()
    return text if text in {"待办", "已读", "已转工单"} else "待办"


def _ops_inbox_priority_label(priority: int) -> str:
    if priority <= 1:
        return "紧急"
    if priority <= 2:
        return "高"
    if priority <= 3:
        return "中"
    if priority <= 5:
        return "普通"
    return "低"


def _ops_inbox_priority(
    *,
    source_type: str,
    severity: str,
    title: str,
    summary: str,
    failed_count: int = 0,
) -> int:
    text = f"{title} {summary}"
    if "回滚" in text or "逾期升级" in text:
        return 1
    if severity in {"严重", "高"}:
        return 2
    if source_type == "批量任务失败" and failed_count >= 2:
        return 2
    if source_type == "健康预测" and ("掉线" in text or "高风险" in text):
        return 2
    if source_type in {"运行守护", "SLA联动", "上线观察"}:
        return 3
    return 5


def _ops_inbox_message_fingerprint(
    *,
    source_type: str,
    site_id: str = "",
    site_name: str = "",
    camera_id: str = "",
    ticket_id: str = "",
    title: str = "",
) -> str:
    key = "|".join(
        [
            source_type.strip(),
            site_id.strip(),
            site_name.strip(),
            camera_id.strip(),
            ticket_id.strip(),
            title.strip(),
        ]
    )
    return _sha1_text(key)


