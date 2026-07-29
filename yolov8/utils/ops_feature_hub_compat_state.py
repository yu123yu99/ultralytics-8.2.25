#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""State and list-payload helpers for ops feature hub compatibility modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_compat_common import (
    _now_text,
    _read_json,
    _write_json,
)
from yolov8.utils.ops_feature_hub_constants import (
    _OPS_GOVERNANCE_FILE,
    _OPS_LEDGER_DB_FILE,
)

__all__ = [
    "_safe_config_get",
    "_safe_config_set_prediction_model",
    "_read_list_payload",
    "_write_list_payload",
    "_mark_ops_ledger_sync_pending_for_path",
    "_list_records_from_index",
]


def _safe_config_get(config, key: str, default=""):
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    if key == "prediction.model_path":
        get_model_path = getattr(config, "get_model_path", None)
        if callable(get_model_path):
            return get_model_path(default)
    return default


def _safe_config_set_prediction_model(config, model_path: str) -> None:
    if config is None:
        return
    setter = getattr(config, "set_model_path", None)
    if callable(setter):
        setter(model_path)
    else:
        set_value = getattr(config, "set", None)
        if not callable(set_value):
            raise AttributeError("config 缺少 set_model_path/set 接口")
        set_value("prediction.model_path", model_path)
    saver = getattr(config, "save", None)
    if callable(saver):
        saver()


def _read_list_payload(path: Path, key: str) -> list[dict[str, Any]]:
    payload = _read_json(path, {key: []})
    rows = payload.get(key, [])
    return rows if isinstance(rows, list) else []


def _write_list_payload(path: Path, key: str, rows: list[dict[str, Any]]) -> None:
    payload = _read_json(path, {})
    if not isinstance(payload, dict):
        payload = {}
    payload[key] = rows
    payload["updated_at"] = _now_text()
    _write_json(path, payload)
    _mark_ops_ledger_sync_pending_for_path(path)


def _mark_ops_ledger_sync_pending_for_path(
    path: Path, reason: str = "台账写入"
) -> None:
    """Mark ledger auto-sync pending after ops-center data is written."""

    try:
        resolved = Path(path).resolve()
        parts = list(resolved.parts)
        ops_index = -1
        for index in range(len(parts) - 1):
            if parts[index] == "runs" and parts[index + 1] == "ops_center":
                ops_index = index
                break
        if ops_index < 0:
            return
        relative = (
            Path(*parts[ops_index + 2 :]) if len(parts) > ops_index + 2 else Path()
        )
        if resolved.name in {_OPS_GOVERNANCE_FILE, _OPS_LEDGER_DB_FILE}:
            return
        if relative.parts and relative.parts[0] in {
            "archive",
            "restored_layers",
            "ledger_sqlite",
        }:
            return
        root = Path(*parts[:ops_index]) if ops_index > 0 else resolved.anchor
        governance_path = Path(root) / "runs" / "ops_center" / _OPS_GOVERNANCE_FILE
        payload = _read_json(governance_path, {})
        if not isinstance(payload, dict):
            payload = {}
        state = payload.get("ledger_auto_sync", {})
        if not isinstance(state, dict):
            state = {}
        if state.get("enabled", True) is False:
            return
        state.setdefault("enabled", True)
        state.setdefault("interval_minutes", 5)
        state["pending_reason"] = f"{reason}：{resolved.name}"
        state["updated_at"] = _now_text()
        payload["ledger_auto_sync"] = state
        payload["updated_at"] = _now_text()
        _write_json(governance_path, payload)
    except Exception:
        return


def _list_records_from_index(path: Path, key: str, record_cls) -> list:
    records = []
    for row in _read_list_payload(path, key):
        if not isinstance(row, dict):
            continue
        try:
            records.append(record_cls(**row))
        except TypeError:
            continue
    return records
