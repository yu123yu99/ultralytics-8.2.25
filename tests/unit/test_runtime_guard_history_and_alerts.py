import csv
import threading
import yaml
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace

from yolov8.governance import ops_governance_runtime as runtime
from yolov8.utils.common.env_config import ConfigManager
from yolov8.utils.ops_feature_hub import (
    RuntimeGuardNotificationDeliveryRecord,
    bulk_update_runtime_guard_alert_events,
    export_runtime_guard_alert_audit,
    export_stability_samples_csv,
    link_runtime_guard_alerts,
    list_alert_tickets,
    list_runtime_guard_alert_events,
    list_runtime_guard_notification_dead_letters,
    list_runtime_guard_notification_deliveries,
    list_stability_samples,
    probe_runtime_guard_notification_channels,
    record_runtime_guard_notification_delivery_result,
    requeue_runtime_guard_notification_dead_letter,
    retry_pending_runtime_guard_notifications,
    retry_runtime_guard_alert_notification,
    summarize_runtime_guard_alerts,
    update_runtime_guard_alert_event,
)
from yolov8.utils.ops_feature_hub_records_core import StabilitySampleRecord
from yolov8.utils.runtime_guard_alert_policy import (
    RuntimeGuardAlertPolicy,
    RuntimeGuardNotificationRetryPolicy,
    evaluate_runtime_guard_trends,
    save_runtime_guard_alert_policy,
    validate_runtime_guard_alert_policy,
)
from yolov8.utils.runtime_guard_notification_service import (
    build_runtime_guard_alert_summary,
    build_runtime_guard_delivery_summary,
)
from yolov8.utils.runtime_guard_delivery_store import (
    append_runtime_guard_notification_delivery,
)


class _Config:
    def __init__(self, values, *, save_result=True):
        self._values = dict(values)
        self._save_result = save_result
        self.save_count = 0

    def get(self, key, default=None):
        return self._values.get(key, default)

    def set(self, key, value):
        self._values[key] = value

    def save(self):
        self.save_count += 1
        return self._save_result


def _sample(sampled_at: str, **overrides):
    values = {
        "sampled_at": sampled_at,
        "memory_mb": 512.0,
        "thread_count": 8,
        "fps": 20.0,
        "gpu_memory_pct": 20.0,
        "gpu_temperature_c": 60.0,
        "inference_memory_alert_active": False,
        "inference_degraded": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_stability_history_filter_is_left_closed_and_right_open(tmp_path):
    records = [
        StabilitySampleRecord(sampled_at="2026-07-10 09:59:59", memory_mb=500.0),
        StabilitySampleRecord(sampled_at="2026-07-10 10:00:00", memory_mb=510.0),
        StabilitySampleRecord(sampled_at="2026-07-10 11:00:00", memory_mb=520.0),
        StabilitySampleRecord(sampled_at="2026-07-10 12:00:00", memory_mb=530.0),
    ]
    runtime._hub._write_list_payload(
        runtime._stability_sample_path(tmp_path),
        "samples",
        [asdict(record) for record in records],
    )

    filtered = list_stability_samples(
        project_root=tmp_path,
        start_at=datetime(2026, 7, 10, 10, 0, 0),
        end_at=datetime(2026, 7, 10, 12, 0, 0),
    )

    assert [record.sampled_at for record in filtered] == [
        "2026-07-10 11:00:00",
        "2026-07-10 10:00:00",
    ]


def test_stability_history_csv_is_complete_and_excel_friendly(tmp_path):
    record = StabilitySampleRecord(
        sampled_at="2026-07-10 11:00:00",
        uptime_s=3600.0,
        memory_mb=520.0,
        cpu_percent=12.5,
        gpu_provider="nvidia_smi",
        gpu_memory_scope="device",
        gpu_memory_pct=26.4,
        gpu_temperature_c=68.0,
        thermal_state="normal",
        fps=21.4,
        thread_count=9,
        inference_memory_alert_active=True,
        inference_pressure_episode_id="pressure-1",
        inference_cleanup_count=1,
        inference_cleanup_attempt_count=2,
        error_count=1,
        warnings=["显存压力"],
    )
    runtime._hub._write_list_payload(
        runtime._stability_sample_path(tmp_path),
        "samples",
        [asdict(record)],
    )

    exported = export_stability_samples_csv(
        project_root=tmp_path,
        now=datetime(2026, 7, 10, 12, 0, 0),
    )
    path = runtime.Path(exported["csv_path"])

    assert exported["sample_count"] == 1
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["GPU来源"] == "nvidia_smi"
    assert rows[0]["GPU温度(°C)"] == "68.0"
    assert rows[0]["内存压力"] == "是"
    assert rows[0]["风险说明"] == "显存压力"


def test_sustained_resource_policy_requires_consecutive_samples():
    policy = RuntimeGuardAlertPolicy(
        sample_window=6,
        memory_growth_mb=1000.0,
        max_threads=100,
        min_fps=1.0,
        consecutive_samples=3,
        gpu_memory_pct=85.0,
        gpu_temperature_c=75.0,
        pressure_samples=3,
        cooldown_minutes=30.0,
    )
    sustained = [
        _sample(
            f"2026-07-10 10:0{index}:00",
            gpu_memory_pct=90.0 + index,
            gpu_temperature_c=78.0 + index,
            inference_memory_alert_active=True,
            inference_degraded=index == 2,
        )
        for index in range(3)
    ]

    categories = {
        issue.category for issue in evaluate_runtime_guard_trends(sustained, policy)
    }
    interrupted = list(sustained)
    interrupted[-2] = _sample(
        "2026-07-10 10:01:00",
        gpu_memory_pct=40.0,
        gpu_temperature_c=60.0,
    )
    interrupted_categories = {
        issue.category for issue in evaluate_runtime_guard_trends(interrupted, policy)
    }

    assert categories == {
        "GPU 显存持续偏高",
        "GPU 温度持续偏高",
        "推理内存压力持续",
    }
    assert not categories.intersection(interrupted_categories)


def test_runtime_guard_alert_link_uses_category_cooldown(tmp_path):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
        }
    )
    first_samples = [
        _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
        for index in range(3)
    ]
    second_samples = [
        _sample(f"2026-07-10 10:0{index + 1}:00", gpu_memory_pct=92.0)
        for index in range(3)
    ]
    messages = []

    first = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=first_samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=messages.append,
    )
    second = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=second_samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 4, 0),
        notification_sender=messages.append,
    )
    after_cooldown = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=second_samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 34, 0),
        notification_sender=messages.append,
    )

    assert [event.category for event in first] == ["GPU 显存持续偏高"]
    assert second == []
    assert [event.category for event in after_cooldown] == ["GPU 显存持续偏高"]
    assert len(messages) == 2


def test_runtime_guard_alert_policy_save_validates_and_rolls_back():
    initial = {
        "runtime_guard.alert_sample_window": 12,
        "runtime_guard.alert_memory_growth_mb": 512.0,
        "runtime_guard.alert_max_threads": 80,
        "runtime_guard.alert_min_fps": 5.0,
        "runtime_guard.alert_consecutive_samples": 3,
        "runtime_guard.alert_gpu_memory_pct": 85.0,
        "runtime_guard.alert_gpu_temperature_c": 75.0,
        "runtime_guard.alert_pressure_samples": 3,
        "runtime_guard.alert_cooldown_minutes": 30.0,
    }
    values = RuntimeGuardAlertPolicy.from_config(_Config(initial)).to_config_values()
    values["gpu_memory_pct"] = 82.5
    config = _Config(initial)

    saved = save_runtime_guard_alert_policy(config, values)

    assert saved.gpu_memory_pct == 82.5
    assert config.get("runtime_guard.alert_gpu_memory_pct") == 82.5
    assert config.save_count == 1

    invalid = dict(values)
    invalid["consecutive_samples"] = 20
    try:
        validate_runtime_guard_alert_policy(invalid)
    except ValueError as exc:
        assert "连续异常次数" in str(exc)
    else:
        raise AssertionError("invalid policy should be rejected")

    failing = _Config(initial, save_result=False)
    try:
        save_runtime_guard_alert_policy(failing, values)
    except OSError:
        pass
    else:
        raise AssertionError("failed config save should raise")
    assert failing.get("runtime_guard.alert_gpu_memory_pct") == 85.0


def test_runtime_guard_alert_policy_persists_with_real_config_manager(tmp_path):
    config_path = tmp_path / "runtime_policy.yaml"
    manager = ConfigManager(config_path)
    values = RuntimeGuardAlertPolicy.from_config(manager).to_config_values()
    values["gpu_temperature_c"] = 78.5
    values["cooldown_minutes"] = 45.0

    saved = save_runtime_guard_alert_policy(manager, values)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert saved.gpu_temperature_c == 78.5
    assert payload["runtime_guard"]["alert_gpu_temperature_c"] == 78.5
    assert payload["runtime_guard"]["alert_cooldown_minutes"] == 45.0


def test_runtime_guard_alert_acknowledge_recover_syncs_ticket_and_reopens_cycle(
    tmp_path,
):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
        }
    )
    samples = [
        _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
        for index in range(3)
    ]
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=lambda _message: None,
    )[0]

    acknowledged = update_runtime_guard_alert_event(
        event.event_id,
        action="acknowledge",
        project_root=tmp_path,
        operator="测试值守员",
        note="已降低并发",
        now=datetime(2026, 7, 10, 10, 4, 0),
    )
    ticket = list_alert_tickets(project_root=tmp_path)[0]
    assert acknowledged.status == "处理中"
    assert acknowledged.acknowledged_by == "测试值守员"
    assert ticket.status == "处理中"
    assert ticket.assignee == "测试值守员"
    assert "已降低并发" in ticket.note

    recovered = update_runtime_guard_alert_event(
        event.event_id,
        action="recover",
        project_root=tmp_path,
        operator="测试值守员",
        note="显存已恢复",
        now=datetime(2026, 7, 10, 10, 5, 0),
    )
    ticket = list_alert_tickets(project_root=tmp_path)[0]
    assert recovered.status == "已恢复"
    assert recovered.recovered_by == "测试值守员"
    assert ticket.status == "已处置"
    assert list_runtime_guard_alert_events(project_root=tmp_path)[0].status == "已恢复"

    recurring_samples = [
        _sample(f"2026-07-10 10:0{index + 3}:00", gpu_memory_pct=92.0)
        for index in range(3)
    ]
    recurring = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=recurring_samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 6, 0),
        notification_sender=lambda _message: None,
    )
    assert len(recurring) == 1
    assert recurring[0].event_id != event.event_id


def test_runtime_guard_alert_batch_filter_and_audit_export(tmp_path):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 75.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
        }
    )
    samples = [
        _sample(
            f"2026-07-10 10:0{index}:00",
            gpu_memory_pct=90.0,
            gpu_temperature_c=80.0,
        )
        for index in range(3)
    ]
    events = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=lambda _message: None,
    )
    assert len(events) == 2

    updated = bulk_update_runtime_guard_alert_events(
        [event.event_id for event in events],
        action="acknowledge",
        project_root=tmp_path,
        operator="批量值守员",
        note="批量确认",
        now=datetime(2026, 7, 10, 10, 4, 0),
    )
    filtered = list_runtime_guard_alert_events(
        project_root=tmp_path,
        status="处理中",
    )
    exported = export_runtime_guard_alert_audit(
        project_root=tmp_path,
        status="处理中",
        now=datetime(2026, 7, 10, 10, 5, 0),
    )
    path = runtime.Path(exported["csv_path"])
    delivery_path = runtime.Path(exported["delivery_csv_path"])

    assert len(updated) == 2
    assert len(filtered) == 2
    assert exported["event_count"] == 2
    assert exported["delivery_count"] == 2
    assert exported["summary"]["processing_count"] == 2
    assert exported["summary"]["acknowledged_count"] == 2
    assert exported["summary"]["notification_delivery_rate_pct"] == 100.0
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert delivery_path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 3
    assert "逐通道结果" in rows[0]
    assert "本次投递通道" in rows[0]
    assert "死信周期" in rows[0]
    assert "升级负责人" in rows[0]
    assert any('"custom": true' in value for value in rows[1])
    assert "批量值守员" in rows[1]
    assert "处理中" in rows[1]
    with delivery_path.open("r", encoding="utf-8-sig", newline="") as handle:
        delivery_rows = list(csv.reader(handle))
    assert len(delivery_rows) == 3
    assert "SLA超时" in delivery_rows[0]
    assert "逐通道耗时(ms)" in delivery_rows[0]
    assert "升级级别" in delivery_rows[0]


def test_runtime_guard_notification_retry_obeys_cooldown_and_attempt_limit(tmp_path):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 2,
            "runtime_guard.notification_retry_cooldown_sec": 30.0,
        }
    )
    samples = [
        _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
        for index in range(3)
    ]

    def _fail(_message):
        raise RuntimeError("offline")

    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=_fail,
    )[0]
    assert event.notification_sent is False
    assert event.notification_attempt_count == 1

    try:
        retry_runtime_guard_alert_notification(
            event.event_id,
            project_root=tmp_path,
            config=config,
            notification_sender=_fail,
            now=datetime(2026, 7, 10, 10, 3, 10),
        )
    except ValueError as exc:
        assert "冷却" in str(exc)
    else:
        raise AssertionError("retry during cooldown should fail")

    retried = retry_runtime_guard_alert_notification(
        event.event_id,
        project_root=tmp_path,
        config=config,
        notification_sender=_fail,
        now=datetime(2026, 7, 10, 10, 3, 31),
    )
    assert retried.notification_sent is False
    assert retried.notification_attempt_count == 2
    try:
        retry_runtime_guard_alert_notification(
            event.event_id,
            project_root=tmp_path,
            config=config,
            notification_sender=lambda _message: None,
            now=datetime(2026, 7, 10, 10, 4, 2),
        )
    except ValueError as exc:
        assert "上限" in str(exc)
    else:
        raise AssertionError("retry over max attempts should fail")


def test_runtime_guard_persists_channel_callback_and_retries_only_failure(tmp_path):
    class _NotificationHub:
        def __init__(self):
            self.calls = []
            self.callbacks = []
            self.next_result = None

        @staticmethod
        def channel_readiness():
            return {"wxwork": True, "dingtalk": True, "smtp": None}

        def send(self, *, channels, on_complete, **kwargs):
            self.calls.append((tuple(channels), kwargs))
            if self.next_result is None:
                self.callbacks.append(on_complete)
            else:
                result = self.next_result
                self.next_result = None
                on_complete(result)
            return True

    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 3,
            "runtime_guard.notification_retry_cooldown_sec": 30.0,
        }
    )
    hub = _NotificationHub()
    samples = [
        _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
        for index in range(3)
    ]
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_hub=hub,
    )[0]

    assert event.notification_pending is True
    assert event.notification_dispatch_accepted is True
    assert hub.calls[0][0] == ("wxwork", "dingtalk")
    pending_summary = summarize_runtime_guard_alerts(
        project_root=tmp_path,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 1),
    )
    assert pending_summary["notification_pending_count"] == 1
    assert pending_summary["health_status"] == "pending"
    update_runtime_guard_alert_event(
        event.event_id,
        action="acknowledge",
        project_root=tmp_path,
        operator="值守员",
        now=datetime(2026, 7, 10, 10, 3, 5),
    )
    hub.callbacks.pop()({"wxwork": True, "dingtalk": False})
    partially_failed = list_runtime_guard_alert_events(project_root=tmp_path)[0]

    assert partially_failed.status == "处理中"
    assert partially_failed.notification_pending is False
    assert partially_failed.notification_sent is False
    assert partially_failed.notification_failed_channels == ["dingtalk"]
    assert partially_failed.notification_channel_results == {
        "wxwork": True,
        "dingtalk": False,
    }

    hub.next_result = {"dingtalk": True}
    retry_result = retry_pending_runtime_guard_notifications(
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 3, 31),
    )
    delivered = list_runtime_guard_alert_events(project_root=tmp_path)[0]

    assert retry_result["candidate_count"] == 1
    assert retry_result["succeeded_count"] == 1
    assert hub.calls[-1][0] == ("dingtalk",)
    assert delivered.notification_sent is True
    assert delivered.notification_failed_channels == []
    assert delivered.notification_channel_attempts == {
        "wxwork": 1,
        "dingtalk": 2,
    }
    assert delivered.notification_delivered_at
    assert delivered.status == "处理中"


def test_runtime_guard_recovers_stale_pending_and_ignores_late_attempt_callback(
    tmp_path,
):
    class _NotificationHub:
        def __init__(self):
            self.callbacks = []

        @staticmethod
        def channel_readiness():
            return {"wxwork": True, "dingtalk": None, "smtp": None}

        def send(self, *, on_complete, **_kwargs):
            self.callbacks.append(on_complete)
            return True

    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 3,
            "runtime_guard.notification_retry_cooldown_sec": 0.0,
            "runtime_guard.notification_pending_timeout_sec": 30.0,
        }
    )
    hub = _NotificationHub()
    link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=[
            _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
            for index in range(3)
        ],
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_hub=hub,
    )[0]
    first_callback = hub.callbacks[0]

    result = retry_pending_runtime_guard_notifications(
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 4, 0),
    )
    second_callback = hub.callbacks[1]
    pending = list_runtime_guard_alert_events(project_root=tmp_path)[0]

    assert result["stale_pending_recovered_count"] == 1
    assert result["attempted_count"] == 1
    assert pending.notification_attempt_count == 2
    assert pending.notification_pending is True

    first_callback({"wxwork": True})
    still_pending = list_runtime_guard_alert_events(project_root=tmp_path)[0]
    assert still_pending.notification_attempt_count == 2
    assert still_pending.notification_pending is True
    assert still_pending.notification_sent is False

    second_callback({"wxwork": True})
    delivered = list_runtime_guard_alert_events(project_root=tmp_path)[0]
    assert delivered.notification_pending is False
    assert delivered.notification_sent is True
    assert len(list_runtime_guard_notification_deliveries(project_root=tmp_path)) == 2


def test_stale_retry_preserves_channels_delivered_by_earlier_attempt(tmp_path):
    class _NotificationHub:
        def __init__(self):
            self.callbacks = []

        @staticmethod
        def channel_readiness():
            return {"wxwork": True, "dingtalk": True, "smtp": None}

        def send(self, *, on_complete, **_kwargs):
            self.callbacks.append(on_complete)
            return True

    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 4,
            "runtime_guard.notification_retry_cooldown_sec": 0.0,
            "runtime_guard.notification_pending_timeout_sec": 30.0,
        }
    )
    hub = _NotificationHub()
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=[
            _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
            for index in range(3)
        ],
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_hub=hub,
    )[0]
    hub.callbacks[0]({"wxwork": False, "dingtalk": True})
    retry_runtime_guard_alert_notification(
        event.event_id,
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 3, 10),
    )
    second_callback = hub.callbacks[1]

    result = retry_pending_runtime_guard_notifications(
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 4, 0),
    )
    pending = list_runtime_guard_alert_events(project_root=tmp_path)[0]

    assert result["stale_pending_recovered_count"] == 1
    assert pending.notification_pending_channels == ["wxwork"]
    assert pending.notification_channel_results["dingtalk"] is True
    second_callback({"wxwork": True})
    assert list_runtime_guard_alert_events(project_root=tmp_path)[0].notification_pending

    hub.callbacks[2]({"wxwork": True})
    delivered = list_runtime_guard_alert_events(project_root=tmp_path)[0]
    assert delivered.notification_sent is True
    assert delivered.notification_channel_results == {
        "wxwork": True,
        "dingtalk": True,
    }


def test_runtime_guard_legacy_event_migrates_attempt_count_on_retry(tmp_path):
    path = runtime._hub._runtime_guard_event_path(tmp_path)
    runtime._hub._write_list_payload(
        path,
        "events",
        [
            {
                "event_id": "guard_legacy",
                "created_at": "2026-07-10 10:00:00",
                "category": "GPU 显存持续偏高",
                "severity": "高",
                "summary": "legacy",
                "notification_sent": False,
                "notification_attempt_count": 2,
                "last_notification_attempt_at": "2026-07-10 10:00:00",
            }
        ],
    )
    config = _Config(
        {
            "runtime_guard.notification_retry_max_attempts": 3,
            "runtime_guard.notification_retry_cooldown_sec": 30.0,
        }
    )

    updated = retry_runtime_guard_alert_notification(
        "guard_legacy",
        project_root=tmp_path,
        config=config,
        notification_sender=lambda _message: None,
        now=datetime(2026, 7, 10, 10, 1, 0),
    )

    assert updated.notification_sent is True
    assert updated.notification_attempt_count == 3
    assert updated.notification_channel_attempts == {"custom": 3}


def test_runtime_guard_concurrent_delivery_callbacks_preserve_lifecycle(tmp_path):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
        }
    )
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=[
            _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
            for index in range(3)
        ],
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=lambda _message: False,
    )[0]
    callback_count = 12
    barrier = threading.Barrier(callback_count + 1)
    errors = []

    def _record(index):
        try:
            barrier.wait()
            record_runtime_guard_notification_delivery_result(
                event.event_id,
                {f"test_{index}": True},
                project_root=tmp_path,
                completed_at=datetime(2026, 7, 10, 10, 4, index),
            )
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_record, args=(index,))
        for index in range(callback_count)
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    update_runtime_guard_alert_event(
        event.event_id,
        action="acknowledge",
        project_root=tmp_path,
        operator="并发值守员",
        now=datetime(2026, 7, 10, 10, 4, 30),
    )
    for thread in threads:
        thread.join(timeout=5.0)
    persisted = list_runtime_guard_alert_events(project_root=tmp_path)[0]

    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert persisted.status == "处理中"
    assert persisted.acknowledged_by == "并发值守员"
    assert all(
        persisted.notification_channel_results[f"test_{index}"] is True
        for index in range(callback_count)
    )


def test_runtime_guard_delivery_history_dead_letter_requeue_and_recovery(tmp_path):
    class _ChannelResults(dict):
        pass

    class _NotificationHub:
        def __init__(self):
            self.calls = []

        @staticmethod
        def channel_readiness():
            return {"wxwork": True, "dingtalk": True, "smtp": None}

        def send(self, *, channels, on_complete, **kwargs):
            self.calls.append((tuple(channels), on_complete, kwargs))
            return True

    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 2,
            "runtime_guard.notification_retry_cooldown_sec": 0.0,
            "runtime_guard.notification_delivery_history_limit": 100,
            "runtime_guard.notification_delivery_sla_ms": 5000.0,
            "runtime_guard.notification_dead_letter_escalation_enabled": True,
            "runtime_guard.notification_dead_letter_escalation_level": 2,
            "runtime_guard.notification_dead_letter_sla_status": "通知死信测试",
            "runtime_guard.notification_dead_letter_requeue_sla_status": "死信重投测试",
            "runtime_guard.notification_delivery_recovered_sla_status": "通知恢复测试",
        }
    )
    hub = _NotificationHub()
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=[
            _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
            for index in range(3)
        ],
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_hub=hub,
    )[0]
    partial_results = _ChannelResults(wxwork=True, dingtalk=False)
    partial_results.channel_latency_ms = {"wxwork": 120.0, "dingtalk": 900.0}
    partial = record_runtime_guard_notification_delivery_result(
        event.event_id,
        partial_results,
        project_root=tmp_path,
        completed_at=datetime(2026, 7, 10, 10, 3, 6),
        config=config,
    )

    assert partial.notification_dead_letter is False
    retry_runtime_guard_alert_notification(
        event.event_id,
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 3, 7),
    )
    dead = record_runtime_guard_notification_delivery_result(
        event.event_id,
        {"dingtalk": False},
        project_root=tmp_path,
        completed_at=datetime(2026, 7, 10, 10, 3, 9),
        config=config,
    )
    dead_ticket = {
        ticket.ticket_id: ticket
        for ticket in list_alert_tickets(project_root=tmp_path)
    }[dead.notification_escalation_ticket_id]

    assert dead.notification_dead_letter is True
    assert list_runtime_guard_notification_dead_letters(project_root=tmp_path)[0].event_id == event.event_id
    assert dead_ticket.sla_status == "通知死信测试"
    assert dead_ticket.escalation_level == 2

    requeued = requeue_runtime_guard_notification_dead_letter(
        event.event_id,
        project_root=tmp_path,
        config=config,
        operator="死信值守员",
        note="配置已修复",
        now=datetime(2026, 7, 10, 10, 3, 10),
    )
    requeue_ticket = {
        ticket.ticket_id: ticket
        for ticket in list_alert_tickets(project_root=tmp_path)
    }[dead.notification_escalation_ticket_id]

    assert requeued.notification_dead_letter is False
    assert requeued.notification_channel_attempts["dingtalk"] == 0
    assert requeued.notification_requeue_count == 1
    assert list_runtime_guard_notification_dead_letters(project_root=tmp_path) == []
    assert requeue_ticket.sla_status == "死信重投测试"

    retry_runtime_guard_alert_notification(
        event.event_id,
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 3, 11),
    )
    recovered = record_runtime_guard_notification_delivery_result(
        event.event_id,
        {"dingtalk": True},
        project_root=tmp_path,
        completed_at=datetime(2026, 7, 10, 10, 3, 12),
        config=config,
    )
    recovery_ticket = {
        ticket.ticket_id: ticket
        for ticket in list_alert_tickets(project_root=tmp_path)
    }[dead.notification_escalation_ticket_id]
    deliveries = list_runtime_guard_notification_deliveries(
        project_root=tmp_path,
        event_id=event.event_id,
    )
    summary = summarize_runtime_guard_alerts(
        project_root=tmp_path,
        config=config,
        now=datetime(2026, 7, 10, 10, 4, 0),
    )

    assert recovered.notification_sent is True
    assert recovered.notification_escalation_recovered_at
    assert recovery_ticket.sla_status == "通知恢复测试"
    assert [record.status for record in deliveries] == [
        "success",
        "dead_letter",
        "partial",
    ]
    assert [record.latency_ms for record in deliveries] == [1000.0, 2000.0, 6000.0]
    assert deliveries[-1].channel_latency_ms == {
        "wxwork": 120.0,
        "dingtalk": 900.0,
    }
    assert summary["delivery_attempt_count"] == 3
    assert summary["delivery_dead_letter_count"] == 1
    assert summary["delivery_p95_latency_ms"] == 6000.0
    assert summary["delivery_sla_breach_rate_pct"] == 33.3
    assert summary["delivery_channel_latency"]["dingtalk"]["p95_latency_ms"] == 900.0


def test_runtime_guard_delivery_history_retention_and_deduplication(tmp_path):
    records = [
        RuntimeGuardNotificationDeliveryRecord(
            delivery_id=f"delivery_{index}",
            event_id="guard_retention",
            attempt_number=index + 1,
            attempted_at=f"2026-07-10 10:0{index}:00",
            completed_at=f"2026-07-10 10:0{index}:01",
            status="success",
        )
        for index in range(3)
    ]
    for record in records:
        append_runtime_guard_notification_delivery(
            record,
            project_root=tmp_path,
            history_limit=2,
        )
    append_runtime_guard_notification_delivery(
        records[-1],
        project_root=tmp_path,
        history_limit=2,
    )

    persisted = list_runtime_guard_notification_deliveries(project_root=tmp_path)

    assert [record.delivery_id for record in persisted] == [
        "delivery_2",
        "delivery_1",
    ]


def test_runtime_guard_delivery_summary_uses_real_channel_latency():
    records = [
        RuntimeGuardNotificationDeliveryRecord(
            delivery_id="delivery_1",
            event_id="guard_latency",
            attempt_number=1,
            attempted_at="2026-07-10 10:00:00",
            completed_at="2026-07-10 10:00:01",
            status="partial",
            channel_results={"wxwork": True, "dingtalk": False},
            channel_latency_ms={"wxwork": 120.0, "dingtalk": 1200.0},
        ),
        RuntimeGuardNotificationDeliveryRecord(
            delivery_id="delivery_2",
            event_id="guard_latency",
            attempt_number=2,
            attempted_at="2026-07-10 10:01:00",
            completed_at="2026-07-10 10:01:01",
            status="success",
            channel_results={"wxwork": True, "dingtalk": True},
            channel_latency_ms={"wxwork": 180.0, "dingtalk": 800.0},
        ),
    ]

    summary = build_runtime_guard_delivery_summary(records, sla_ms=1000.0)

    assert summary["delivery_channel_latency"]["wxwork"] == {
        "sample_count": 2,
        "average_latency_ms": 150.0,
        "p95_latency_ms": 180.0,
        "sla_breach_count": 0,
        "sla_breach_rate_pct": 0.0,
    }
    assert summary["delivery_channel_latency"]["dingtalk"]["p95_latency_ms"] == 1200.0
    assert summary["delivery_channel_latency"]["dingtalk"]["sla_breach_rate_pct"] == 50.0


def test_runtime_guard_dead_letter_routes_escalate_and_reuse_ticket(tmp_path):
    class _NotificationHub:
        @staticmethod
        def channel_readiness():
            return {"wxwork": True, "dingtalk": True, "smtp": None}

        @staticmethod
        def send(**_kwargs):
            return True

    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 1,
            "runtime_guard.notification_retry_cooldown_sec": 0.0,
            "runtime_guard.notification_dead_letter_escalation_enabled": True,
            "runtime_guard.notification_dead_letter_routes": [
                {
                    "min_cycle": 1,
                    "escalation_level": 1,
                    "assignee": "通知值班员",
                    "channels": ["dingtalk"],
                    "severities": ["高"],
                },
                {
                    "min_cycle": 2,
                    "escalation_level": 2,
                    "assignee": "运维负责人",
                    "channels": ["dingtalk"],
                    "severities": ["高"],
                },
            ],
        }
    )
    hub = _NotificationHub()
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=[
            _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
            for index in range(3)
        ],
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_hub=hub,
    )[0]
    first_dead = record_runtime_guard_notification_delivery_result(
        event.event_id,
        {"wxwork": True, "dingtalk": False},
        project_root=tmp_path,
        completed_at=datetime(2026, 7, 10, 10, 3, 1),
        config=config,
    )
    first_ticket_id = first_dead.notification_escalation_ticket_id

    assert first_dead.notification_dead_letter_cycle == 1
    assert first_dead.notification_escalation_level == 1
    assert first_dead.notification_escalation_assignee == "通知值班员"

    requeue_runtime_guard_notification_dead_letter(
        event.event_id,
        project_root=tmp_path,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 2),
    )
    retry_runtime_guard_alert_notification(
        event.event_id,
        project_root=tmp_path,
        config=config,
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 3, 3),
    )
    second_dead = record_runtime_guard_notification_delivery_result(
        event.event_id,
        {"dingtalk": False},
        project_root=tmp_path,
        completed_at=datetime(2026, 7, 10, 10, 3, 4),
        config=config,
    )
    ticket = {
        item.ticket_id: item for item in list_alert_tickets(project_root=tmp_path)
    }[first_ticket_id]

    assert second_dead.notification_dead_letter_cycle == 2
    assert second_dead.notification_escalation_ticket_id == first_ticket_id
    assert second_dead.notification_escalation_level == 2
    assert second_dead.notification_escalation_assignee == "运维负责人"
    assert ticket.escalation_level == 2
    assert ticket.assignee == "运维负责人"


def test_runtime_guard_auto_retry_skips_recovered_and_updates_summary(tmp_path):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 75.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 3,
            "runtime_guard.notification_retry_cooldown_sec": 30.0,
            "runtime_guard.notification_auto_retry_enabled": True,
            "runtime_guard.notification_auto_retry_batch_size": 10,
            "runtime_guard.notification_health_window_minutes": 1440.0,
            "runtime_guard.notification_health_min_samples": 1,
            "runtime_guard.notification_health_failure_rate_warning": 0.25,
        }
    )
    samples = [
        _sample(
            f"2026-07-10 10:0{index}:00",
            gpu_memory_pct=90.0,
            gpu_temperature_c=80.0,
        )
        for index in range(3)
    ]
    events = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=lambda _message: False,
    )
    update_runtime_guard_alert_event(
        events[1].event_id,
        action="recover",
        project_root=tmp_path,
        operator="值守员",
        now=datetime(2026, 7, 10, 10, 3, 10),
    )

    retried = retry_pending_runtime_guard_notifications(
        project_root=tmp_path,
        config=config,
        notification_sender=lambda _message: None,
        now=datetime(2026, 7, 10, 10, 3, 31),
    )
    summary = summarize_runtime_guard_alerts(
        project_root=tmp_path,
        config=config,
        now=datetime(2026, 7, 10, 10, 4, 0),
    )
    persisted = {
        event.event_id: event
        for event in list_runtime_guard_alert_events(project_root=tmp_path)
    }

    assert retried["candidate_count"] == 1
    assert retried["attempted_count"] == 1
    assert retried["succeeded_count"] == 1
    assert persisted[events[0].event_id].notification_attempt_count == 2
    assert persisted[events[1].event_id].notification_attempt_count == 1
    assert summary["total_count"] == 2
    assert summary["recovered_count"] == 1
    assert summary["acknowledged_count"] == 1
    assert summary["acknowledgement_rate_pct"] == 50.0
    assert summary["notification_submission_rate_pct"] == 100.0
    assert summary["notification_delivery_rate_pct"] == 50.0
    assert summary["health_status"] == "warning"


def test_runtime_guard_auto_retry_without_ready_channel_preserves_attempts(tmp_path):
    config = _Config(
        {
            "runtime_guard.alert_sample_window": 3,
            "runtime_guard.alert_memory_growth_mb": 1000.0,
            "runtime_guard.alert_max_threads": 100,
            "runtime_guard.alert_min_fps": 1.0,
            "runtime_guard.alert_consecutive_samples": 3,
            "runtime_guard.alert_gpu_memory_pct": 85.0,
            "runtime_guard.alert_gpu_temperature_c": 100.0,
            "runtime_guard.alert_pressure_samples": 3,
            "runtime_guard.alert_cooldown_minutes": 30.0,
            "runtime_guard.notification_retry_max_attempts": 3,
            "runtime_guard.notification_retry_cooldown_sec": 30.0,
            "runtime_guard.notification_auto_retry_enabled": True,
            "runtime_guard.notification_auto_retry_batch_size": 10,
        }
    )
    samples = [
        _sample(f"2026-07-10 10:0{index}:00", gpu_memory_pct=90.0)
        for index in range(3)
    ]
    event = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        config=config,
        now=datetime(2026, 7, 10, 10, 3, 0),
        notification_sender=lambda _message: False,
    )[0]

    result = retry_pending_runtime_guard_notifications(
        project_root=tmp_path,
        config=config,
        now=datetime(2026, 7, 10, 10, 4, 0),
    )
    persisted = list_runtime_guard_alert_events(project_root=tmp_path)[0]

    assert result["attempted_count"] == 0
    assert "没有配置完整" in result["blocked_reason"]
    assert persisted.event_id == event.event_id
    assert persisted.notification_attempt_count == 1


def test_runtime_guard_notification_probe_normalizes_partial_failure():
    hub = SimpleNamespace(
        test_send=lambda: {"wxwork": True, "dingtalk": False, "smtp": None}
    )

    health = probe_runtime_guard_notification_channels(
        notification_hub=hub,
        now=datetime(2026, 7, 10, 10, 5, 0),
    )

    assert health["status"] == "degraded"
    assert health["enabled_count"] == 2
    assert health["healthy_count"] == 1
    assert health["failed_count"] == 1
    assert health["checked_at"] == "2026-07-10 10:05:00"


def test_runtime_guard_notification_policy_parses_string_boolean():
    disabled = RuntimeGuardNotificationRetryPolicy.from_config(
        _Config({"runtime_guard.notification_auto_retry_enabled": "false"})
    )
    enabled = RuntimeGuardNotificationRetryPolicy.from_config(
        _Config({"runtime_guard.notification_auto_retry_enabled": "yes"})
    )

    assert disabled.auto_retry_enabled is False
    assert enabled.auto_retry_enabled is True


def test_runtime_guard_summary_uses_acknowledgement_timestamp_not_status():
    policy = RuntimeGuardNotificationRetryPolicy.from_config(_Config({}))
    summary = build_runtime_guard_alert_summary(
        [
            SimpleNamespace(
                status="已恢复",
                created_at="2026-07-10 10:00:00",
                acknowledged_at="",
                recovered_at="2026-07-10 10:05:00",
                notification_sent=True,
                notification_attempt_count=1,
            )
        ],
        policy,
        now=datetime(2026, 7, 10, 10, 6, 0),
    )

    assert summary["recovered_count"] == 1
    assert summary["acknowledged_count"] == 0
    assert summary["acknowledgement_rate_pct"] == 0.0
