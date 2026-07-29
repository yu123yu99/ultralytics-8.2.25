from datetime import datetime, timedelta
import json
from pathlib import Path

from yolov8.governance import ops_governance_runtime as runtime
from yolov8.utils.runtime_resource_snapshot import RuntimeResourceSnapshot


class _Config:
    values = {
        "runtime_guard.memory_warning_mb": 1_000_000,
        "runtime_guard.cpu_warning_pct": 101,
        "runtime_guard.fps_warning_threshold": 0,
        "runtime_guard.gpu_memory_warning_pct": 101,
    }

    def get(self, key, default=None):
        return self.values.get(key, default)


def _resource(**overrides) -> RuntimeResourceSnapshot:
    values = {
        "gpu_available": True,
        "gpu_provider": "nvidia_smi",
        "gpu_memory_pct": 30.0,
        "gpu_memory_scope": "device",
        "gpu_temperature_c": 60.0,
        "gpu_temperature_provider": "nvidia_smi",
        "thermal_state": "normal",
        "hardware_watchdog_running": True,
        "inference_gateway_available": True,
        "inference_memory_alert_active": False,
        "inference_degraded": False,
        "inference_pressure_episode_id": "",
        "inference_cleanup_count": 1,
        "inference_cleanup_attempt_count": 1,
    }
    values.update(overrides)
    return RuntimeResourceSnapshot(**values)


def test_stability_sample_persists_runtime_resource_fields(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runtime, "collect_runtime_resource_snapshot", lambda config=None: _resource())

    record = runtime.record_stability_sample(
        project_root=tmp_path,
        fps=18.5,
        config=_Config(),
    )
    loaded = runtime.list_stability_samples(project_root=tmp_path)[0]
    payload = json.loads(
        (tmp_path / "runs" / "ops_center" / "stability_samples.json").read_text(
            encoding="utf-8"
        )
    )["samples"][0]

    assert record.gpu_memory_pct == 30.0
    assert record.gpu_temperature_c == 60.0
    assert record.gpu_provider == "nvidia_smi"
    assert record.inference_cleanup_count == 1
    assert loaded.gpu_memory_scope == "device"
    assert payload["inference_degraded"] is False
    assert payload["gpu_temperature_c"] == 60.0


def test_stability_sample_reader_accepts_legacy_and_future_fields(tmp_path) -> None:
    path = tmp_path / "runs" / "ops_center" / "stability_samples.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sampled_at": "2026-07-10 10:00:00",
                        "memory_mb": 512.0,
                        "fps": 20.0,
                    },
                    {
                        "sampled_at": "2026-07-10 11:00:00",
                        "memory_mb": 520.0,
                        "fps": 19.0,
                        "future_metric": "ignored",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    records = runtime.list_stability_samples(project_root=tmp_path)

    assert len(records) == 2
    assert records[0].sampled_at == "2026-07-10 11:00:00"
    assert records[0].gpu_provider == "unavailable"
    assert records[1].gpu_memory_pct is None


def test_stability_period_report_aggregates_gpu_pressure_and_cleanup(tmp_path, monkeypatch) -> None:
    now = datetime.now().replace(microsecond=0)
    snapshots = iter(
        [
            _resource(),
            _resource(
                gpu_memory_pct=50.0,
                gpu_temperature_c=75.0,
                thermal_state="yellow",
                inference_memory_alert_active=True,
                inference_degraded=True,
                inference_pressure_episode_id="memory-pressure-2",
                inference_cleanup_count=3,
                inference_cleanup_attempt_count=4,
            ),
        ]
    )
    monkeypatch.setattr(
        runtime,
        "collect_runtime_resource_snapshot",
        lambda config=None: next(snapshots),
    )
    runtime.record_stability_sample(
        project_root=tmp_path,
        sampled_at=now - timedelta(minutes=2),
        fps=20.0,
        config=_Config(),
    )
    runtime.record_stability_sample(
        project_root=tmp_path,
        sampled_at=now - timedelta(minutes=1),
        fps=18.0,
        config=_Config(),
    )

    report = runtime.generate_stability_period_report(
        project_root=tmp_path,
        period="daily",
        now=now,
        config=_Config(),
    )
    report_text = Path(report.report_path).read_text(encoding="utf-8")

    assert report.avg_gpu_memory_pct == 40.0
    assert report.max_gpu_temperature_c == 75.0
    assert report.pressure_sample_count == 1
    assert report.degraded_sample_count == 1
    assert report.cleanup_success_count == 2
    assert report.cleanup_attempt_count == 3
    assert report.gpu_providers == ["nvidia_smi"]
    assert "平均 GPU 显存: 40.0%" in report_text
    assert "最高 GPU 温度: 75.0°C" in report_text
    assert "缓存清理: 2/3 次成功" in report_text
    assert "保护 降级" in report_text


def test_stability_inspection_report_contains_runtime_protection(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        runtime,
        "collect_runtime_resource_snapshot",
        lambda config=None: _resource(
            inference_memory_alert_active=True,
            inference_pressure_episode_id="memory-pressure-7",
            inference_cleanup_count=4,
            inference_cleanup_attempt_count=5,
        ),
    )

    record = runtime.run_stability_inspection(
        project_root=tmp_path,
        fps=17.0,
        config=_Config(),
    )
    report_text = Path(record.report_path).read_text(encoding="utf-8")

    assert record.gpu_provider == "nvidia_smi"
    assert record.inference_memory_alert_active is True
    assert record.inference_pressure_episode_id == "memory-pressure-7"
    assert "推理内存保护: 黄线保护" in report_text
    assert "压力周期: memory-pressure-7" in report_text
    assert "缓存清理: 4/5 次成功" in report_text
