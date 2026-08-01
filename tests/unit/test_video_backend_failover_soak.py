from __future__ import annotations

from pathlib import Path
import threading
import time

from yolov8.core.inference.backend_policy import (
    BackendCandidateHealth,
    BackendPolicySelection,
)
from yolov8.core.inference.backend_policy_config import (
    ProductionBackendPolicySettings,
)
from yolov8.core.inference.backend_runtime_status import build_backend_runtime_status
from yolov8.simulation import real_backend_failover_drill as drill_module
from yolov8.simulation import video_backend_failover_soak as video_module
from yolov8.simulation.backend_failover_soak_resources import SoakResourceSnapshot
from yolov8.simulation.video_backend_failover_config import (
    VideoBackendFailoverSettings,
)
from yolov8.simulation.video_backend_failover_soak import (
    VideoBackendFailoverRunner,
)


class _Config:
    def __init__(self, path: Path, values: dict) -> None:
        self.config_path = str(path)
        self._values = values

    def get(self, key: str, default=None):
        value = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def _config(tmp_path: Path) -> _Config:
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"image")
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"video")
    production = tmp_path / "model.pt"
    production.write_bytes(b"production")
    emergency = tmp_path / "model_openvino_model"
    emergency.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("source: unchanged\n", encoding="utf-8")
    return _Config(
        config_path,
        {
            "prediction": {"imgsz": 640},
            "inference": {
                "backend_policy": {
                    "enabled": True,
                    "health_check_on_startup": False,
                    "enable_emergency_fallback": True,
                    "allow_experimental_automatic": False,
                    "real_drill": {
                        "image": str(image),
                        "emergency_backend": "openvino",
                        "recovery_initial_delay_sec": 0.001,
                        "recovery_retry_interval_sec": 0.001,
                        "recovery_max_retry_interval_sec": 0.002,
                        "recovery_backoff_multiplier": 2.0,
                        "recovery_timeout_sec": 2.0,
                        "poll_interval_sec": 0.001,
                        "video_soak": {
                            "source": str(video),
                            "rounds": 2,
                            "baseline_frames": 2,
                            "frames_per_phase": 2,
                            "startup_timeout_sec": 2.0,
                            "phase_timeout_sec": 2.0,
                            "stop_timeout_sec": 2.0,
                            "poll_interval_sec": 0.001,
                            "maximum_frame_gap_ms": 1000.0,
                            "maximum_source_frame_gap": 10,
                            "maximum_transition_latency_ms": 1000.0,
                            "maximum_rss_growth_mb": 10.0,
                            "maximum_gpu_memory_growth_mb": 10.0,
                            "maximum_handle_growth": 2,
                            "maximum_thread_growth": 2,
                            "maximum_steady_state_rss_growth_mb": 2.0,
                            "maximum_steady_state_gpu_memory_growth_mb": 2.0,
                            "maximum_steady_state_handle_growth": 2,
                            "maximum_steady_state_thread_growth": 2,
                            "gpu_device_index": 0,
                            "require_gpu_telemetry": True,
                            "gpu_telemetry_providers": ["torch"],
                            "loop_source": True,
                            "runtime_integrations_enabled": False,
                        },
                    },
                    "candidates": [
                        {
                            "backend": "pytorch",
                            "artifact": str(production),
                            "device": "cpu",
                            "admission": "production",
                            "acceptance": "passed",
                            "enabled": True,
                        },
                        {
                            "backend": "openvino",
                            "artifact": str(emergency),
                            "device": "cpu",
                            "admission": "emergency",
                            "acceptance": "passed",
                            "enabled": True,
                        },
                    ],
                }
            },
        },
    )


def _recovery(state: str, attempts: int) -> dict:
    return {
        "enabled": True,
        "state": state,
        "attempt_count": attempts,
        "last_error": "",
    }


class _Engine:
    def __init__(self, config, fault_gate, production, emergency) -> None:
        self.config = config
        self._fault_gate = fault_gate
        self._production = production
        self._emergency = emergency
        self._selection = None
        self._active_backend = ""
        self._active_device = ""
        self._active_path = ""
        self._recovery = _recovery("not_needed", 0)
        self._observability = {
            "enabled": True,
            "notifications_enabled": False,
            "state": "healthy",
        }
        self.model = object()
        self.released = False
        self._lock = threading.RLock()

    @property
    def backend_policy_status(self):
        with self._lock:
            self._recover_if_ready()
            return self._selection

    @property
    def active_backend(self):
        with self._lock:
            return self._active_backend

    @property
    def active_backend_device(self):
        with self._lock:
            return self._active_device

    @property
    def active_model_path(self):
        with self._lock:
            return self._active_path

    @property
    def backend_recovery_status(self):
        with self._lock:
            self._recover_if_ready()
            return dict(self._recovery)

    @property
    def backend_observability_status(self):
        with self._lock:
            self._recover_if_ready()
            return dict(self._observability)

    def backend_runtime_snapshot(self):
        with self._lock:
            self._recover_if_ready()
            return {
                "active_backend": self._active_backend,
                "active_backend_device": self._active_device,
                "active_model_path": self._active_path,
                "backend_policy_status": self._selection,
            }

    def load_model(self) -> None:
        with self._lock:
            if self._selection is None:
                self._select(self._production, degraded=False)
                return
            assert self._fault_gate.should_fail(self._production.artifact)
            self._select(self._emergency, degraded=True)
            self._recovery = _recovery("scheduled", 0)
            self._observability["state"] = "degraded"

    def release(self) -> None:
        self.released = True

    def _recover_if_ready(self) -> None:
        if (
            self._selection is None
            or not self._selection.degraded
            or self._fault_gate.enabled
        ):
            return
        self._select(self._production, degraded=False)
        self._recovery = _recovery("recovered", 1)
        self._observability["state"] = "healthy"

    def _select(self, candidate, *, degraded: bool) -> None:
        alternate = (
            self._emergency if candidate is self._production else self._production
        )
        self._selection = BackendPolicySelection(
            candidate=candidate,
            degraded=degraded,
            attempts=(
                BackendCandidateHealth(alternate, "load_failed", "alternate"),
                BackendCandidateHealth(candidate, "selected", "selected"),
            ),
        )
        self._active_backend = candidate.backend
        self._active_device = candidate.device
        self._active_path = str(candidate.artifact)


class _Signal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, callback) -> None:
        self._callbacks.append(callback)

    def emit(self, *args) -> None:
        for callback in tuple(self._callbacks):
            callback(*args)


class _Manager:
    def __init__(self, owner) -> None:
        self._owner = owner

    def get_all_channels(self):
        return {}

    def get_status(self):
        return [
            {
                "channel_id": "fake",
                "source": self._owner.source,
                "is_running": self._owner.isRunning(),
                "frame_count": self._owner.frame_id,
                "reconnect_count": 0,
            }
        ]


class _VideoThread:
    def __init__(self, *, engine_factory) -> None:
        self._engine_factory = engine_factory
        self._config = None
        self._engine = None
        self._rtsp_manager = None
        self._running = False
        self._worker = None
        self._reload = threading.Event()
        self.source = ""
        self.frame_id = 0
        self.stats_updated = _Signal()
        self.backend_status_changed = _Signal()
        self.status_changed = _Signal()
        self.error_occurred = _Signal()
        self.backend_policy_reload_succeeded = _Signal()
        self.backend_policy_reload_failed = _Signal()

    def set_source(self, source):
        self.source = str(source)

    def set_show_frames(self, _enabled):
        return None

    def set_runtime_integrations_enabled(self, _enabled):
        return None

    def start(self):
        self._running = True
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _run(self):
        try:
            self.status_changed.emit("Running")
            self._engine = self._engine_factory(self._config)
            self._engine.load_model()
            self._rtsp_manager = _Manager(self)
            last_key = None
            while self._running:
                if self._reload.is_set():
                    self._reload.clear()
                    self._engine.load_model()
                    status = build_backend_runtime_status(self._engine)
                    self.backend_status_changed.emit(status)
                    self.backend_policy_reload_succeeded.emit(status)
                status = build_backend_runtime_status(self._engine)
                key = (
                    status.get("backend"),
                    status.get("degraded"),
                    status.get("recovery", {}).get("state"),
                )
                if key != last_key:
                    self.backend_status_changed.emit(status)
                    last_key = key
                self.frame_id += 1
                self.stats_updated.emit(
                    {
                        "frame_idx": self.frame_id,
                        "source_frame_id": self.frame_id,
                        "stream_session_id": "session-1",
                        "source_timestamp": time.monotonic(),
                        "timestamp": time.time(),
                        "fps": 30.0,
                        "count": 2,
                    }
                )
                time.sleep(0.001)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if self._engine is not None:
                self._engine.release()
            self._engine = None
            self._rtsp_manager = None
            self._running = False
            self.status_changed.emit("Stopped")

    def request_backend_policy_reload(self):
        self._reload.set()

    def stop(self):
        self._running = False

    def wait(self, timeout_ms):
        if self._worker is not None:
            self._worker.join(timeout_ms / 1000.0)
        return not self.isRunning()

    def isRunning(self):
        return self._running


def _resource_sampler(label, _device_index, _providers):
    final_offset = 2 if label == "final_recovered" else 1
    mib = 1024 * 1024
    return SoakResourceSnapshot(
        label=label,
        rss_bytes=(100 + final_offset) * mib,
        thread_count=4 + final_offset,
        gpu_available=True,
        gpu_provider="torch",
        gpu_memory_scope="device",
        gpu_memory_used_bytes=300 * mib,
        gpu_memory_total_bytes=1000 * mib,
        torch_cuda_available=True,
        torch_allocated_bytes=100 * mib,
        torch_reserved_bytes=(200 + final_offset) * mib,
        handle_count=10 + final_offset,
    )


def _patch_policy(monkeypatch) -> None:
    def policy_from_config(cls, config):
        return cls(
            ProductionBackendPolicySettings.from_config(config),
            dependency_checker=lambda _backend: (True, "ready"),
            device_checker=lambda _device: (True, "ready"),
        )

    monkeypatch.setattr(
        drill_module.ProductionBackendPolicy,
        "from_config",
        classmethod(policy_from_config),
    )
    monkeypatch.setattr(
        video_module.InferenceGateway,
        "get_existing_instance",
        classmethod(lambda _cls: None),
    )


def test_video_failover_settings_are_config_driven(tmp_path) -> None:
    settings = VideoBackendFailoverSettings.from_config(_config(tmp_path))

    assert settings.rounds == 2
    assert settings.source.name == "sample.mp4"
    assert settings.loop_source is True
    assert settings.runtime_integrations_enabled is False


def test_video_failover_runs_through_production_thread_contract(
    tmp_path,
    monkeypatch,
) -> None:
    config = _config(tmp_path)
    _patch_policy(monkeypatch)
    candidates = ProductionBackendPolicySettings.from_config(config).candidates
    production, emergency = candidates

    report = VideoBackendFailoverRunner(
        config,
        engine_factory=lambda overlay, gate: _Engine(
            overlay,
            gate,
            production,
            emergency,
        ),
        video_thread_factory=_VideoThread,
        resource_sampler=_resource_sampler,
        event_pump=lambda: None,
    ).run()

    assert report.passed is True
    assert report.rounds_completed == 2
    assert report.frame_totals["source_frame_regressions"] == 0
    assert all(item.degraded.backend == "openvino" for item in report.rounds)
    assert all(item.recovered.backend == "pytorch" for item in report.rounds)
    assert report.resource_trend["handle_positive_growth"] == 1
    assert report.resource_trend["thread_positive_growth"] == 1
    assert report.config_integrity["unchanged"] is True
    assert report.safety["training_started"] is False
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == (
        "source: unchanged\n"
    )
