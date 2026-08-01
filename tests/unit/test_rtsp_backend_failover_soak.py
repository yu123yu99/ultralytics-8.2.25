from __future__ import annotations

from pathlib import Path
import threading
import time
from types import SimpleNamespace

from yolov8.simulation.backend_failover_soak_resources import SoakResourceSnapshot
from yolov8.simulation.real_backend_failover_config import IsolatedConfigOverlay
from yolov8.simulation.rtsp_backend_failover_soak import (
    RTSPBackendFailoverRunner,
    _is_loopback_url,
)
from yolov8.simulation import rtsp_backend_failover_soak as rtsp_module
from yolov8.utils.config import get_config


class _Signal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, callback) -> None:
        self._callbacks.append(callback)

    def emit(self, *args) -> None:
        for callback in tuple(self._callbacks):
            callback(*args)


class _Controller:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.publisher_online = True
        self.is_reconnecting = False
        self.reconnect_count = 0
        self.session_number = 1
        self.publisher_pid = 2_000_000_001
        self.server_pid = 2_000_000_000


class _Fixture:
    def __init__(self, config, controller: _Controller) -> None:
        self.config = config
        self._controller = controller

    @property
    def urls(self):
        return [
            f"rtsp://{self.config.bind_host}:{self.config.port}/"
            f"{self.config.path_prefix}"
        ]

    @property
    def publisher_pids(self):
        with self._controller.lock:
            return (
                [self._controller.publisher_pid]
                if self._controller.publisher_online
                else []
            )

    @property
    def server_pid(self):
        return self._controller.server_pid

    def start(self):
        return self

    def stop_publisher(self, _index):
        with self._controller.lock:
            self._controller.publisher_online = False

    def start_publisher(self, _index):
        with self._controller.lock:
            self._controller.publisher_pid += 1
            self._controller.publisher_online = True
            return self._controller.publisher_pid

    def stop(self):
        with self._controller.lock:
            self._controller.publisher_online = False


class _Manager:
    def __init__(self, owner, controller: _Controller) -> None:
        self._owner = owner
        self._controller = controller

    def get_all_channels(self):
        return {}

    def get_status(self):
        with self._controller.lock:
            reconnecting = self._controller.is_reconnecting
            online = self._controller.publisher_online
            reconnect_count = self._controller.reconnect_count
        return [
            {
                "channel_id": "fake",
                "source": self._owner.source,
                "is_running": online and not reconnecting,
                "is_reconnecting": reconnecting,
                "reconnect_count": reconnect_count,
                "frame_count": self._owner.source_frame_id,
            }
        ]


class _Engine:
    def __init__(self, gate, production: Path, emergency: Path) -> None:
        self._gate = gate
        self._production = production
        self._emergency = emergency
        self._degraded = False
        self._recovered = False

    def load_model(self) -> None:
        if self._gate.should_fail(self._production):
            self._degraded = True
            self._recovered = False
        elif self._degraded:
            self._degraded = False
            self._recovered = True

    def recover_if_ready(self) -> bool:
        if self._degraded and not self._gate.enabled:
            self._degraded = False
            self._recovered = True
            return True
        return False

    def status(self) -> dict:
        if self._degraded:
            return {
                "backend": "openvino",
                "device": "cpu",
                "model_path": str(self._emergency),
                "admission": "emergency",
                "acceptance": "passed",
                "degraded": True,
                "recovery": {"state": "scheduled", "attempt_count": 0},
            }
        return {
            "backend": "pytorch",
            "device": "cuda:0",
            "model_path": str(self._production),
            "admission": "production",
            "acceptance": "passed",
            "degraded": False,
            "recovery": {
                "state": "recovered" if self._recovered else "idle",
                "attempt_count": 1 if self._recovered else 0,
            },
        }

    def release(self) -> None:
        return None


class _VideoThread:
    def __init__(self, *, engine_factory, controller: _Controller) -> None:
        self._engine_factory = engine_factory
        self._controller = controller
        self._config = None
        self._engine = None
        self._rtsp_manager = None
        self._running = False
        self._worker = None
        self._reload = threading.Event()
        self.source = ""
        self.frame_index = 0
        self.source_frame_id = 0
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
            self._rtsp_manager = _Manager(self, self._controller)
            self.backend_status_changed.emit(self._engine.status())
            while self._running:
                if self._reload.is_set():
                    self._reload.clear()
                    self._engine.load_model()
                    status = self._engine.status()
                    self.backend_status_changed.emit(status)
                    self.backend_policy_reload_succeeded.emit(status)
                if self._engine.recover_if_ready():
                    self.backend_status_changed.emit(self._engine.status())

                with self._controller.lock:
                    online = self._controller.publisher_online
                    reconnecting = self._controller.is_reconnecting
                    if not online and not reconnecting:
                        self._controller.is_reconnecting = True
                        self._controller.reconnect_count += 1
                        reconnecting = True
                    elif online and reconnecting:
                        self._controller.is_reconnecting = False
                        self._controller.session_number += 1
                        self.source_frame_id = 0
                        reconnecting = False
                    session = self._controller.session_number
                if not online:
                    if reconnecting:
                        self.status_changed.emit("Reconnecting")
                    time.sleep(0.001)
                    continue

                self.frame_index += 1
                self.source_frame_id += 1
                self.stats_updated.emit(
                    {
                        "frame_idx": self.frame_index,
                        "source_frame_id": self.source_frame_id,
                        "stream_session_id": f"session-{session}",
                        "source_timestamp": time.monotonic(),
                        "timestamp": time.time(),
                        "fps": 30.0,
                        "count": 1,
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
    offset = 1 if label != "baseline_after_warmup" else 0
    mib = 1024 * 1024
    return SoakResourceSnapshot(
        label=label,
        rss_bytes=(100 + offset) * mib,
        thread_count=4 + offset,
        gpu_available=False,
        gpu_provider="unavailable",
        gpu_memory_scope="unavailable",
        gpu_memory_used_bytes=None,
        gpu_memory_total_bytes=None,
        torch_cuda_available=False,
        torch_allocated_bytes=None,
        torch_reserved_bytes=None,
        handle_count=10 + offset,
    )


def test_rtsp_combined_runner_accepts_only_matching_loopback_endpoint() -> None:
    assert _is_loopback_url("rtsp://127.0.0.1:8554/live", "127.0.0.1") is True
    assert _is_loopback_url("rtsp://[::1]:8554/live", "::1") is True
    assert _is_loopback_url("rtsp://192.0.2.1:8554/live", "192.0.2.1") is False
    assert _is_loopback_url("rtsp://127.0.0.1:8554/live", "::1") is False


def test_rtsp_combined_runner_orchestrates_both_faults_without_models(
    tmp_path,
    monkeypatch,
) -> None:
    production = tmp_path / "production.pt"
    emergency = tmp_path / "emergency.xml"
    controller = _Controller()
    base = get_config("config.yaml")
    config = IsolatedConfigOverlay(
        base,
        {
            "inference.backend_policy.real_drill.video_soak.baseline_frames": 2,
            "inference.backend_policy.real_drill.video_soak.frames_per_phase": 2,
            "inference.backend_policy.real_drill.video_soak.startup_timeout_sec": 2.0,
            "inference.backend_policy.real_drill.video_soak.phase_timeout_sec": 2.0,
            "inference.backend_policy.real_drill.video_soak.stop_timeout_sec": 2.0,
            "inference.backend_policy.real_drill.video_soak.poll_interval_sec": 0.001,
            "inference.backend_policy.real_drill.video_soak.maximum_frame_gap_ms": 2000.0,
            "inference.backend_policy.real_drill.video_soak.maximum_transition_latency_ms": 2000.0,
            "inference.backend_policy.real_drill.video_soak.require_gpu_telemetry": False,
            "inference.backend_policy.real_drill.rtsp_soak.work_root": str(tmp_path),
            "inference.backend_policy.real_drill.rtsp_soak.port": 28554,
            "inference.backend_policy.real_drill.rtsp_soak.rounds": 1,
            "inference.backend_policy.real_drill.rtsp_soak.outage_duration_sec": 0.03,
            "inference.backend_policy.real_drill.rtsp_soak.maximum_disconnect_detection_ms": 500.0,
            "inference.backend_policy.real_drill.rtsp_soak.maximum_reconnect_latency_ms": 500.0,
            "inference.backend_policy.real_drill.rtsp_soak.rtsp_disconnect_timeout_sec": 0.01,
        },
    )
    policy = SimpleNamespace(
        candidates=(
            SimpleNamespace(
                artifact=production,
                enabled=True,
                admission="production",
                acceptance="passed",
                backend="pytorch",
                device="cuda:0",
            ),
            SimpleNamespace(
                artifact=emergency,
                enabled=True,
                admission="emergency",
                acceptance="passed",
                backend="openvino",
                device="cpu",
            ),
        )
    )
    monkeypatch.setattr(
        rtsp_module,
        "validate_real_failover_policy",
        lambda _config, _settings: policy,
    )
    monkeypatch.setattr(
        rtsp_module.InferenceGateway,
        "get_existing_instance",
        classmethod(lambda _cls: None),
    )

    report = RTSPBackendFailoverRunner(
        config,
        engine_factory=lambda _overlay, gate: _Engine(
            gate,
            production,
            emergency,
        ),
        video_thread_factory=lambda **kwargs: _VideoThread(
            controller=controller,
            **kwargs,
        ),
        fixture_factory=lambda fixture_config: _Fixture(
            fixture_config,
            controller,
        ),
        resource_sampler=_resource_sampler,
        event_pump=lambda: None,
    ).run()

    assert report.passed is True
    assert report.rounds_completed == 1
    assert report.rounds[0].manager_reconnecting_seen is True
    assert report.rounds[0].runtime_reconnecting_seen is True
    assert report.rounds[0].stream_session_before == "session-1"
    assert report.rounds[0].stream_session_after == "session-2"
    assert report.rounds[0].degraded_after_reconnect.backend == "openvino"
    assert report.rounds[0].recovered.backend == "pytorch"
    assert report.frame_totals["stream_session_count"] == 2
    assert report.safety["external_network_accessed"] is False
    assert report.safety["training_started"] is False
    assert report.fixture["temporary_artifacts_cleaned"] is True
