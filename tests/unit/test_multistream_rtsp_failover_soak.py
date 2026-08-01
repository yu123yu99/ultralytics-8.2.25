from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from yolov8.simulation import multistream_rtsp_failover_soak as multistream_module
from yolov8.simulation.backend_failover_soak_resources import SoakResourceSnapshot
from yolov8.simulation.multistream_rtsp_failover_soak import (
    MultiStreamRTSPFailoverRunner,
)
from yolov8.simulation.real_backend_failover_config import IsolatedConfigOverlay
from yolov8.utils.config import get_config


class _Clock:
    def __init__(self) -> None:
        self.value = 100.0

    def monotonic(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += max(float(seconds), 0.0001)


class _Controller:
    def __init__(self, stream_count: int) -> None:
        self.online = [True] * stream_count
        self.running = [True] * stream_count
        self.sessions = [1] * stream_count
        self.reconnect_counts = [0] * stream_count
        self.frame_ids = [0] * stream_count
        self.publisher_pids = [2_100_000_000 + index for index in range(stream_count)]
        self.server_pid = 2_100_000_100


class _Fixture:
    def __init__(self, config, controller: _Controller) -> None:
        self.config = config
        self._controller = controller

    @property
    def urls(self) -> list[str]:
        return [
            f"rtsp://{self.config.bind_host}:{self.config.port}/"
            f"{self.config.path_prefix}_{index}"
            for index in range(self.config.stream_count)
        ]

    @property
    def publisher_pids(self) -> list[int]:
        return [
            pid
            for index, pid in enumerate(self._controller.publisher_pids)
            if self._controller.online[index]
        ]

    @property
    def server_pid(self) -> int:
        return self._controller.server_pid

    def start(self):
        return self

    def stop_publisher(self, index: int) -> None:
        self._controller.online[index] = False

    def start_publisher(self, index: int) -> int:
        self._controller.publisher_pids[index] += 100
        self._controller.online[index] = True
        self._controller.reconnect_counts[index] += 1
        self._controller.sessions[index] += 1
        self._controller.frame_ids[index] = 0
        return self._controller.publisher_pids[index]

    def stop(self) -> None:
        self._controller.online = [False] * len(self._controller.online)


class _Manager:
    def __init__(self, controller: _Controller) -> None:
        self._controller = controller
        self._monitor_thread = None

    def get_status(self) -> list[dict]:
        return [
            {
                "channel_id": str(index),
                "is_running": self._controller.running[index]
                and self._controller.online[index],
                "is_reconnecting": self._controller.running[index]
                and not self._controller.online[index],
                "reconnect_count": self._controller.reconnect_counts[index],
                "frame_count": self._controller.frame_ids[index],
                "last_frame_age_sec": 0.0,
            }
            for index in range(len(self._controller.online))
        ]

    def get_all_channels(self) -> dict:
        return {}

    def stop_all(self) -> None:
        self._controller.running = [False] * len(self._controller.running)


class _Engine:
    model = object()

    def __init__(self, gate, production: Path, emergency: Path) -> None:
        self._gate = gate
        self._production = production
        self._emergency = emergency
        self._state = "production"
        self.released = False

    def load_model(self) -> None:
        if self._gate.should_fail(self._production):
            self._state = "emergency"

    def recover_if_ready(self) -> None:
        if self._state == "emergency" and not self._gate.enabled:
            self._state = "recovered"

    def predict_raw(self, source, **_kwargs):
        return [object() for _item in source]

    @property
    def status(self) -> dict:
        if self._state == "emergency":
            return {
                "backend": "openvino",
                "device": "cpu",
                "model_path": str(self._emergency),
                "admission": "emergency",
                "acceptance": "passed",
                "degraded": True,
                "recovery": {"state": "scheduled", "attempt_count": 0},
            }
        recovered = self._state == "recovered"
        return {
            "backend": "pytorch",
            "device": "cuda:0",
            "model_path": str(self._production),
            "admission": "production",
            "acceptance": "passed",
            "degraded": False,
            "recovery": {
                "state": "recovered" if recovered else "idle",
                "attempt_count": 1 if recovered else 0,
            },
        }

    def release(self) -> None:
        self.released = True


class _Detector:
    def __init__(
        self,
        *,
        camera_sources,
        rtsp_manager,
        inference_engine,
        **_kwargs,
    ) -> None:
        self.camera_sources = tuple(camera_sources)
        self.manager = rtsp_manager
        self.engine = inference_engine
        self.controller = rtsp_manager._controller
        self.running = False

    @property
    def backend_status(self) -> dict:
        return dict(self.engine.status)

    def start(self) -> bool:
        self.running = True
        return True

    def reload_backend_policy(self) -> dict:
        self.engine.load_model()
        return self.backend_status

    def detect_all(self) -> dict[int, dict]:
        self.engine.recover_if_ready()
        results: dict[int, dict] = {}
        for camera_id in range(len(self.controller.online)):
            if not (
                self.running
                and self.controller.running[camera_id]
                and self.controller.online[camera_id]
            ):
                continue
            self.controller.frame_ids[camera_id] += 1
            results[camera_id] = {
                "frame_count": self.controller.frame_ids[camera_id],
                "stream_session_id": (
                    f"camera-{camera_id}-session-{self.controller.sessions[camera_id]}"
                ),
                "num_detections": 1,
            }
        return results

    def close(self) -> bool:
        self.running = False
        self.manager.stop_all()
        return True

    def get_statistics(self) -> dict[str, int]:
        return {"error_count": 0}


def _resource_sampler(label, _device_index, _providers) -> SoakResourceSnapshot:
    mib = 1024 * 1024
    return SoakResourceSnapshot(
        label=label,
        rss_bytes=100 * mib,
        thread_count=4,
        gpu_available=False,
        gpu_provider="unavailable",
        gpu_memory_scope="unavailable",
        gpu_memory_used_bytes=None,
        gpu_memory_total_bytes=None,
        torch_cuda_available=False,
        torch_allocated_bytes=None,
        torch_reserved_bytes=None,
        handle_count=10,
    )


def test_multistream_runner_isolates_target_across_repeated_outages_without_models(
    tmp_path,
    monkeypatch,
) -> None:
    production = tmp_path / "production.pt"
    emergency = tmp_path / "emergency.xml"
    controller = _Controller(stream_count=4)
    clock = _Clock()
    base = get_config("config.yaml")
    config = IsolatedConfigOverlay(
        base,
        {
            "inference.backend_policy.real_drill.recovery_initial_delay_sec": 0.001,
            "inference.backend_policy.real_drill.recovery_retry_interval_sec": 0.001,
            "inference.backend_policy.real_drill.recovery_max_retry_interval_sec": 0.01,
            "inference.backend_policy.real_drill.recovery_timeout_sec": 0.5,
            "inference.backend_policy.real_drill.video_soak.startup_timeout_sec": 0.5,
            "inference.backend_policy.real_drill.video_soak.phase_timeout_sec": 0.5,
            "inference.backend_policy.real_drill.video_soak.stop_timeout_sec": 0.5,
            "inference.backend_policy.real_drill.video_soak.maximum_transition_latency_ms": 1000.0,
            "inference.backend_policy.real_drill.video_soak.require_gpu_telemetry": False,
            "inference.backend_policy.real_drill.rtsp_soak.work_root": str(tmp_path),
            "inference.backend_policy.real_drill.rtsp_soak.port": 28555,
            "inference.backend_policy.real_drill.rtsp_soak.outage_duration_sec": 0.01,
            "inference.backend_policy.real_drill.rtsp_soak.maximum_disconnect_detection_ms": 100.0,
            "inference.backend_policy.real_drill.rtsp_soak.maximum_reconnect_latency_ms": 100.0,
            "inference.backend_policy.real_drill.rtsp_soak.rtsp_disconnect_timeout_sec": 0.001,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.stream_count": 4,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.target_stream_index": 0,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.outage_cycles": 2,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.baseline_results_per_stream": 2,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.degraded_results_per_stream": 2,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.post_reconnect_results_per_stream": 2,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.recovered_results_per_stream": 2,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.minimum_unaffected_results_during_outage": 2,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.stability_window_sec": 0.003,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.stability_timeout_sec": 0.1,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.maximum_stable_frame_age_sec": 0.1,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.phase_timeout_sec": 0.5,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.poll_interval_sec": 0.001,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.maximum_unaffected_result_gap_ms": 100.0,
            "inference.backend_policy.real_drill.multistream_rtsp_soak.maximum_batch_latency_ms": 1000.0,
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
        multistream_module,
        "validate_real_failover_policy",
        lambda _config, _settings: policy,
    )
    monkeypatch.setattr(
        multistream_module.InferenceGateway,
        "get_existing_instance",
        classmethod(lambda _cls: None),
    )

    report = MultiStreamRTSPFailoverRunner(
        config,
        engine_factory=lambda _overlay, gate: _Engine(
            gate,
            production,
            emergency,
        ),
        detector_factory=_Detector,
        manager_factory=lambda **_kwargs: _Manager(controller),
        fixture_factory=lambda fixture_config: _Fixture(
            fixture_config,
            controller,
        ),
        resource_sampler=_resource_sampler,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    ).run()

    assert report.passed is True
    assert report.cycles_completed == 2
    assert report.degraded.backend_status["backend"] == "openvino"
    assert report.recovered.backend_status["backend"] == "pytorch"
    assert all(
        set(cycle.unaffected_result_counts) == {"1", "2", "3"}
        and min(cycle.unaffected_result_counts.values()) >= 2
        for cycle in report.cycles
    )
    assert all(
        cycle.unaffected_reconnect_deltas == {"1": 0, "2": 0, "3": 0}
        for cycle in report.cycles
    )
    assert report.cycles[0].target_session_before != report.cycles[0].target_session_after
    assert report.cycles[1].target_session_before != report.cycles[1].target_session_after
    assert report.continuity["source_frame_regressions"] == 0
    assert len(report.backend_status_history) == 3
    assert report.safety["training_started"] is False
    assert report.safety["external_network_accessed"] is False
    assert report.fixture["temporary_artifacts_cleaned"] is True
