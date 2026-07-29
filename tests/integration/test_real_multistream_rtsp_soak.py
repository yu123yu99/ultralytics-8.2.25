"""Opt-in real multi-stream RTSP and CUDA batch-inference acceptance."""

from __future__ import annotations

import gc
import json
import os
import socket
import statistics
import time
from pathlib import Path

import psutil
import pytest

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.local_rtsp_fixture import (
    LocalRTSPFixture,
    LocalRTSPFixtureConfig,
    resolve_mediamtx_binary,
)
from yolov8.core.multi_camera_detector import MultiCameraDetector
from yolov8.core.rtsp_stream_manager import RTSPStreamManager


pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("YOLOV8_RUN_MULTISTREAM_RTSP_SOAK") != "1",
        reason="set YOLOV8_RUN_MULTISTREAM_RTSP_SOAK=1 to run multi-stream soak",
    ),
]


class _AcceptanceConfig:
    def __init__(self, model_path: str, fixture_fps: float) -> None:
        self._base = GUIConfigManager()
        self._values = {
            "prediction.model_path": model_path,
            "prediction.device": 0,
            "prediction.imgsz": 640,
            "prediction.half": False,
            "prediction.conf": 0.25,
            "prediction.iou": 0.45,
            "prediction.sys_mem_yellow_pct": 95.0,
            "prediction.sys_mem_orange_pct": 98.0,
            "prediction.max_sys_mem_pct": 100.0,
            "prediction.gpu_mem_yellow_pct": 95.0,
            "prediction.gpu_mem_orange_pct": 98.0,
            "prediction.max_gpu_mem_pct": 100.0,
            "video.fps": fixture_fps,
            "inference.model_cache_enabled": True,
            "inference.model_cache_max_entries": 1,
            "inference.clear_cuda_cache_on_release": True,
            "inference.rtsp_open_timeout_ms": 2000,
            "inference.rtsp_read_timeout_ms": 2000,
            "inference.rtsp_capture_options": "rtsp_transport;tcp",
            "inference.rtsp_buffer_size": 2,
            "inference.rtsp_backoff_base_sec": 1.0,
            "inference.rtsp_backoff_max_sec": 4.0,
            "inference.rtsp_reconnect_exp_base": 2.0,
            "inference.rtsp_reconnect_jitter_ratio": 0.0,
            "inference.rtsp_reconnect_check_interval_sec": 0.1,
            "inference.rtsp_shm_size_bytes": 2 * 1024 * 1024,
            "inference.rtsp_disconnect_timeout_sec": 2.0,
            "inference.rtsp_process_stop_timeout_sec": 1.0,
            "inference.rtsp_startup_timeout_sec": 25.0,
            "inference.rtsp_reconnect_startup_timeout_sec": 25.0,
            "inference.rtsp_reconnect_probe_enabled": True,
            "inference.rtsp_reconnect_probe_timeout_sec": 0.25,
            "inference.rtsp_reconnect_probe_retry_sec": 0.5,
        }

    def get(self, key: str, default=None):
        return self._values.get(key, self._base.get(key, default))


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        return max(float(os.environ.get(name, default)), minimum)
    except (TypeError, ValueError):
        return max(default, minimum)


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(max(value, minimum), maximum)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cuda_allocated_mb() -> float:
    import torch

    return torch.cuda.memory_allocated() / (1024**2)


def _handle_count(process: psutil.Process) -> int:
    counter = getattr(process, "num_handles", None) or getattr(
        process, "num_fds", None
    )
    return int(counter()) if callable(counter) else 0


def _tail_growth(samples: list[float]) -> float:
    if len(samples) < 4:
        return 0.0
    window = max(len(samples) // 4, 1)
    return statistics.median(samples[-window:]) - statistics.median(
        samples[:window]
    )


def _require_assets(project_root: Path) -> tuple[Path, Path, Path]:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model_path = project_root / "yolov8" / "weights" / "yolov8n.pt"
    source_image = project_root / "data" / "samples" / "bus.jpg"
    mediamtx = Path(resolve_mediamtx_binary())
    for asset in (model_path, source_image, mediamtx):
        if not asset.is_file():
            pytest.skip(f"multi-stream acceptance asset is missing: {asset}")
    return model_path, source_image, mediamtx


def _record_capture_pids(manager: RTSPStreamManager, target: set[int]) -> None:
    for info in manager.get_all_channels().values():
        process = info._process
        if process is not None and process.pid:
            target.add(process.pid)


def _wait_for_warmup(
    detector: MultiCameraDetector,
    stream_count: int,
    timeout_sec: float,
    infer_interval_sec: float,
) -> dict[int, object]:
    expected = set(range(stream_count))
    deadline = time.monotonic() + timeout_sec
    latest: dict[int, object] = {}
    while time.monotonic() < deadline:
        latest = detector.detect_all()
        if set(latest) == expected and _cuda_allocated_mb() > 0.0:
            return latest
        time.sleep(infer_interval_sec)
    pytest.fail(
        f"multi-stream CUDA warmup timed out; active channels={sorted(latest)}"
    )


def _wait_for_stable_streams(
    detector: MultiCameraDetector,
    manager: RTSPStreamManager,
    stream_count: int,
    stable_sec: float,
    timeout_sec: float,
    infer_interval_sec: float,
) -> dict[int, int]:
    expected = set(range(stream_count))
    deadline = time.monotonic() + timeout_sec
    stable_since: float | None = None
    while time.monotonic() < deadline:
        results = detector.detect_all()
        statuses = manager.get_status()
        healthy = set(results) == expected and len(statuses) == stream_count and all(
            status["is_running"]
            and not status["is_reconnecting"]
            and status["last_frame_age_sec"] is not None
            and status["last_frame_age_sec"] <= 1.0
            for status in statuses
        )
        now = time.monotonic()
        if healthy:
            stable_since = stable_since or now
            if now - stable_since >= stable_sec:
                return {
                    int(status["channel_id"]): int(status["reconnect_count"])
                    for status in statuses
                }
        else:
            stable_since = None
        time.sleep(infer_interval_sec)
    pytest.fail(f"streams did not remain healthy for {stable_sec}s")


def test_real_multistream_rtsp_disconnect_recovery_and_resource_soak(tmp_path):
    duration_sec = _env_float("YOLOV8_MULTISTREAM_SOAK_SECONDS", 90.0, 20.0)
    stream_count = _env_int("YOLOV8_MULTISTREAM_COUNT", 4, 2, 8)
    fixture_fps = _env_float("YOLOV8_MULTISTREAM_FIXTURE_FPS", 8.0, 1.0)
    infer_interval_sec = _env_float(
        "YOLOV8_MULTISTREAM_INFER_INTERVAL_SEC", 0.125, 0.02
    )
    sample_interval_sec = _env_float(
        "YOLOV8_MULTISTREAM_SAMPLE_INTERVAL_SEC", 1.0, 0.25
    )
    stable_warmup_sec = _env_float(
        "YOLOV8_MULTISTREAM_STABLE_WARMUP_SEC", 5.0, 2.0
    )
    outage_at_sec = min(
        _env_float("YOLOV8_MULTISTREAM_OUTAGE_AT_SEC", 15.0, 2.0),
        duration_sec * 0.45,
    )
    outage_duration_sec = min(
        _env_float("YOLOV8_MULTISTREAM_OUTAGE_SECONDS", 7.0, 3.0),
        duration_sec * 0.3,
    )
    outage_cycles = _env_int("YOLOV8_MULTISTREAM_OUTAGE_CYCLES", 1, 1, 20)
    outage_interval_sec = _env_float(
        "YOLOV8_MULTISTREAM_OUTAGE_INTERVAL_SEC", 60.0, outage_duration_sec + 2.0
    )
    max_rss_growth_mb = _env_float(
        "YOLOV8_MULTISTREAM_MAX_RSS_MB", 256.0, 1.0
    )
    max_vram_growth_mb = _env_float(
        "YOLOV8_MULTISTREAM_MAX_VRAM_MB", 128.0, 1.0
    )
    max_handle_growth = _env_int(
        "YOLOV8_MULTISTREAM_MAX_HANDLE_GROWTH", 16, 0, 1024
    )
    max_thread_growth = _env_int(
        "YOLOV8_MULTISTREAM_MAX_THREAD_GROWTH", 4, 0, 128
    )

    project_root = Path(__file__).resolve().parents[2]
    model_path, source_image, mediamtx = _require_assets(project_root)
    config = _AcceptanceConfig(str(model_path), fixture_fps)
    process = psutil.Process()
    initial_vram_mb = _cuda_allocated_mb()
    fixture = LocalRTSPFixture(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(mediamtx),
            source_image=str(source_image),
            work_dir=str(tmp_path / "multi_rtsp"),
            port=_free_tcp_port(),
            stream_count=stream_count,
            fixture_fps=fixture_fps,
            publisher_ready_sec=0.5,
        )
    )
    manager = RTSPStreamManager(config)
    detector: MultiCameraDetector | None = None
    managed_pids: set[int] = set()
    rss_samples: list[float] = []
    vram_samples: list[float] = []
    handle_samples: list[int] = []
    thread_samples: list[int] = []
    capture_fps_samples: dict[int, list[float]] = {
        index: [] for index in range(stream_count)
    }
    result_counts = {index: 0 for index in range(stream_count)}
    reconnect_counts = {index: 0 for index in range(stream_count)}
    baseline_reconnect_counts = {index: 0 for index in range(stream_count)}
    outage_continuity_snapshots: list[tuple[dict[int, int], dict[int, int]]] = []
    recovered_cycles = 0
    warm_rss_mb = process.memory_info().rss / (1024**2)
    warm_vram_mb = initial_vram_mb
    warm_handles = _handle_count(process)
    warm_threads = process.num_threads()

    try:
        fixture.start()
        managed_pids.update(fixture.publisher_pids)
        if fixture.server_pid:
            managed_pids.add(fixture.server_pid)
        detector = MultiCameraDetector(
            model_path=str(model_path),
            camera_sources=fixture.urls,
            rtsp_manager=manager,
            config_manager=config,
        )
        detector.start()
        _record_capture_pids(manager, managed_pids)
        _wait_for_warmup(detector, stream_count, 60.0, infer_interval_sec)
        baseline_reconnect_counts = _wait_for_stable_streams(
            detector,
            manager,
            stream_count,
            stable_warmup_sec,
            60.0,
            infer_interval_sec,
        )

        warm_rss_mb = process.memory_info().rss / (1024**2)
        warm_vram_mb = _cuda_allocated_mb()
        warm_handles = _handle_count(process)
        warm_threads = process.num_threads()
        started_at = time.monotonic()
        next_sample_at = started_at
        publisher_stopped = False
        awaiting_recovery = False
        completed_outage_cycles = 0
        current_outage_started_at = 0.0
        next_outage_at = outage_at_sec

        while time.monotonic() - started_at < duration_sec:
            now = time.monotonic()
            elapsed = now - started_at
            if (
                not publisher_stopped
                and not awaiting_recovery
                and completed_outage_cycles < outage_cycles
                and elapsed >= next_outage_at
            ):
                counts_before_outage = {
                    index: result_counts[index]
                    for index in range(1, stream_count)
                }
                fixture.stop_publisher(0)
                publisher_stopped = True
                current_outage_started_at = elapsed
            if (
                publisher_stopped
                and elapsed >= current_outage_started_at + outage_duration_sec
            ):
                counts_after_outage = {
                    index: result_counts[index]
                    for index in range(1, stream_count)
                }
                outage_continuity_snapshots.append(
                    (counts_before_outage, counts_after_outage)
                )
                managed_pids.add(fixture.start_publisher(0))
                publisher_stopped = False
                awaiting_recovery = True
                completed_outage_cycles += 1

            results = detector.detect_all()
            for camera_id in results:
                result_counts[camera_id] += 1
            if awaiting_recovery and 0 in results:
                recovered_cycles += 1
                awaiting_recovery = False
                next_outage_at = elapsed + outage_interval_sec

            _record_capture_pids(manager, managed_pids)
            expected_publishers = stream_count - int(publisher_stopped)
            assert len(fixture.publisher_pids) == expected_publishers
            assert fixture.server_pid is not None
            if now >= next_sample_at:
                rss_samples.append(process.memory_info().rss / (1024**2))
                vram_samples.append(_cuda_allocated_mb())
                handle_samples.append(_handle_count(process))
                thread_samples.append(process.num_threads())
                for status in manager.get_status():
                    channel = int(status["channel_id"])
                    reconnect_counts[channel] = max(
                        reconnect_counts[channel],
                        int(status["reconnect_count"])
                        - baseline_reconnect_counts[channel],
                    )
                    actual_fps = float(status["actual_fps"] or 0.0)
                    if actual_fps > 0.0:
                        capture_fps_samples[channel].append(actual_fps)
                next_sample_at += sample_interval_sec
                while next_sample_at <= now:
                    next_sample_at += sample_interval_sec
            time.sleep(infer_interval_sec)
    finally:
        if detector is not None:
            detector.close()
        manager.stop_all()
        fixture.stop()

    gc.collect()
    import torch

    torch.cuda.empty_cache()
    alive_managed_pids = [
        pid for pid in managed_pids if psutil.pid_exists(pid)
    ]
    peak_rss_growth_mb = max(rss_samples, default=warm_rss_mb) - warm_rss_mb
    peak_vram_growth_mb = max(vram_samples, default=warm_vram_mb) - warm_vram_mb
    peak_handle_growth = max(handle_samples, default=warm_handles) - warm_handles
    peak_thread_growth = max(thread_samples, default=warm_threads) - warm_threads
    after_release_vram_mb = _cuda_allocated_mb()
    rss_tail_growth_mb = _tail_growth(rss_samples)
    vram_tail_growth_mb = _tail_growth(vram_samples)
    evidence = {
        "duration_sec": duration_sec,
        "stream_count": stream_count,
        "outage_cycles": completed_outage_cycles,
        "recovered_cycles": recovered_cycles,
        "result_counts": result_counts,
        "reconnect_counts": reconnect_counts,
        "baseline_reconnect_counts": baseline_reconnect_counts,
        "median_capture_fps": {
            channel: round(statistics.median(samples), 2) if samples else 0.0
            for channel, samples in capture_fps_samples.items()
        },
        "peak_rss_growth_mb": round(peak_rss_growth_mb, 2),
        "rss_tail_growth_mb": round(rss_tail_growth_mb, 2),
        "peak_vram_growth_mb": round(peak_vram_growth_mb, 2),
        "vram_tail_growth_mb": round(vram_tail_growth_mb, 2),
        "peak_handle_growth": peak_handle_growth,
        "peak_thread_growth": peak_thread_growth,
        "after_release_vram_mb": round(after_release_vram_mb, 2),
        "alive_managed_pids": alive_managed_pids,
        "resource_samples": len(rss_samples),
    }
    evidence_json = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
    (tmp_path / "multistream_acceptance_result.json").write_text(
        evidence_json,
        encoding="utf-8",
    )
    print(evidence_json)

    assert all(count > 0 for count in result_counts.values())
    assert completed_outage_cycles == outage_cycles
    assert reconnect_counts[0] >= outage_cycles
    assert all(reconnect_counts[index] == 0 for index in range(1, stream_count))
    assert recovered_cycles == outage_cycles
    assert all(
        after[index] > before[index]
        for before, after in outage_continuity_snapshots
        for index in range(1, stream_count)
    )
    assert all(capture_fps_samples.values())
    assert peak_rss_growth_mb <= max_rss_growth_mb
    assert peak_vram_growth_mb <= max_vram_growth_mb
    assert rss_tail_growth_mb <= max_rss_growth_mb / 2.0
    assert vram_tail_growth_mb <= max_vram_growth_mb / 2.0
    assert peak_handle_growth <= max_handle_growth
    assert peak_thread_growth <= max_thread_growth
    assert after_release_vram_mb <= initial_vram_mb + 32.0
    assert alive_managed_pids == []
