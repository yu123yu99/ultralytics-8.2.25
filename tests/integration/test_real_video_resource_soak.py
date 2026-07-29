"""Opt-in real CUDA video inference resource-soak acceptance."""

from __future__ import annotations

import gc
import json
import math
import os
import statistics
import time
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import cv2
import psutil
import pytest

from yolov8.apps.hardware_watchdog import HardwareWatchdog
from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.gui.core.video_thread import VideoThread
from yolov8.utils.ops_feature_hub import (
    generate_stability_period_report,
    list_stability_samples,
    record_stability_sample,
)
from yolov8.utils.yolo_model_cache import clear_cached_yolo_model


pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("YOLOV8_RUN_RESOURCE_SOAK_TESTS") != "1",
        reason="set YOLOV8_RUN_RESOURCE_SOAK_TESTS=1 to run resource soak",
    ),
]


class _SoakConfig:
    def __init__(self, model_path: str) -> None:
        self._base = GUIConfigManager()
        self._model_path = model_path
        self._overrides = {
            "prediction.model_path": model_path,
            "prediction.device": 0,
            "prediction.backend": "pytorch",
            "prediction.imgsz": 640,
            "prediction.half": False,
            "prediction.sys_mem_yellow_pct": 95.0,
            "prediction.sys_mem_orange_pct": 98.0,
            "prediction.max_sys_mem_pct": 100.0,
            "prediction.gpu_mem_yellow_pct": 95.0,
            "prediction.gpu_mem_orange_pct": 98.0,
            "prediction.max_gpu_mem_pct": 100.0,
            "video.frame_skip": 0,
            "video.max_fps": 30,
            "webcam.max_retries": 3,
            "webcam.retry_interval": 0.05,
            "inference.model_cache_enabled": True,
            "inference.model_cache_max_entries": 2,
            "inference.clear_cuda_cache_on_release": True,
            "hardware_watchdog.gpu_metric_providers": [
                "nvml",
                "nvidia_smi",
                "torch",
                "paddle",
                "runtime_dashboard",
            ],
            "hardware_watchdog.gpu_command_timeout_sec": 2.0,
        }

    def get(self, key: str, default=None):
        return self._overrides.get(key, self._base.get(key, default))

    def get_model_path(self, default: str = "") -> str:
        return self._model_path or default


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        return max(float(os.environ.get(name, default)), minimum)
    except (TypeError, ValueError):
        return max(default, minimum)


def _cuda_allocated_mb() -> float:
    import torch

    return torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0


def _process_handle_count(process: psutil.Process) -> int:
    counter = getattr(process, "num_handles", None) or getattr(process, "num_fds", None)
    return int(counter()) if callable(counter) else 0


def _tail_growth_mb(samples: list[float]) -> float:
    """Compare stable windows so gradual growth is not hidden by a noisy peak."""
    if len(samples) < 4:
        return 0.0
    window_size = max(len(samples) // 4, 1)
    return statistics.median(samples[-window_size:]) - statistics.median(
        samples[:window_size]
    )


def _require_assets(project_root: Path) -> tuple[Path, Path, Path]:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model_path = project_root / "yolov8" / "weights" / "yolov8n.pt"
    switch_model_path = project_root / "yolov8" / "weights" / "yolo26n.pt"
    source_path = project_root / "data" / "samples" / "bus.mp4"
    for path in (model_path, switch_model_path, source_path):
        if not path.is_file():
            pytest.skip(f"resource-soak asset is missing: {path}")
    return model_path, switch_model_path, source_path


def _build_soak_video(source_path: Path, target_path: Path, duration_sec: float) -> None:
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open soak source: {source_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_fps = 30.0
    target_frames = int(math.ceil((duration_sec + 10.0) * output_fps))
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"cannot create soak video: {target_path}")
    try:
        written = 0
        while written < target_frames:
            ok, frame = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            writer.write(frame)
            written += 1
    finally:
        writer.release()
        capture.release()


def test_real_video_inference_resource_soak(qtbot, tmp_path):
    duration_sec = _env_float("YOLOV8_RESOURCE_SOAK_SECONDS", 60.0, 5.0)
    max_rss_growth_mb = _env_float("YOLOV8_RESOURCE_SOAK_MAX_RSS_MB", 256.0, 1.0)
    max_vram_growth_mb = _env_float("YOLOV8_RESOURCE_SOAK_MAX_VRAM_MB", 128.0, 1.0)
    max_rss_tail_growth_mb = _env_float(
        "YOLOV8_RESOURCE_SOAK_MAX_RSS_TAIL_MB", 64.0, 1.0
    )
    max_vram_tail_growth_mb = _env_float(
        "YOLOV8_RESOURCE_SOAK_MAX_VRAM_TAIL_MB", 32.0, 1.0
    )
    max_handle_growth = _env_float(
        "YOLOV8_RESOURCE_SOAK_MAX_HANDLE_GROWTH", 32.0, 0.0
    )
    max_thread_growth = _env_float(
        "YOLOV8_RESOURCE_SOAK_MAX_THREAD_GROWTH", 8.0, 0.0
    )
    capture_fps_tolerance = _env_float(
        "YOLOV8_RESOURCE_SOAK_CAPTURE_FPS_TOLERANCE", 0.15, 0.01
    )
    sample_interval_sec = _env_float(
        "YOLOV8_RESOURCE_SOAK_SAMPLE_INTERVAL_SEC", 5.0, 1.0
    )
    switch_interval_sec = _env_float(
        "YOLOV8_RESOURCE_SOAK_SWITCH_INTERVAL_SEC", 0.0, 0.0
    )
    project_root = Path(__file__).resolve().parents[2]
    model_path, switch_model_path, source_path = _require_assets(project_root)
    soak_video = tmp_path / "resource_soak.mp4"
    _build_soak_video(source_path, soak_video, duration_sec)

    clear_cached_yolo_model()
    process = psutil.Process()
    baseline_vram_mb = _cuda_allocated_mb()
    config = _SoakConfig(str(model_path))
    thread = VideoThread()
    thread._config = config
    thread.set_source(str(soak_video))
    thread.set_show_frames(False)
    stats: list[dict] = []
    errors: list[str] = []
    switch_requests: list[str] = []
    switch_successes: list[str] = []
    switch_failures: list[tuple[str, str, str]] = []
    switch_latencies_ms: list[float] = []
    switch_started_at: list[float | None] = [None]

    def _on_model_reload_succeeded(model: str) -> None:
        switch_successes.append(model)
        started_at = switch_started_at[0]
        if started_at is not None:
            switch_latencies_ms.append((time.monotonic() - started_at) * 1000.0)
        switch_started_at[0] = None

    def _on_model_reload_failed(requested: str, restored: str, error: str) -> None:
        switch_failures.append((requested, restored, error))
        switch_started_at[0] = None

    thread.stats_updated.connect(lambda value: stats.append(dict(value)))
    thread.error_occurred.connect(errors.append)
    thread.model_reload_succeeded.connect(_on_model_reload_succeeded)
    thread.model_reload_failed.connect(_on_model_reload_failed)

    rss_samples_mb: list[float] = []
    vram_samples_mb: list[float] = []
    handle_samples: list[int] = []
    thread_samples: list[int] = []
    capture_fps_samples: list[float] = []
    reconnect_samples: list[int] = []
    app_started_at = time.time()
    try:
        thread.start()
        qtbot.waitUntil(lambda: len(stats) >= 5, timeout=60_000)
        if switch_interval_sec > 0:
            for warm_model_path in (switch_model_path, model_path):
                frame_before_switch = int(stats[-1]["frame_idx"])
                switch_started_at[0] = time.monotonic()
                thread.request_model_reload(str(warm_model_path))
                qtbot.waitUntil(
                    lambda expected=str(warm_model_path): (
                        switch_started_at[0] is None
                        and thread.active_model_path == expected
                    ),
                    timeout=60_000,
                )
                qtbot.waitUntil(
                    lambda baseline=frame_before_switch: int(stats[-1]["frame_idx"])
                    > baseline,
                    timeout=30_000,
                )
            switch_requests.clear()
            switch_successes.clear()
            switch_latencies_ms.clear()
        warm_rss_mb = process.memory_info().rss / (1024**2)
        warm_vram_mb = _cuda_allocated_mb()
        warm_handle_count = _process_handle_count(process)
        warm_thread_count = process.num_threads()
        started = time.monotonic()
        next_sample_at = started
        next_switch_at = (
            started + switch_interval_sec
            if switch_interval_sec > 0
            else math.inf
        )
        while time.monotonic() - started < duration_sec:
            qtbot.wait(1000)
            rss_samples_mb.append(process.memory_info().rss / (1024**2))
            vram_samples_mb.append(_cuda_allocated_mb())
            handle_samples.append(_process_handle_count(process))
            thread_samples.append(process.num_threads())
            stream_status = next(
                (
                    row
                    for row in thread._rtsp_manager.get_status()
                    if row.get("source") == str(soak_video)
                ),
                None,
            )
            if stream_status is not None:
                actual_capture_fps = float(stream_status.get("actual_fps", 0.0) or 0.0)
                if actual_capture_fps > 0.0:
                    capture_fps_samples.append(actual_capture_fps)
                reconnect_samples.append(int(stream_status.get("reconnect_count", 0) or 0))
            assert thread.isRunning(), "video inference stopped before soak duration elapsed"
            now = time.monotonic()
            elapsed = now - started
            if (
                now >= next_switch_at
                and switch_started_at[0] is None
                and elapsed < duration_sec - 1.0
            ):
                requested_model = (
                    str(switch_model_path)
                    if thread.active_model_path == str(model_path)
                    else str(model_path)
                )
                switch_requests.append(requested_model)
                switch_started_at[0] = now
                thread.request_model_reload(requested_model)
                next_switch_at = now + switch_interval_sec
            if now >= next_sample_at:
                record_stability_sample(
                    project_root=tmp_path,
                    app_started_at=app_started_at,
                    fps=float(stats[-1].get("fps", 0.0) or 0.0),
                    sampled_at=datetime.now(),
                    config=config,
                )
                next_sample_at += sample_interval_sec
                while next_sample_at <= now:
                    next_sample_at += sample_interval_sec
        if switch_started_at[0] is not None:
            qtbot.waitUntil(lambda: switch_started_at[0] is None, timeout=60_000)
    finally:
        thread.stop()
        thread.wait(30_000)
        HardwareWatchdog.shutdown_instance()

    assert not errors
    assert not switch_failures
    assert switch_successes == switch_requests
    assert not thread.isRunning()
    assert len(stats) >= max(10, int(duration_sec))
    assert all(
        current["frame_idx"] > previous["frame_idx"]
        for previous, current in pairwise(stats)
    )
    peak_rss_growth_mb = max(rss_samples_mb, default=warm_rss_mb) - warm_rss_mb
    peak_vram_growth_mb = max(vram_samples_mb, default=warm_vram_mb) - warm_vram_mb
    rss_tail_growth_mb = _tail_growth_mb(rss_samples_mb)
    vram_tail_growth_mb = _tail_growth_mb(vram_samples_mb)
    peak_handle_growth = max(handle_samples, default=warm_handle_count) - warm_handle_count
    peak_thread_growth = max(thread_samples, default=warm_thread_count) - warm_thread_count
    assert peak_rss_growth_mb <= max_rss_growth_mb
    assert peak_vram_growth_mb <= max_vram_growth_mb
    assert rss_tail_growth_mb <= max_rss_tail_growth_mb
    assert vram_tail_growth_mb <= max_vram_tail_growth_mb
    assert peak_handle_growth <= max_handle_growth
    assert peak_thread_growth <= max_thread_growth
    assert max(reconnect_samples, default=0) == 0
    assert capture_fps_samples
    median_capture_fps = statistics.median(capture_fps_samples)
    expected_capture_fps = 30.0
    assert median_capture_fps == pytest.approx(
        expected_capture_fps,
        rel=capture_fps_tolerance,
    )

    pressure = InferenceGateway.instance(config).get_memory_pressure_status()
    assert pressure["alert_active"] is False
    assert pressure["degraded"] is False
    stability_samples = list_stability_samples(project_root=tmp_path)
    expected_stability_samples = max(
        1,
        math.floor(duration_sec / sample_interval_sec) - 1,
    )
    assert len(stability_samples) >= expected_stability_samples
    assert all(sample.gpu_provider != "unavailable" for sample in stability_samples)
    stability_report = generate_stability_period_report(
        project_root=tmp_path,
        period="daily",
        now=datetime.now(),
        config=config,
    )
    assert stability_report.sample_count == len(stability_samples)
    assert stability_report.gpu_providers

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    after_release_vram_mb = _cuda_allocated_mb()
    assert after_release_vram_mb <= baseline_vram_mb + 32.0

    frame_intervals_ms = [
        (float(current["timestamp"]) - float(previous["timestamp"])) * 1000.0
        for previous, current in pairwise(stats)
    ]

    print(
        json.dumps(
            {
                "duration_sec": duration_sec,
                "stats_frames": len(stats),
                "peak_rss_growth_mb": round(peak_rss_growth_mb, 2),
                "peak_vram_growth_mb": round(peak_vram_growth_mb, 2),
                "rss_tail_growth_mb": round(rss_tail_growth_mb, 2),
                "vram_tail_growth_mb": round(vram_tail_growth_mb, 2),
                "peak_handle_growth": peak_handle_growth,
                "peak_thread_growth": peak_thread_growth,
                "median_capture_fps": round(median_capture_fps, 2),
                "max_reconnect_count": max(reconnect_samples, default=0),
                "after_release_vram_mb": round(after_release_vram_mb, 2),
                "model_switches": len(switch_successes),
                "avg_switch_latency_ms": round(
                    statistics.mean(switch_latencies_ms), 2
                )
                if switch_latencies_ms
                else 0.0,
                "max_switch_latency_ms": round(max(switch_latencies_ms), 2)
                if switch_latencies_ms
                else 0.0,
                "max_frame_interval_ms": round(max(frame_intervals_ms), 2)
                if frame_intervals_ms
                else 0.0,
                "pressure": pressure,
                "stability_samples": len(stability_samples),
                "stability_report": {
                    "avg_gpu_memory_pct": stability_report.avg_gpu_memory_pct,
                    "max_gpu_temperature_c": stability_report.max_gpu_temperature_c,
                    "gpu_providers": stability_report.gpu_providers,
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    clear_cached_yolo_model()
