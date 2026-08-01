from __future__ import annotations

from copy import deepcopy

import pytest

from yolov8.simulation.real_backend_failover_config import (
    RealBackendFailoverDrillSettings,
)
from yolov8.simulation.multistream_rtsp_failover_config import (
    MultiStreamRTSPFailoverSettings,
    build_multistream_rtsp_config_overlay,
)
from yolov8.simulation.rtsp_backend_failover_config import (
    RTSPBackendFailoverSettings,
    build_rtsp_drill_config_overlay,
)


def _config(tmp_path) -> dict:
    image = tmp_path / "sample.jpg"
    video = tmp_path / "sample.mp4"
    image.write_bytes(b"image")
    video.write_bytes(b"video")
    return {
        "inference": {
            "backend_policy": {
                "real_drill": {
                    "image": str(image),
                    "emergency_backend": "openvino",
                    "recovery_initial_delay_sec": 0.01,
                    "recovery_retry_interval_sec": 0.01,
                    "recovery_max_retry_interval_sec": 0.1,
                    "recovery_backoff_multiplier": 1.0,
                    "recovery_timeout_sec": 2.0,
                    "poll_interval_sec": 0.001,
                    "video_soak": {
                        "source": str(video),
                        "rounds": 1,
                        "baseline_frames": 2,
                        "frames_per_phase": 2,
                        "startup_timeout_sec": 2.0,
                        "phase_timeout_sec": 2.0,
                        "stop_timeout_sec": 2.0,
                        "poll_interval_sec": 0.001,
                        "maximum_frame_gap_ms": 5000.0,
                        "maximum_source_frame_gap": 20,
                        "maximum_transition_latency_ms": 2000.0,
                        "maximum_rss_growth_mb": 64.0,
                        "maximum_gpu_memory_growth_mb": 64.0,
                        "maximum_handle_growth": 16,
                        "maximum_thread_growth": 8,
                        "maximum_steady_state_rss_growth_mb": 32.0,
                        "maximum_steady_state_gpu_memory_growth_mb": 32.0,
                        "maximum_steady_state_handle_growth": 8,
                        "maximum_steady_state_thread_growth": 4,
                        "gpu_device_index": 0,
                        "require_gpu_telemetry": False,
                        "gpu_telemetry_providers": ["torch"],
                        "loop_source": True,
                        "runtime_integrations_enabled": False,
                    },
                    "rtsp_soak": {
                        "source_image": str(image),
                        "work_root": str(tmp_path / "fixture-root"),
                        "mediamtx_bin": "",
                        "ffmpeg_bin": "",
                        "bind_host": "127.0.0.1",
                        "port": 0,
                        "path_prefix": "unit_rtsp",
                        "rounds": 1,
                        "fixture_width": 64,
                        "fixture_height": 48,
                        "fixture_fps": 20.0,
                        "fixture_frame_count": 20,
                        "keyframe_interval": 2,
                        "server_ready_timeout_sec": 1.0,
                        "publisher_ready_sec": 0.0,
                        "publisher_ready_timeout_sec": 1.0,
                        "publisher_probe_timeout_sec": 0.1,
                        "publisher_probe_interval_sec": 0.01,
                        "process_stop_timeout_sec": 1.0,
                        "outage_duration_sec": 0.05,
                        "maximum_disconnect_detection_ms": 100.0,
                        "maximum_reconnect_latency_ms": 1000.0,
                        "rtsp_open_timeout_ms": 100,
                        "rtsp_read_timeout_ms": 100,
                        "rtsp_buffer_size": 2,
                        "rtsp_backoff_base_sec": 0.01,
                        "rtsp_backoff_max_sec": 0.1,
                        "rtsp_reconnect_exp_base": 2.0,
                        "rtsp_reconnect_jitter_ratio": 0.0,
                        "rtsp_reconnect_check_interval_sec": 0.01,
                        "rtsp_disconnect_timeout_sec": 0.02,
                        "rtsp_process_stop_timeout_sec": 0.1,
                        "rtsp_startup_timeout_sec": 1.0,
                        "rtsp_reconnect_startup_timeout_sec": 1.0,
                        "rtsp_reconnect_probe_timeout_sec": 0.05,
                        "rtsp_reconnect_probe_retry_sec": 0.01,
                    },
                    "multistream_rtsp_soak": {
                        "stream_count": 4,
                        "target_stream_index": 0,
                        "outage_cycles": 3,
                        "baseline_results_per_stream": 2,
                        "degraded_results_per_stream": 2,
                        "post_reconnect_results_per_stream": 2,
                        "recovered_results_per_stream": 2,
                        "minimum_unaffected_results_during_outage": 2,
                        "stability_window_sec": 0.01,
                        "stability_timeout_sec": 1.0,
                        "maximum_stable_frame_age_sec": 0.1,
                        "phase_timeout_sec": 2.0,
                        "poll_interval_sec": 0.001,
                        "maximum_unaffected_result_gap_ms": 1000.0,
                        "maximum_batch_latency_ms": 2000.0,
                    },
                }
            }
        }
    }


def test_rtsp_combined_settings_and_overlay_are_config_driven(tmp_path) -> None:
    config = _config(tmp_path)
    settings = RTSPBackendFailoverSettings.from_config(config)
    drill = RealBackendFailoverDrillSettings.from_config(config)
    overlay = build_rtsp_drill_config_overlay(config, drill, settings)

    assert settings.bind_host == "127.0.0.1"
    assert settings.port == 0
    assert settings.video.runtime_integrations_enabled is False
    assert overlay.get("inference.rtsp_disconnect_timeout_sec") == 0.02
    assert overlay.get("inference.rtsp_reconnect_probe_enabled") is True
    assert overlay.get("inference.backend_policy.observability.notifications_enabled") is False


def test_rtsp_combined_settings_reject_non_loopback_listener(tmp_path) -> None:
    config = _config(tmp_path)
    config["inference"]["backend_policy"]["real_drill"]["rtsp_soak"][
        "bind_host"
    ] = "0.0.0.0"

    with pytest.raises(ValueError, match="loopback"):
        RTSPBackendFailoverSettings.from_config(config)


def test_rtsp_combined_settings_require_outage_beyond_disconnect_timeout(
    tmp_path,
) -> None:
    config = deepcopy(_config(tmp_path))
    rtsp = config["inference"]["backend_policy"]["real_drill"]["rtsp_soak"]
    rtsp["outage_duration_sec"] = rtsp["rtsp_disconnect_timeout_sec"]

    with pytest.raises(ValueError, match="must exceed"):
        RTSPBackendFailoverSettings.from_config(config)


def test_multistream_settings_force_async_isolation_overlay(tmp_path) -> None:
    config = _config(tmp_path)
    settings = MultiStreamRTSPFailoverSettings.from_config(config)
    drill = RealBackendFailoverDrillSettings.from_config(config)
    overlay = build_multistream_rtsp_config_overlay(config, drill, settings)

    assert settings.stream_count == 4
    assert settings.target_stream_index == 0
    assert settings.outage_cycles == 3
    assert overlay.get("multi_camera.max_sources") == 4
    assert overlay.get("multi_camera.sync_mode") is False
    assert overlay.get("multi_camera.frame_skip") == 0
    assert overlay.get("multi_camera.fps_target") == 20.0


def test_multistream_settings_reject_target_outside_stream_count(tmp_path) -> None:
    config = _config(tmp_path)
    block = config["inference"]["backend_policy"]["real_drill"][
        "multistream_rtsp_soak"
    ]
    block["target_stream_index"] = block["stream_count"]

    with pytest.raises(ValueError, match="less than stream_count"):
        MultiStreamRTSPFailoverSettings.from_config(config)
