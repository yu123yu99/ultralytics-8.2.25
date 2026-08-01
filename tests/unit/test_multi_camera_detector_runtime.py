from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import yolov8.core.inference.inference_engine as inference_engine_module
import yolov8.core.multi_camera_detector as detector_module
from yolov8.core.multi_camera_config import MultiCameraSettings
from yolov8.core.multi_camera_detector import (
    MultiCameraDetector,
    create_multi_camera_detector,
)


BASE_MULTI_CAMERA_CONFIG = {
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "frame_skip": 0,
    "sync_mode": True,
    "max_sources": 4,
    "fps_target": 30.0,
    "capture_open_retry_attempts": 1,
    "capture_open_retry_initial_delay_sec": 0.0,
    "capture_open_retry_max_delay_sec": 0.0,
    "capture_reconnect_interval_sec": 0.0,
    "capture_success_sleep_sec": 0.0,
    "thread_stop_timeout_ms": 10,
    "idle_wait_sec": 0.0,
    "preview_wait_ms": 1,
    "output_timestamp_format": "%Y%m%d_%H%M%S_%f",
    "output_image_extension": ".jpg",
}


def settings(**changes: Any) -> MultiCameraSettings:
    configured = MultiCameraSettings.from_config(
        {"multi_camera": BASE_MULTI_CAMERA_CONFIG}
    )
    return replace(configured, **changes)


class FakeResult:
    def __init__(self, detections: int = 0, plotted: np.ndarray | None = None) -> None:
        self.boxes = [object()] * detections
        self._plotted = (
            plotted if plotted is not None else np.zeros((4, 4, 3), dtype=np.uint8)
        )

    def plot(self) -> np.ndarray:
        return np.array(self._plotted, copy=True)


_DEFAULT_OUTPUT = object()


class FakeEngine:
    model = object()

    def __init__(self, output: Any = _DEFAULT_OUTPUT) -> None:
        self.output = output
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def predict_raw(self, source: Any, **kwargs: Any) -> Any:
        self.calls.append((source, kwargs))
        if isinstance(self.output, Exception):
            raise self.output
        if callable(self.output):
            return self.output(source, **kwargs)
        if self.output is not _DEFAULT_OUTPUT:
            return self.output
        count = len(source) if isinstance(source, list) else 1
        return [FakeResult() for _ in range(count)]


def make_detector(
    *,
    sources: list[str] | None = None,
    engine: Any = None,
    configured: MultiCameraSettings | None = None,
    **kwargs: Any,
) -> MultiCameraDetector:
    return MultiCameraDetector(
        model_path="model.pt",
        camera_sources=["0"] if sources is None else sources,
        inference_engine=engine or FakeEngine(),
        settings=configured or settings(),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("sources", "kwargs", "error"),
    [
        ([], {}, ValueError),
        ([""], {}, ValueError),
        (["0", "0"], {}, ValueError),
        (["bad\nsource"], {}, ValueError),
        (["0"], {"conf_threshold": "0.5"}, TypeError),
        (["0"], {"conf_threshold": -0.1}, ValueError),
        (["0"], {"iou_threshold": float("nan")}, ValueError),
        (["0"], {"frame_skip": True}, TypeError),
        (["0"], {"frame_skip": -1}, ValueError),
        (["0"], {"sync_mode": 1}, TypeError),
    ],
)
def test_detector_validates_sources_and_runtime_options(
    sources: list[str],
    kwargs: dict[str, Any],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        make_detector(sources=sources, **kwargs)


def test_detector_rejects_non_sequence_and_source_limit() -> None:
    with pytest.raises(ValueError, match="model_path"):
        MultiCameraDetector(
            " ",
            ["0"],
            inference_engine=FakeEngine(),
            settings=settings(),
        )
    with pytest.raises(TypeError, match="sequence"):
        MultiCameraDetector(
            "model.pt",
            "0",
            inference_engine=FakeEngine(),
            settings=settings(),
        )
    with pytest.raises(ValueError, match="configured limit"):
        make_detector(
            sources=["0", "1"],
            configured=settings(max_sources=1),
        )


def test_detector_accepts_explicit_settings_with_engine_config() -> None:
    config = {"engine": {"device": "cpu"}}
    detector = make_detector(config_manager=config)

    assert detector.config is config
    assert detector.settings.max_sources == 4


def test_injected_engine_loads_model_when_needed_and_validates_protocol() -> None:
    class LazyEngine:
        model = None

        def __init__(self) -> None:
            self.loaded: list[str | None] = []

        def load_model(self, path: str | None) -> None:
            self.loaded.append(path)
            self.model = object()

        def predict_raw(self, source: Any, **_kwargs: Any) -> list[Any]:
            return [FakeResult() for _ in source]

    engine = LazyEngine()
    detector = make_detector(engine=engine)
    assert engine.loaded == ["model.pt"]
    assert detector.model is engine.model

    default_engine = LazyEngine()
    default_detector = MultiCameraDetector(
        None,
        ["0"],
        inference_engine=default_engine,
        settings=settings(),
    )
    assert default_engine.loaded == [None]
    assert default_detector.model is default_engine.model

    with pytest.raises(TypeError, match=r"predict_raw\(\)"):
        make_detector(engine=object())

    class MissingLoader:
        model = None

        def predict_raw(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

    with pytest.raises(TypeError, match=r"load_model\(\)"):
        make_detector(engine=MissingLoader())


def test_backend_policy_reload_updates_shared_runtime_status() -> None:
    class ReloadableEngine(FakeEngine):
        active_backend = "pytorch"
        active_backend_device = "cuda:0"
        active_model_path = "production.pt"

        def __init__(self) -> None:
            super().__init__()
            self.load_count = 0

        def load_model(self) -> None:
            self.load_count += 1
            self.model = object()
            self.active_backend = "openvino"
            self.active_backend_device = "cpu"
            self.active_model_path = "emergency.xml"

    engine = ReloadableEngine()
    detector = make_detector(engine=engine)

    status = detector.reload_backend_policy()

    assert engine.load_count == 1
    assert detector.model is engine.model
    assert detector.model_path == "emergency.xml"
    assert status["backend"] == "openvino"
    assert status["device"] == "cpu"


def test_backend_policy_reload_rejects_closed_or_unsupported_runtime() -> None:
    detector = make_detector()
    with pytest.raises(RuntimeError, match="does not support"):
        detector.reload_backend_policy()

    detector._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        detector.reload_backend_policy()


def test_default_engine_is_owned_loaded_and_released_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances: list[Any] = []

    class OwnedEngine:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.model = None
            self.loaded: list[str | None] = []
            self.release_count = 0
            instances.append(self)

        def load_model(self, path: str | None) -> None:
            self.loaded.append(path)
            self.model = object()

        def predict_raw(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def release(self) -> None:
            self.release_count += 1

    monkeypatch.setattr(inference_engine_module, "InferenceEngine", OwnedEngine)
    detector = MultiCameraDetector(
        None,
        ["0"],
        config_manager={"engine": "config"},
        settings=settings(),
    )

    assert instances[0].loaded == [None]
    assert detector.close()
    assert detector.close()
    assert instances[0].release_count == 1


def test_close_retries_cleanup_without_double_releasing_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OwnedEngine:
        def __init__(self, _config: Any) -> None:
            self.model = object()
            self.release_count = 0

        def predict_raw(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def release(self) -> None:
            self.release_count += 1

    monkeypatch.setattr(inference_engine_module, "InferenceEngine", OwnedEngine)
    detector = MultiCameraDetector(
        "model.pt",
        ["0"],
        config_manager={},
        settings=settings(),
    )
    outcomes = iter([False, True])
    detector.camera_streams[0].stop = lambda: next(outcomes)

    assert not detector.close()
    assert detector.engine.release_count == 1
    assert detector.close()
    assert detector.engine.release_count == 1


def test_engine_failure_releases_partial_runtime_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partial: list[Any] = []

    class InvalidEngine:
        def __init__(self, _config: Any) -> None:
            self.model = object()
            self.released = False
            partial.append(self)

        def release(self) -> None:
            self.released = True

    monkeypatch.setattr(inference_engine_module, "InferenceEngine", InvalidEngine)

    with pytest.raises(
        RuntimeError,
        match="inference engine initialization failed",
    ):
        MultiCameraDetector(
            None,
            ["0"],
            config_manager={},
            settings=settings(),
        )

    assert partial[0].released


@pytest.mark.parametrize("failure_mode", ["constructor", "no-release", "bad-release"])
def test_engine_failure_variants_fail_closed(
    failure_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ConstructorFailure:
        def __init__(self, _config: Any) -> None:
            raise RuntimeError("constructor failed")

    class MissingRelease:
        def __init__(self, _config: Any) -> None:
            self.model = object()

    class BrokenRelease(MissingRelease):
        def release(self) -> None:
            raise RuntimeError("release failed")

    candidates = {
        "constructor": ConstructorFailure,
        "no-release": MissingRelease,
        "bad-release": BrokenRelease,
    }

    monkeypatch.setattr(
        inference_engine_module,
        "InferenceEngine",
        candidates[failure_mode],
    )

    with pytest.raises(
        RuntimeError,
        match="inference engine initialization failed",
    ):
        MultiCameraDetector(
            None,
            ["0"],
            config_manager={},
            settings=settings(),
        )


def test_close_retries_runtime_release_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FlakyEngine:
        def __init__(self, _config: Any) -> None:
            self.model = object()
            self.release_count = 0

        def predict_raw(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def release(self) -> None:
            self.release_count += 1
            if self.release_count == 1:
                raise RuntimeError("release failed")

    monkeypatch.setattr(inference_engine_module, "InferenceEngine", FlakyEngine)
    detector = MultiCameraDetector(
        "model.pt",
        ["0"],
        config_manager={},
        settings=settings(),
    )

    assert not detector.close()
    assert detector.close()
    assert detector.engine.release_count == 2


def test_callback_contract_start_idempotence_and_closed_state() -> None:
    class Manager:
        def __init__(self) -> None:
            self.added = 0
            self.removed = 0

        def add_stream(self, **_kwargs: Any) -> None:
            self.added += 1

        def start_stream(self, _channel_id: str) -> bool:
            return True

        def remove_stream(self, _channel_id: str) -> bool:
            self.removed += 1
            return True

    manager = Manager()
    detector = make_detector(rtsp_manager=manager)

    with pytest.raises(TypeError, match="callback"):
        detector.set_detection_callback(object())

    def callback(_results: dict[int, Any]) -> None:
        return None

    detector.set_detection_callback(callback)
    assert detector.detection_callback is callback
    detector.set_detection_callback(None)

    assert detector.start()
    assert detector.start()
    assert manager.added == 1
    assert detector.close()
    assert manager.removed == 1
    with pytest.raises(RuntimeError, match="closed"):
        detector.start()
    with pytest.raises(RuntimeError, match="closed"):
        detector.detect_all()


def test_start_rolls_back_streams_and_stop_isolates_failures() -> None:
    detector = make_detector(sources=["0", "1"])
    events: list[str] = []

    detector.camera_streams[0].start = lambda: events.append("start-0") or True

    def fail_start() -> bool:
        events.append("start-1")
        raise RuntimeError("start failed")

    detector.camera_streams[1].start = fail_start
    detector.camera_streams[0].stop = lambda: events.append("stop-0") or True

    with pytest.raises(RuntimeError, match="start failed"):
        detector.start()
    assert events == ["start-0", "start-1", "stop-0"]
    assert not detector.is_running

    detector.camera_streams[0].stop = lambda: False

    def fail_stop() -> bool:
        raise RuntimeError("stop failed")

    detector.camera_streams[1].stop = fail_stop
    assert not detector.stop()
    assert detector.stats["error_count"] == 1


def test_start_rollback_isolates_stop_failure() -> None:
    detector = make_detector(sources=["0", "1"])
    detector.camera_streams[0].start = lambda: True
    detector.camera_streams[0].stop = lambda: (_ for _ in ()).throw(
        RuntimeError("rollback failed")
    )
    detector.camera_streams[1].start = lambda: (_ for _ in ()).throw(
        RuntimeError("start failed")
    )

    with pytest.raises(RuntimeError, match="start failed"):
        detector.start()
    assert not detector.is_running


def test_detector_stop_cancels_concurrent_start() -> None:
    detector = make_detector()
    entered_start = threading.Event()
    continue_start = threading.Event()
    failures: list[Exception] = []
    stop_calls = 0

    def start_stream() -> bool:
        entered_start.set()
        assert continue_start.wait(timeout=2.0)
        return True

    def stop_stream() -> bool:
        nonlocal stop_calls
        stop_calls += 1
        return True

    detector.camera_streams[0].start = start_stream
    detector.camera_streams[0].stop = stop_stream

    def start_detector() -> None:
        try:
            detector.start()
        except Exception as exc:
            failures.append(exc)

    worker = threading.Thread(target=start_detector)
    worker.start()
    assert entered_start.wait(timeout=2.0)
    with pytest.raises(RuntimeError, match="already in progress"):
        detector.start()
    assert detector.stop()
    continue_start.set()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert len(failures) == 1
    assert "cancelled" in str(failures[0])
    assert not detector.is_running
    assert not detector._starting
    assert stop_calls == 2


@pytest.mark.parametrize(
    ("event_checks", "expected_start_calls"),
    [
        ([True], 0),
        ([False, False, True], 1),
    ],
)
def test_detector_cancellation_checks_before_start_and_final_commit(
    event_checks: list[bool],
    expected_start_calls: int,
) -> None:
    class SequencedEvent:
        def __init__(self, checks: list[bool]) -> None:
            self.checks = iter(checks)

        def clear(self) -> None:
            return None

        def is_set(self) -> bool:
            return next(self.checks)

    detector = make_detector()
    start_calls = 0
    stop_calls = 0

    def start_stream() -> bool:
        nonlocal start_calls
        start_calls += 1
        return True

    def stop_stream() -> bool:
        nonlocal stop_calls
        stop_calls += 1
        return True

    detector.camera_streams[0].start = start_stream
    detector.camera_streams[0].stop = stop_stream
    detector._stop_event = SequencedEvent(event_checks)

    with pytest.raises(RuntimeError, match="cancelled"):
        detector.start()

    assert start_calls == expected_start_calls
    assert stop_calls == expected_start_calls
    assert not detector.is_running
    assert not detector._starting


def test_runtime_duration_freezes_after_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = make_detector()
    detector.camera_streams[0].start = lambda: True
    detector.camera_streams[0].stop = lambda: True
    now = [10.0]
    monkeypatch.setattr(detector_module.time, "monotonic", lambda: now[0])

    detector.start()
    now[0] = 15.5
    detector.stop()
    now[0] = 100.0

    assert detector.get_statistics()["elapsed_time"] == pytest.approx(5.5)
    detector.stop()
    assert detector.get_statistics()["elapsed_time"] == pytest.approx(5.5)


def frame_reader(
    stream: Any,
    values: Iterator[tuple[bool, np.ndarray | None, int]],
) -> Any:
    def read() -> tuple[bool, np.ndarray | None]:
        success, frame, frame_count = next(values)
        stream.frame_count = frame_count
        return success, frame

    return read


def activate(detector: MultiCameraDetector) -> None:
    for stream in detector.camera_streams:
        stream.is_running = True


def test_sync_mode_preserves_early_frames_until_every_camera_is_ready() -> None:
    engine = FakeEngine()
    detector = make_detector(sources=["0", "1"], engine=engine)
    activate(detector)
    first = np.zeros((2, 2, 3), dtype=np.uint8)
    second = np.ones((2, 2, 3), dtype=np.uint8)
    detector.camera_streams[0].read_frame = frame_reader(
        detector.camera_streams[0],
        iter([(True, first, 1), (False, None, 1)]),
    )
    detector.camera_streams[1].read_frame = frame_reader(
        detector.camera_streams[1],
        iter([(False, None, 0), (True, second, 1)]),
    )

    assert detector.detect_all() == {}
    results = detector.detect_all()

    assert set(results) == {0, 1}
    assert len(engine.calls) == 1
    assert len(engine.calls[0][0]) == 2
    assert detector._pending_frames == {}


def test_async_mode_frame_skip_and_stale_pending_cleanup() -> None:
    detector = make_detector(
        configured=settings(sync_mode=False, frame_skip=1),
    )
    activate(detector)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    detector.camera_streams[0].read_frame = frame_reader(
        detector.camera_streams[0],
        iter([(True, frame, 1), (True, frame, 2)]),
    )

    assert detector.detect_all() == {}
    assert set(detector.detect_all()) == {0}

    detector._pending_frames[99] = (detector.camera_streams[0], frame, 1)
    detector._collect_frames = MultiCameraDetector._collect_frames.__get__(
        detector,
        MultiCameraDetector,
    )
    detector.camera_streams[0].is_running = False
    assert detector._collect_frames() == []
    assert detector._pending_frames == {}


def test_stream_read_failure_is_isolated_from_other_cameras() -> None:
    detector = make_detector(
        sources=["0", "1"],
        configured=settings(sync_mode=False),
    )
    activate(detector)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    def failed_read() -> tuple[bool, None]:
        raise RuntimeError("read failed")

    detector.camera_streams[0].read_frame = failed_read
    detector.camera_streams[1].frame_count = 3
    detector.camera_streams[1].read_frame = lambda: (True, frame)

    results = detector.detect_all()

    assert set(results) == {1}
    assert results[1]["stream_session_id"] == ""
    assert detector.stats["error_count"] == 1


def test_detect_all_exposes_rtsp_stream_session_id() -> None:
    detector = make_detector(configured=settings(sync_mode=False))
    activate(detector)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    detector.camera_streams[0].frame_count = 7
    detector.camera_streams[0].stream_session_id = "session-7"
    detector.camera_streams[0].read_frame = lambda: (True, frame)

    result = detector.detect_all()[0]

    assert result["frame_count"] == 7
    assert result["stream_session_id"] == "session-7"


@pytest.mark.parametrize(
    "output",
    [None, "bad", 42, [], [FakeResult(), FakeResult()]],
)
def test_batch_result_contract_failures_are_counted(output: Any) -> None:
    engine = FakeEngine(output)
    detector = make_detector(
        engine=engine,
        configured=settings(sync_mode=False),
    )
    activate(detector)
    detector.camera_streams[0].frame_count = 1
    detector.camera_streams[0].read_frame = lambda: (
        True,
        np.zeros((2, 2, 3), dtype=np.uint8),
    )

    assert detector.detect_all() == {}
    assert detector.stats["error_count"] == 1


def test_direct_model_batch_path_and_generator_results() -> None:
    detector = make_detector(configured=settings(sync_mode=False))

    class Model:
        def predict(self, source: Any, **kwargs: Any) -> Any:
            assert kwargs["verbose"] is False
            return (FakeResult(index) for index, _frame in enumerate(source))

    detector.engine = None
    detector.model = Model()
    frames = [
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.ones((2, 2, 3), dtype=np.uint8),
    ]

    results = detector._predict_batch(frames)
    assert len(results) == 2
    detector.model = object()
    with pytest.raises(TypeError, match=r"provide predict\(\)"):
        detector._predict_batch(frames)


def test_detect_all_isolates_null_malformed_results_and_callback_failures() -> None:
    class BadBoxes:
        def __len__(self) -> int:
            raise RuntimeError("bad boxes")

    malformed = FakeResult()
    malformed.boxes = BadBoxes()
    engine = FakeEngine([None, malformed, FakeResult(2)])
    detector = make_detector(
        sources=["0", "1", "2"],
        engine=engine,
        configured=settings(sync_mode=False),
    )
    activate(detector)
    for index, stream in enumerate(detector.camera_streams):
        stream.frame_count = index + 1
        stream.read_frame = lambda: (
            True,
            np.zeros((2, 2, 3), dtype=np.uint8),
        )

    def broken_callback(_results: dict[int, Any]) -> None:
        raise RuntimeError("callback failed")

    detector.set_detection_callback(broken_callback)
    results = detector.detect_all()

    assert set(results) == {2}
    assert results[2]["num_detections"] == 2
    assert detector.stats["total_frames"] == 1
    assert detector.stats["total_detections"] == 2
    assert detector.stats["error_count"] == 3
    assert detector.stats["fps_history"]


def test_successful_callback_and_zero_elapsed_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector(configured=settings(sync_mode=False))
    activate(detector)
    detector.camera_streams[0].frame_count = 1
    detector.camera_streams[0].read_frame = lambda: (
        True,
        np.zeros((2, 2, 3), dtype=np.uint8),
    )
    received: list[dict[int, Any]] = []
    detector.set_detection_callback(received.append)
    monkeypatch.setattr(detector_module.time, "perf_counter", lambda: 5.0)

    results = detector.detect_all()

    assert received == [results]
    assert not detector.stats["fps_history"]


def test_statistics_and_formatted_stats_cover_running_and_empty_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector()
    monkeypatch.setattr(detector_module.time, "monotonic", lambda: 12.0)
    detector.stats["start_time"] = 10.0
    detector.stats["total_frames"] = 4
    detector.is_running = True
    detector.camera_streams[0].is_running = True

    statistics = detector.get_statistics()
    formatted = detector.get_stats()

    assert statistics["average_fps"] == pytest.approx(2.0)
    assert statistics["average_recent_fps"] == 0.0
    assert formatted["avg_fps_formatted"] == "0.00 FPS"
    assert formatted["active_cameras"] == 1

    detector.stats["fps_history"].extend([2.0, 4.0])
    formatted = detector.get_stats()
    assert formatted["avg_fps"] == pytest.approx(3.0)
    assert formatted["current_fps"] == pytest.approx(4.0)


def configure_continuous_runtime(
    detector: MultiCameraDetector,
    monkeypatch: pytest.MonkeyPatch,
    batches: list[dict[int, Any]],
) -> list[str]:
    saved: list[str] = []

    def start() -> bool:
        detector.is_running = True
        detector._stop_event.clear()
        return True

    def stop() -> bool:
        detector.is_running = False
        detector._stop_event.set()
        return True

    def detect() -> dict[int, Any]:
        batch = batches.pop(0)
        if not batches:
            detector.is_running = False
        return batch

    monkeypatch.setattr(detector, "start", start)
    monkeypatch.setattr(detector, "stop", stop)
    monkeypatch.setattr(detector, "detect_all", detect)
    monkeypatch.setattr(
        detector_module.cv2,
        "imwrite",
        lambda path, _frame: saved.append(path) or True,
    )
    return saved


def test_headless_continuous_mode_saves_without_using_gui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector()
    frame = np.zeros((3, 3, 3), dtype=np.uint8)
    result = FakeResult(1, frame)
    data = {
        "result": result,
        "frame_count": 8,
    }
    saved = configure_continuous_runtime(
        detector,
        monkeypatch,
        [{0: data}],
    )
    monkeypatch.setattr(
        detector_module.cv2,
        "waitKey",
        lambda _delay: pytest.fail("headless mode must not call waitKey"),
    )

    detector.run_continuous(
        show_result=False,
        save_result=True,
        output_dir=str(tmp_path),
    )

    assert len(saved) == 1
    assert Path(saved[0]).parent == tmp_path
    assert Path(saved[0]).name.startswith("camera_0_8_")
    assert Path(saved[0]).suffix == ".jpg"


def test_headless_continuous_mode_without_output_skips_plotting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector()
    configure_continuous_runtime(
        detector,
        monkeypatch,
        [{0: {"result": object(), "frame_count": 1}}],
    )

    detector.run_continuous(show_result=False, save_result=False)


def test_preview_mode_quits_and_tolerates_window_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector()
    shown: list[str] = []
    result = FakeResult()
    configure_continuous_runtime(
        detector,
        monkeypatch,
        [{0: {"result": result, "frame_count": 1}}],
    )
    monkeypatch.setattr(
        detector_module.cv2,
        "imshow",
        lambda title, _frame: shown.append(title),
    )
    monkeypatch.setattr(detector_module.cv2, "waitKey", lambda _delay: ord("q"))
    monkeypatch.setattr(
        detector_module.cv2,
        "destroyAllWindows",
        lambda: (_ for _ in ()).throw(RuntimeError("cleanup failed")),
    )

    detector.run_continuous(show_result=True)

    assert shown == ["Camera 0"]


def test_continuous_mode_validates_options_and_write_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector()
    with pytest.raises(TypeError, match="show_result"):
        detector.run_continuous(show_result=1)
    with pytest.raises(TypeError, match="save_result"):
        detector.run_continuous(save_result=1)
    with pytest.raises(ValueError, match="output_dir"):
        detector.run_continuous(show_result=False, save_result=True)

    result = FakeResult()
    configure_continuous_runtime(
        detector,
        monkeypatch,
        [{0: {"result": result, "frame_count": 1}}],
    )
    monkeypatch.setattr(detector_module.cv2, "imwrite", lambda *_args: False)
    with pytest.raises(OSError, match="failed to save"):
        detector.run_continuous(
            show_result=False,
            save_result=True,
            output_dir=str(tmp_path),
        )


def test_continuous_mode_requires_plot_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = make_detector()
    configure_continuous_runtime(
        detector,
        monkeypatch,
        [{0: {"result": object(), "frame_count": 1}}],
    )

    with pytest.raises(TypeError, match=r"provide plot\(\)"):
        detector.run_continuous(show_result=True)


def test_factory_and_context_manager_manage_stream_lifecycle() -> None:
    class Manager:
        def __init__(self) -> None:
            self.removed = 0

        def add_stream(self, **_kwargs: Any) -> None:
            return None

        def start_stream(self, _channel_id: str) -> bool:
            return True

        def remove_stream(self, _channel_id: str) -> bool:
            self.removed += 1
            return True

    manager = Manager()
    detector = create_multi_camera_detector(
        "model.pt",
        ["rtsp://camera"],
        rtsp_manager=manager,
        inference_engine=FakeEngine(),
        settings=settings(),
    )

    with detector as entered:
        assert entered is detector
        assert detector.is_running

    assert not detector.is_running
    assert manager.removed == 1
