from __future__ import annotations

import threading
from pathlib import Path
from types import MethodType, SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from yolov8.core import video_detector as detector_module
from yolov8.core.detector_state import DetectorStateManager
from yolov8.core.video_detector_stream import VideoStreamHandler


class _Config:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class _Result:
    def __init__(self, frame: np.ndarray, detection_count: int = 0) -> None:
        self._frame = frame
        self.boxes = [object()] * detection_count

    def plot(self) -> np.ndarray:
        return self._frame.copy()


def _bare_detector(*, img_size: int = 32):
    detector = object.__new__(detector_module.BaseVideoDetector)
    detector._config = _Config(
        {
            "video.codec": "mp4v",
            "video.fps": 10,
            "inference.source": "0",
            "video.hardware_acceleration": "none",
            "video.open_retry_attempts": 1,
            "video.open_retry_initial_delay_seconds": 0.0,
            "video.max_reconnect_attempts": 1,
        }
    )
    detector.conf_threshold = 0.25
    detector.iou_threshold = 0.45
    detector.img_size = img_size
    detector.device = "cpu"
    detector.dynamic_resolution = False
    detector._inference_lock = threading.Lock()
    detector._stream_monitor = SimpleNamespace(update=lambda _received: False)
    detector.state = DetectorStateManager()
    return detector


def _write_video(path: Path, *, frame_count: int = 3) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    assert writer.isOpened()
    try:
        for index in range(frame_count):
            frame = np.full((48, 64, 3), index * 30, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_legacy_video_submodules_are_importable() -> None:
    from yolov8.core.video_detector_api import run_video_detection
    from yolov8.core.video_detector_cli import main
    from yolov8.core.video_detector_engine import InferenceEngine
    from yolov8.core.video_detector_stream import VideoStreamHandler

    assert callable(run_video_detection)
    assert callable(main)
    assert InferenceEngine.__name__ == "InferenceEngine"
    assert VideoStreamHandler.__name__ == "VideoStreamHandler"


def test_process_frame_preserves_source_shape_and_passes_imgsz() -> None:
    detector = _bare_detector(img_size=32)
    calls: list[tuple[tuple[int, ...], dict]] = []

    class Model:
        def __call__(self, frame, **kwargs):
            calls.append((frame.shape, kwargs))
            return [_Result(frame, detection_count=2)]

    detector.model = Model()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    annotated, results = detector.process_frame(frame)

    assert annotated.shape == frame.shape
    assert len(results[0].boxes) == 2
    assert calls == [
        (
            frame.shape,
            {
                "conf": 0.25,
                "iou": 0.45,
                "imgsz": 32,
                "device": "cpu",
                "verbose": False,
            },
        )
    ]


def test_process_frame_rejects_empty_model_result() -> None:
    detector = _bare_detector()
    detector.model = lambda _frame, **_kwargs: []

    with pytest.raises(RuntimeError, match="no result objects"):
        detector.process_frame(np.zeros((32, 32, 3), dtype=np.uint8))


def test_video_writer_open_failure_is_not_silenced(tmp_path, monkeypatch) -> None:
    released: list[bool] = []

    class ClosedWriter:
        @staticmethod
        def isOpened():
            return False

        @staticmethod
        def release():
            released.append(True)

    monkeypatch.setattr(cv2, "VideoWriter", lambda *_args, **_kwargs: ClosedWriter())
    stream = VideoStreamHandler(_bare_detector()._config, None)

    with pytest.raises(RuntimeError, match="failed to open"):
        stream.setup_writer(str(tmp_path / "closed.mp4"), 64, 48, 10)

    assert released == [True]


@pytest.mark.parametrize("config_key", ("inference.source", "video.default_source"))
def test_video_stream_uses_configured_file_source_without_treating_it_as_camera(
    tmp_path,
    monkeypatch,
    config_key,
) -> None:
    source = tmp_path / "configured.mp4"
    calls: list[tuple] = []

    class Capture:
        @staticmethod
        def isOpened():
            return True

        @staticmethod
        def release():
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: calls.append(args) or Capture())
    config = _Config(
        {
            config_key: str(source),
            "video.hardware_acceleration": "none",
            "video.open_retry_attempts": 1,
            "video.open_retry_initial_delay_seconds": 0.0,
        }
    )

    capture, video_name, is_camera = VideoStreamHandler(config, None).open_source("")

    assert isinstance(capture, Capture)
    assert calls == [(str(source), cv2.CAP_ANY)]
    assert video_name == "configured"
    assert is_camera is False


def test_detect_video_processes_and_writes_real_video_without_gui(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "input.mp4"
    output = tmp_path / "output.mp4"
    _write_video(source)
    detector = _bare_detector()
    inference_calls: list[int] = []

    def process_frame(self, frame):
        inference_calls.append(int(frame[0, 0, 0]))
        result = _Result(frame, detection_count=2)
        return result.plot(), [result]

    detector.process_frame = MethodType(process_frame, detector)
    monkeypatch.setattr(
        cv2,
        "waitKey",
        lambda _delay: pytest.fail("headless mode must not poll GUI keys"),
    )

    report = detector.detect_video(
        str(source),
        output_path=str(output),
        save_result=True,
        show_result=False,
        frame_skip=1,
    )

    assert report["completed"] is True
    assert report["frames_read"] == 3
    assert report["frames_inferred"] == 2
    assert report["detections"] == 4
    assert len(inference_calls) == 2
    assert output.is_file() and output.stat().st_size > 0
    capture = cv2.VideoCapture(str(output))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 64
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 48
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    finally:
        capture.release()


def test_detect_video_propagates_open_failure_and_releases_stream(monkeypatch) -> None:
    detector = _bare_detector()
    released: list[bool] = []

    class FailingStream:
        def __init__(self, _config, _path_helper) -> None:
            pass

        @staticmethod
        def open_source(_video_path):
            raise ConnectionError("source unavailable")

        def release(self):
            released.append(True)

    monkeypatch.setattr(detector_module, "VideoStreamHandler", FailingStream)

    with pytest.raises(ConnectionError, match="source unavailable"):
        detector.detect_video("missing.mp4", show_result=False)

    assert released == [True]
    assert detector.state.get_statistics()["failed_detections"] == 1


def test_detect_video_rejects_zero_frame_file_and_releases_stream(monkeypatch) -> None:
    detector = _bare_detector()
    released: list[bool] = []

    class EmptyCapture:
        @staticmethod
        def read():
            return False, None

    class EmptyStream:
        is_webcam = False

        def __init__(self, _config, _path_helper) -> None:
            pass

        @staticmethod
        def open_source(_video_path):
            return EmptyCapture(), "empty", False

        @staticmethod
        def get_video_info():
            return 10, 64, 48, 0

        def release(self):
            released.append(True)

    monkeypatch.setattr(detector_module, "VideoStreamHandler", EmptyStream)

    with pytest.raises(RuntimeError, match="no readable frames"):
        detector.detect_video("empty.mp4", show_result=False)

    assert released == [True]


def test_detect_video_stops_after_configured_reconnect_limit(monkeypatch) -> None:
    detector = _bare_detector()
    detector._stream_monitor = SimpleNamespace(update=lambda _received: True)
    open_calls: list[str] = []
    released: list[bool] = []

    class FailedCapture:
        @staticmethod
        def read():
            return False, None

        @staticmethod
        def release():
            pass

    class ReconnectingStream:
        def __init__(self, _config, _path_helper) -> None:
            pass

        @staticmethod
        def open_source(video_path):
            open_calls.append(video_path)
            return FailedCapture(), "camera", True

        @staticmethod
        def get_video_info():
            return 10, 64, 48, 0

        def release(self):
            released.append(True)

    monkeypatch.setattr(
        detector_module,
        "VideoStreamHandler",
        ReconnectingStream,
    )

    with pytest.raises(ConnectionError, match="reconnect limit exceeded"):
        detector.detect_video("0", show_result=False)

    assert len(open_calls) == 2
    assert released == [True]


def test_detector_state_tracks_video_outcomes_and_detection_totals() -> None:
    state = DetectorStateManager()
    state.begin_video()
    state.update_frame_stats(0.25, detection_count=3)
    state.finish_video(success=True)
    state.begin_video()
    state.finish_video(success=False)

    assert state.get_statistics() == {
        "total_detections": 3,
        "total_videos_processed": 2,
        "successful_detections": 1,
        "failed_detections": 1,
        "success_rate": 0.5,
        "total_frames_processed": 0,
        "average_fps": 0.0,
        "total_detection_time": 0.0,
    }


def test_video_runtime_config_is_synchronized() -> None:
    root = Path(__file__).resolve().parents[2]
    config_paths = (
        root / "config.yaml",
        root / "config.example.yaml",
        root / "yolov8" / "config.yaml",
        root / "yolov8" / "deployment" / "package" / "configs" / "config.yaml",
        root / "assets" / "config" / "config.yaml",
    )
    required = {
        "hardware_acceleration",
        "open_retry_attempts",
        "open_retry_initial_delay_seconds",
        "max_reconnect_attempts",
        "fps",
        "codec",
        "frame_skip",
        "output_dir",
        "output_suffix",
        "output_extension",
        "output_timestamp_format",
        "screenshot_timestamp_format",
        "queue_size",
        "queue_backpressure_threshold",
        "queue_webcam_backpressure_sleep_seconds",
        "queue_file_backpressure_sleep_seconds",
        "queue_put_timeout_seconds",
        "queue_read_timeout_seconds",
        "queue_join_timeout_seconds",
    }
    sections = []
    for path in config_paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        sections.append(data["video"])
        assert required <= data["video"].keys()
        assert data["inference"]["source"] == "0"
        assert "default_source" not in data["video"]
    for key in required:
        assert len({str(section[key]) for section in sections}) == 1


def test_compatibility_facade_maps_detector_and_runtime_options(monkeypatch) -> None:
    captured = {}

    class FakeDetector:
        def __init__(self, model_path, **kwargs):
            captured["model_path"] = model_path
            captured["init"] = kwargs

        def detect_video(self, video_path, **kwargs):
            captured["video_path"] = video_path
            captured["runtime"] = kwargs
            return {"completed": True}

    monkeypatch.setattr(detector_module, "VideoDetector", FakeDetector)

    report = detector_module.detect_video(
        "input.mp4",
        model_path="custom.pt",
        conf=0.4,
        iou=0.6,
        imgsz=320,
        device="cpu",
        frame_skip=2,
        show_result=False,
    )

    assert report == {"completed": True}
    assert captured["model_path"] == "custom.pt"
    assert captured["init"] == {
        "conf_threshold": 0.4,
        "iou_threshold": 0.6,
        "img_size": 320,
        "device": "cpu",
    }
    assert captured["video_path"] == "input.mp4"
    assert captured["runtime"] == {"frame_skip": 2, "show_result": False}
